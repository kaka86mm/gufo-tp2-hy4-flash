// Hy4-Flash TP2 engine extracted from the standalone bring-up runner.
#include "src/models/hy4_flash/engine.hpp"
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstdlib>
#include <ctime>
#include <deque>
#include <filesystem>
#include <functional>
#include <mutex>
#include <thread>

#include "gufo/ext/experimental/state_memory.hpp"
#include "src/families/qwen/kernels/ops/prefill_fp16.hpp"

extern "C" void qfn_mmq_set_routed_tile_cols(int cols);
extern "C" int hy4_f32_to_q8_0(const float* x, void* out,
                                 std::uint64_t elements, hipStream_t stream);
extern "C" int hy4_bf16_to_q8_0(const void* x, void* out,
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
static bool Hy4FileExists(const char* path) {
  FILE* f = std::fopen(path, "r");
  if (f == nullptr) return false;
  std::fclose(f);
  return true;
}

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
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <gufo/ext/json.hpp>

#include "qfn_mmq.h"

#include "src/core/gguf_reader.hpp"
#include "src/core/hip/snapshot_copy.hpp"
#include "src/core/hip/transfer_pool.hpp"
#include "src/models/hy4_flash/config.hpp"
#include "src/models/hy4_flash/distributed/tp_partition.hpp"
#include "src/models/hy4_flash/engram.hpp"
#include "src/models/hy4_flash/engram_nvme.hpp"
#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"
#include "src/models/hy4_flash/npu_offload.hpp"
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

void Check(hipError_t status, const char* what) {
  if (status != hipSuccess) {
    (void)hipGetLastError();
    throw std::runtime_error(std::string(what) + ": " +
                             hipGetErrorString(status));
  }
}

void CheckKernel(int ok, const char* what) {
  if (ok == 0) {
    throw std::runtime_error(std::string("kernel failed: ") + what);
  }
}

// The fused hyper-connection norm-and-mix kernel, unless an A/B asks for the
// separate norm and mix GEMM.
static bool HcFused() {
  return std::getenv("HY4_NO_HC_FUSED") == nullptr &&
         !Hy4FileExists("/tmp/hy4-no-hc-fused");
}

// Layer dumps of every batch pass, for an A/B of a kernel change: while
// HY4_DUMP_BATCH_LAYERS is set or /tmp/hy4-dump-batch-layers exists.
static bool Hy4DumpBatchLayers() {
  return std::getenv("HY4_DUMP_BATCH_LAYERS") != nullptr ||
         Hy4FileExists("/tmp/hy4-dump-batch-layers");
}

static int LayerTraceTargetPos() {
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
static int Hy4PoisonByte() {
  static const int byte = [] {
    const char* mode = std::getenv("HY4_POISON_DEVICE");
    if (mode == nullptr) return -1;
    return (std::strcmp(mode, "0") == 0 || std::strcmp(mode, "zero") == 0)
               ? 0x00
               : 0x7f;
  }();
  return byte;
}

static void PoisonDevice(void* ptr, std::size_t bytes) {
  const int byte = Hy4PoisonByte();
  if (ptr != nullptr && bytes != 0 && byte >= 0) {
    Check(hipMemset(ptr, byte, bytes), "device poison");
  }
}
namespace {

struct DflyQ8Block {
  __half d;
  std::int8_t qs[32];
};
static_assert(sizeof(DflyQ8Block) == 34);

float DflyBf16ToFloat(std::uint16_t v) {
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

}  // namespace

std::uint32_t BlockSize(GgmlType type) {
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

std::uint32_t BlockBytes(GgmlType type) {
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

std::size_t RowBytes(GgmlType type, std::uint64_t elements) {
  const std::uint32_t block = BlockSize(type);
  const std::uint32_t bytes = BlockBytes(type);
  if (block == 0 || bytes == 0 || elements % block != 0) {
    throw std::runtime_error("unsupported quantized row");
  }
  return static_cast<std::size_t>(elements / block) * bytes;
}

std::uint32_t TypeCode(GgmlType type) {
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

struct Hy4Engine::State {
  ~State() {
    if (rope_images_dev != nullptr) (void)hipFree(rope_images_dev);
  }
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

 public:
  Impl(std::string model_path, std::uint32_t rank, std::uint32_t world,
       std::uint32_t context, std::uint32_t layers, std::uint32_t pad_gib,
       std::shared_ptr<gufo::models::qwen38_flash_next::rocm::Communicator> comm,
       std::string vision_model_path, std::uint32_t vision_max_pixels)
      : model_path_(std::move(model_path)),
        vision_model_path_(std::move(vision_model_path)),
        vision_max_pixels_(vision_max_pixels),
        rank_(rank),
        world_(world),
        context_(context),
        run_layers_(layers),
        pad_gib_(pad_gib),
        comm_(std::move(comm)) {
    // HY4_CHUNK_TOKENS: tokens of one prefill pass at most. The pass scratch
    // is sized for it, so a smaller pass leaves that memory to session state.
    if (const char* v = std::getenv("HY4_CHUNK_TOKENS")) {
      const unsigned long n = std::strtoul(v, nullptr, 10);
      if (n < 1024 || n > kMaxChunkTokens || n % 1024 != 0)
        throw std::invalid_argument(
            "HY4_CHUNK_TOKENS must be 1024 to 8192 in steps of 1024");
      chunk_tokens_ = static_cast<std::uint32_t>(n);
    }
  }

  ~Impl() {
    engram_prefetch_pool_.Shutdown();
    if (engram_prefetch_worker_.valid()) engram_prefetch_worker_.wait();
    if (x_q8_ != nullptr) hipFree(x_q8_);
    if (dense_x_q8t_ != nullptr) hipFree(dense_x_q8t_);
    if (b_norm_q8t_ != nullptr) hipFree(b_norm_q8t_);
    if (b_qr_norm_q8t_ != nullptr) hipFree(b_qr_norm_q8t_);
    if (dense_x_f16_ != nullptr) hipFree(dense_x_f16_);
    if (b_norm_f16_ != nullptr) hipFree(b_norm_f16_);
    if (b_qr_norm_f16_ != nullptr) hipFree(b_qr_norm_f16_);
    if (sp2_kv_f16_ != nullptr) hipFree(sp2_kv_f16_);
    if (sp2_pack_buf_ != nullptr) hipFree(sp2_pack_buf_);
    if (b_expert_gate_ != nullptr) hipFree(b_expert_gate_);
    if (b_expert_up_ != nullptr) hipFree(b_expert_up_);
    if (b_expert_mid_ != nullptr) hipFree(b_expert_mid_);
    if (head_argmax_val_ != nullptr) hipFree(head_argmax_val_);
    if (head_argmax_idx_ != nullptr) hipFree(head_argmax_idx_);
    if (head_tp_buf_ != nullptr) hipFree(head_tp_buf_);
    if (tree_idx_iv_ != nullptr) hipFree(tree_idx_iv_);
    if (tree_idx_ig_ != nullptr) hipFree(tree_idx_ig_);
    if (tree_meta_dev_ != nullptr) hipFree(tree_meta_dev_);
    if (tree_q_pos_dev_ != nullptr) hipFree(tree_q_pos_dev_);
    if (tree_anc_dev_ != nullptr) hipFree(tree_anc_dev_);
    if (tree_top2_idx1_ != nullptr) hipFree(tree_top2_idx1_);
    if (tree_top2_idx2_ != nullptr) hipFree(tree_top2_idx2_);
    if (tree_top2_val1_ != nullptr) hipFree(tree_top2_val1_);
    if (tree_top2_val2_ != nullptr) hipFree(tree_top2_val2_);
    if (dfly_tree_pinned_ != nullptr) hipHostFree(dfly_tree_pinned_);
    if (dfly_prev_pinned_ != nullptr) hipHostFree(dfly_prev_pinned_);
    if (dfly_batch_pinned_ != nullptr) hipHostFree(dfly_batch_pinned_);
    if (dfly_h2d_pinned_ != nullptr) hipHostFree(dfly_h2d_pinned_);
    if (dfly_spec_h_ptrs_dev_ != nullptr) hipFree(dfly_spec_h_ptrs_dev_);
    if (dfly_h2d_ev_ != nullptr) hipEventDestroy(dfly_h2d_ev_);
    if (batch_meta_host_ != nullptr) hipHostFree(batch_meta_host_);
    if (batch_meta_dev_ != nullptr) hipFree(batch_meta_dev_);
    if (batch_kv_host_ != nullptr) hipHostFree(batch_kv_host_);
    if (batch_kv_dev_ != nullptr) hipFree(batch_kv_dev_);
    for (int g = 0; g < 2; ++g) {
      if (tokens_pinned_[g] != nullptr) hipHostFree(tokens_pinned_[g]);
      if (tokens_upload_ev_[g] != nullptr) hipEventDestroy(tokens_upload_ev_[g]);
      for (auto& s : eng_pinned_[g]) {
        if (s.rows != nullptr) hipHostFree(s.rows);
        if (s.valid != nullptr) hipHostFree(s.valid);
        if (s.ev != nullptr) hipEventDestroy(s.ev);
      }
    }
  }

  void Load() {
    std::string error;
    reader_ = gufo::core::GgufReader::OpenFile(model_path_, &error);
    if (!reader_) throw std::runtime_error("open GGUF: " + error);
    auto bound = hy4::ModelWeights::Bind(*reader_, &error);
    if (!bound) throw std::runtime_error("bind weights: " + error);
    weights_ = std::move(*bound);
    config_ = weights_->config;
    if (context_ == 0) context_ = config_.context_length;
    if (run_layers_ == 0 || run_layers_ > config_.num_layers) {
      run_layers_ = config_.num_layers;
    }
    if (context_ > config_.context_length) {
      throw std::runtime_error("context exceeds the model limit");
    }
    auto plan = tp::TpPlan::Create(config_, rank_, world_, &error);
    if (!plan) throw std::runtime_error("TP plan: " + error);
    plan_ = *plan;
    hasher_ = std::make_unique<hy4::EngramHasher>(config_);
    if (config_.engram_enabled) {
      engram_store_ = hy4::EngramNvmeStore::OpenFromTensor(
          *reader_, weights_->per_layer_token_embd, plan_.engram.row_begin,
          plan_.engram.row_count, 16, &error);
      if (!engram_store_) throw std::runtime_error("Engram store: " + error);
      // Decode gathers a few rows every pass; one uncached row after the
      // disk slept costs its wake-up on the engine's critical path.
      // HY4_ENGRAM_KEEPAWAKE_MS=<n> sets the keep-awake period, 0 turns it
      // off.
      const char* keep_awake_ms = std::getenv("HY4_ENGRAM_KEEPAWAKE_MS");
      const int keep_awake_period =
          keep_awake_ms == nullptr ? 20 : std::atoi(keep_awake_ms);
      if (keep_awake_period > 0 &&
          !engram_store_->KeepAwake(std::chrono::milliseconds(keep_awake_period))) {
        std::fprintf(stderr, "[hy4] engram keep-awake unavailable: %s\n",
                     std::strerror(errno));
      }
    }
    if (qfn_mmq_init(0) != 0) {
      throw std::runtime_error("qfn_mmq_init failed");
    }
    if (const char* profile = std::getenv("GUFO_AR_PROFILE")) {
      ar_profile_left_ = ar_profile_total_ =
          static_cast<std::uint32_t>(std::max(0, std::atoi(profile)));
    }
    // Trunk attention is head-parallel on TP2: each rank keeps half the
    // query heads, its share of the per-head projections, and half the output
    // projection columns; the hidden residual is reduced after wo. The MTP
    // draft block stays whole because both ranks run the same draft.
    tp_attn_ = world_ == 2 && std::getenv("HY4_NO_TP_ATTN") == nullptr;
    if (const char* v = std::getenv("HY4_MMQ_TILE_COLS")) {
      qfn_mmq_set_routed_tile_cols(std::atoi(v));
    }
    if (const char* v = std::getenv("HY4_MMQ_MAX_ROWS")) {
      qfn_mmq_set_routed_max_expert_rows(std::atoi(v));
    }
    LoadWeights();
    AllocateScratch();
    vision_encoder_ = Hy4VisionEncoder::Open(model_path_, vision_model_path_,
                                             config_.hidden_size,
                                             vision_max_pixels_);
    {
      const std::size_t npu_layers_count =
          std::min<std::size_t>(run_layers_, config_.num_layers);
      std::vector<Hy4NpuLayerConfig> npu_layers;
      npu_layers.reserve(npu_layers_count);
      for (std::size_t i = 0; i < npu_layers_count && i < layers_.size(); ++i) {
        const DeviceLayer& dl = layers_[i];
        Hy4NpuLayerConfig cfg{};
        cfg.is_swa = dl.is_swa;
        cfg.attn_gate = Hy4NpuTensorDesc{dl.attn_gate.data, dl.attn_gate.type,
                                         dl.attn_gate.rows, dl.attn_gate.cols};
        if (dl.engram_index >= 0) {
          cfg.engram_kv = Hy4NpuTensorDesc{dl.engram_kv.data, dl.engram_kv.type,
                                           dl.engram_kv.rows, dl.engram_kv.cols};
        }
        cfg.wo = Hy4NpuTensorDesc{dl.wo.data, dl.wo.type, dl.wo.rows, dl.wo.cols};
        npu_layers.push_back(cfg);
      }
      npu_offload_ = Hy4NpuOffload::Open(npu_layers);
    }
    if (pad_gib_ != 0) {
      auto pad = std::make_unique<GpuBuffer>(
          static_cast<std::size_t>(pad_gib_) << 30);
      Check(hipMemset(pad->ptr, 0, pad->bytes), "pad memset");
      buffers_.push_back(std::move(pad));
      std::fprintf(stderr, "[hy4] padded %u GiB\n", pad_gib_);
    }
    std::fprintf(stderr,
                 "[hy4] loaded rank %u/%u ctx=%u local weights=%.2f GiB\n",
                 rank_, world_, context_, static_cast<double>(weight_bytes_) /
                                                (1024.0 * 1024.0 * 1024.0));
  }

  bool EnsureF16Ar(std::uint32_t count) {
    const std::size_t bytes = static_cast<std::size_t>(count) * sizeof(__half);
    if (bytes <= f16_ar_cap_) return true;
    if (f16_ar_ != nullptr) hipFree(f16_ar_);
    f16_ar_ = nullptr;
    f16_ar_cap_ = 0;
    if (hipMalloc(&f16_ar_, bytes) != hipSuccess) return false;
    f16_ar_cap_ = bytes;
    return true;
  }

  void StageQueued(const Communicator::QueuedPartial& queued,
                   float* device, std::uint32_t count) {
    if (NoStep13() || NoStep13Ar()) {
      Check(hipMemsetAsync(queued.arrivals, 0, sizeof(std::uint32_t), nullptr),
            "tp all-reduce arrivals reset");
    }
    CheckKernel(hy4_stage_partial(device, queued.send, count,
                                  SumsOf(queued.send, count * sizeof(float)),
                                  queued.arrivals, queued.ready,
                                  queued.value),
                "tp all-reduce stage");
  }

  // The block sums a staged partial carries right after its payload.
  static std::uint32_t* SumsOf(void* send, std::size_t bytes) {
    return reinterpret_cast<std::uint32_t*>(
        static_cast<std::uint8_t*>(send) + bytes);
  }

  void FinishQueued(const Communicator::QueuedPartial& queued, float* device,
                    std::uint32_t count) {
    CheckKernel(hy4_wait_value(queued.arrived, queued.value, queued.wait_ticks,
                               queued.timed_out),
                "tp all-reduce wait");
    if (ar_gate_on_ && ar_gate_counters_ != nullptr) {
      CheckKernel(hy4_gate(queued.peer, count * sizeof(float), queued.value,
                           ar_gate_tries_, ar_note_, ar_gate_counters_),
                  "tp all-reduce gate");
    }
    CheckKernel(hy4_add_rows(device, queued.peer, count), "tp all-reduce add");
  }

  // Starts the exchange of `count` floats of `data` and returns: the stream
  // stages the partial as ExchangeStage does, in F16 when `half` is set, and
  // only FinishSliced holds it.
  //
  // Order on the stream: the add of exchange k - 2 before the stage of
  // exchange k, see ProjectOutSliced.
  void StartSliced(float* data, std::uint32_t count,
                   Communicator::QueuedPartial* queued, bool half,
                   hipEvent_t profile[4] = nullptr) {
    ++ar_count_;
    if (profile != nullptr) ArmExchange(profile);
    const std::size_t bytes =
        static_cast<std::size_t>(count) * (half ? sizeof(__half) : sizeof(float));
    std::string error;
    if (!comm_->QueuePartial(bytes, queued, &error)) {
      throw std::runtime_error("TP2 all-reduce queue failed: " + error);
    }
    if (NoStep13() || NoStep13Ar()) {
      Check(hipMemsetAsync(queued->arrivals, 0, sizeof(std::uint32_t), nullptr),
            "tp all-reduce arrivals reset");
    }
    if (half) {
      CheckKernel(hy4_stage_partial_f16(data, queued->send, count,
                                        SumsOf(queued->send, bytes),
                                        queued->arrivals, queued->ready,
                                        queued->value),
                  "tp all-reduce stage f16");
    } else {
      CheckKernel(hy4_stage_partial(data, queued->send, count,
                                    SumsOf(queued->send, bytes),
                                    queued->arrivals, queued->ready,
                                    queued->value),
                  "tp all-reduce stage");
    }
    if (profile != nullptr && profile[0] != nullptr) {
      Check(hipEventRecord(profile[1]), "tp all-reduce profile record");
    }
  }

  // Holds the stream until the peer partial of a staged exchange has
  // arrived, then adds it.
  void FinishSliced(const Communicator::QueuedPartial& queued, float* data,
                    std::uint32_t count, bool half, int site,
                    hipEvent_t profile[4] = nullptr) {
    if (profile != nullptr && profile[0] != nullptr) {
      Check(hipEventRecord(profile[2]), "tp all-reduce profile record");
    }
    CheckKernel(hy4_wait_value(queued.arrived, queued.value, queued.wait_ticks,
                               queued.timed_out),
                "tp all-reduce wait");
    if (half) {
      CheckKernel(hy4_add_rows_f16_peer(data, queued.peer, count),
                  "tp all-reduce add f16");
    } else {
      CheckKernel(hy4_add_rows(data, queued.peer, count), "tp all-reduce add");
    }
    if (profile != nullptr) CloseExchange(profile, site, count);
  }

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
                     std::uint32_t n) {
    if (n == 0) return;
    Check(hipDeviceSynchronize(), "layer trace sync");
    std::vector<float> host(n);
    Check(hipMemcpy(host.data(), d_row,
                    static_cast<std::size_t>(n) * sizeof(float),
                    hipMemcpyDeviceToHost),
          "layer trace copy");
    double sum_sq = 0.0;
    double max_abs = 0.0;
    std::uint64_t h = 1469598103934665603ULL;
    for (float v : host) {
      const double dv = static_cast<double>(v);
      const double av = std::fabs(dv);
      sum_sq += dv * dv;
      if (av > max_abs) max_abs = av;
      std::uint32_t bits = 0;
      std::memcpy(&bits, &v, sizeof(bits));
      h = (h ^ bits) * 1099511628211ULL;
    }
    const double rms = std::sqrt(sum_sq / static_cast<double>(n));
    const float s0 = host[0];
    const float s1 = host[n / 2];
    const float s2 = host[n - 1];
    std::fprintf(stderr,
                 "[%s] mode=%s pos=%u T=%u il=%u rms=%.6f max=%.6f s0=%.6f "
                 "s1=%.6f s2=%.6f hash=%016llx\n",
                 tag, mode, pos, T, il, rms, max_abs, s0, s1, s2,
                 static_cast<unsigned long long>(h));
  }

  bool ProjectAttnGateOnly(const DeviceLayer& l, std::uint32_t rows,
                           std::size_t v_off, std::size_t heads_off,
                           std::uint32_t hidden, std::uint32_t layer_v_dim,
                           std::uint32_t v_head, const void* gate_f16,
                           bool allow_wv_f16, bool heads_is_half) {
    const void* heads_half_ptr =
        reinterpret_cast<const __half*>(b_attn_heads_) + heads_off;
    const bool can_fused =
        up16_enabled_ && rows >= 128 && gate_f16 != nullptr &&
        layer_v_dim % 256 == 0 && hidden % 256 == 0 &&
        l.attn_gate.type == GgmlType::kQ8_0 && l.wo.type == GgmlType::kQ8_0 &&
        !Hy4FileExists("/tmp/hy4-no-fused-attn-gate");
    const bool wv_tiled_f16 =
        can_fused && allow_wv_f16 && rows >= 128 &&
        !Hy4FileExists("/tmp/hy4-no-wv-f16") &&
        (heads_is_half
             ? hy4_apply_wv_f16_in_half(heads_half_ptr, l.wv_b.data, rows,
                                        l.heads, config_.kv_lora_rank, v_head,
                                        b_attn_proj_ + v_off, nullptr) != 0
             : hy4_apply_wv_f16(b_attn_heads_ + heads_off, l.wv_b.data, rows,
                                l.heads, config_.kv_lora_rank, v_head,
                                b_attn_proj_ + v_off) != 0);
    const bool wv_wmma_f16 =
        !wv_tiled_f16 && !heads_is_half && can_fused && allow_wv_f16 &&
        rows < 128 && !NoStep7() && !NoStep7Proj() &&
        l.wv_b.type == GgmlType::kQ8_0 && config_.kv_lora_rank % 128 == 0 &&
        v_head % 16 == 0 && !Hy4FileExists("/tmp/hy4-no-wv-f16") &&
        hy4_f16_wv_b_f16(b_attn_heads_ + heads_off, l.wv_b.data, rows, l.heads,
                         config_.kv_lora_rank, v_head, b_attn_proj_ + v_off,
                         nullptr) == 0;
    const bool wv_f16 = wv_tiled_f16 || wv_wmma_f16;
    if (!wv_f16) {
      if (heads_is_half) {
        if (l.wv_b.type == GgmlType::kQ8_0 && v_head % 16 == 0 &&
            config_.kv_lora_rank % 256 == 0 &&
            hy4_f16_dense(static_cast<int>(l.wv_b.type), l.wv_b.data,
                          heads_half_ptr, b_attn_proj_ + v_off, v_head, rows,
                          config_.kv_lora_rank, l.heads, /*X_HALF=*/1u,
                          nullptr) == 0) {
          // Projected directly from FP16 attention heads.
        } else {
          throw std::runtime_error("apply_wv heads_is_half unsupported shape");
        }
      } else {
        const bool wv_q8_ok =
            rows >= 2 && rows <= 64 && l.wv_b.type == GgmlType::kQ8_0 &&
            v_head % 16 == 0 && config_.kv_lora_rank % 256 == 0 &&
            std::getenv("HY4_NO_WV_Q8") == nullptr &&
            !Hy4FileExists("/tmp/hy4-no-wv-q8");
        bool wv_q8 = false;
        if (wv_q8_ok && rows >= 17 && (NoStep10() || NoStep10Wvb()) &&
            config_.kv_lora_rank <= 2u * v_head &&
            std::getenv("HY4_NO_WV_F16X") == nullptr &&
            !Hy4FileExists("/tmp/hy4-no-wv-f16x") &&
            hy4_f32_to_f16_flat(
                b_attn_heads_ + heads_off, b_attn_gate_ + v_off,
                static_cast<std::uint64_t>(rows) * l.heads *
                    config_.kv_lora_rank) != 0) {
          wv_q8 =
              hy4_f16_dense(static_cast<int>(l.wv_b.type), l.wv_b.data,
                            b_attn_gate_ + v_off, b_attn_proj_ + v_off, v_head,
                            rows, config_.kv_lora_rank, l.heads, /*X_HALF=*/1u,
                            nullptr) == 0;
        }
        if (!wv_q8 && wv_q8_ok) {
          wv_q8 =
              hy4_f16_dense(static_cast<int>(l.wv_b.type), l.wv_b.data,
                            b_attn_heads_ + heads_off, b_attn_proj_ + v_off,
                            v_head, rows, config_.kv_lora_rank, l.heads, 0u,
                            nullptr) == 0;
        }
        if (!wv_q8) {
          CheckKernel(hy4_apply_wv(b_attn_heads_ + heads_off, l.wv_b.data, rows,
                                   l.heads, config_.kv_lora_rank, v_head,
                                   b_attn_proj_ + v_off),
                      "batch apply wv");
        }
      }
    }
    if (!can_fused) return false;
    std::uint32_t npu_done = 0u;
    const std::ptrdiff_t l_off = &l - layers_.data();
    if (l_off >= 0 && static_cast<std::size_t>(l_off) < layers_.size()) {
      if (auto* job = npu_chunk_.FindJob(Hy4NpuOp::kAttnGate,
                                         static_cast<std::uint32_t>(l_off),
                                         gate_f16, rows)) {
        (void)npu_chunk_.offload->FinishAttnGate(
            job, b_attn_proj_ + v_off, wv_f16, b_attn_gate_ + v_off, &npu_done,
            nullptr);
      }
    }
    if (npu_done < rows) {
      const std::uint32_t rem = rows - npu_done;
      const void* gate_tail = static_cast<const void*>(
          static_cast<const __half*>(gate_f16) +
          static_cast<std::size_t>(npu_done) * hidden);
      void* out_tail = static_cast<void*>(
          reinterpret_cast<__half*>(b_attn_gate_ + v_off) +
          static_cast<std::size_t>(npu_done) * layer_v_dim);
      if (wv_f16) {
        const void* proj_tail = static_cast<const void*>(
            reinterpret_cast<const __half*>(b_attn_proj_ + v_off) +
            static_cast<std::size_t>(npu_done) * layer_v_dim);
        gufo::hip::LaunchBatchedQuantGEMMAttnGateFp16InHalf(
            l.attn_gate.type, l.attn_gate.data, gate_tail, proj_tail, out_tail,
            rem, layer_v_dim, hidden, nullptr);
      } else {
        const float* proj_tail =
            (b_attn_proj_ + v_off) +
            static_cast<std::size_t>(npu_done) * layer_v_dim;
        gufo::hip::LaunchBatchedQuantGEMMAttnGateFp16(
            l.attn_gate.type, l.attn_gate.data, gate_tail, proj_tail, out_tail,
            rem, layer_v_dim, hidden, nullptr);
      }
    }
    return true;
  }

  void RunAttnWoRows(const DeviceLayer& l, std::uint32_t rows,
                     const void* gate_f16, float* out_f32,
                     std::uint32_t layer_v_dim, std::uint32_t hidden,
                     int npu_wo_slot) {
    if (rows == 0u) return;
    const std::ptrdiff_t l_off = &l - layers_.data();
    Hy4NpuOffload::PendingJob wo_job{};
    if (npu_wo_slot >= 0 && !NoStep12() && l_off >= 0 &&
        static_cast<std::size_t>(l_off) < layers_.size()) {
      wo_job = npu_chunk_.EnqueueDirect(
          Hy4NpuOp::kAttnWo, static_cast<std::uint32_t>(l_off), npu_wo_slot,
          /*is_peer=*/(npu_wo_slot == 1), gate_f16, rows);
    }
    if (wo_job.active) {
      if (wo_job.npu_rows < rows) {
        const __half* gate_rem =
            static_cast<const __half*>(gate_f16) +
            static_cast<std::size_t>(wo_job.npu_rows) * layer_v_dim;
        float* out_rem =
            out_f32 + static_cast<std::size_t>(wo_job.npu_rows) * hidden;
        gufo::hip::LaunchBatchedQuantGEMMFp16(
            l.wo.type, l.wo.data, gate_rem, out_rem, rows - wo_job.npu_rows,
            hidden, layer_v_dim, nullptr);
      }
      std::uint32_t wo_done = 0u;
      (void)npu_chunk_.offload->FinishLinear(&wo_job, nullptr, out_f32,
                                             &wo_done, nullptr);
      if (wo_done < wo_job.npu_rows) {
        const __half* gate_fb =
            static_cast<const __half*>(gate_f16) +
            static_cast<std::size_t>(wo_done) * layer_v_dim;
        float* out_fb = out_f32 + static_cast<std::size_t>(wo_done) * hidden;
        gufo::hip::LaunchBatchedQuantGEMMFp16(
            l.wo.type, l.wo.data, gate_fb, out_fb, wo_job.npu_rows - wo_done,
            hidden, layer_v_dim, nullptr);
      }
    } else {
      gufo::hip::LaunchBatchedQuantGEMMFp16(
          l.wo.type, l.wo.data, gate_f16, out_f32, rows, hidden, layer_v_dim,
          nullptr);
    }
  }

  void ProjectAttnOutRows(const DeviceLayer& l, std::uint32_t rows,
                          std::size_t h_off, std::size_t v_off,
                          std::size_t heads_off, std::uint32_t hidden,
                          std::uint32_t layer_v_dim, std::uint32_t v_head,
                          const float* gate_in, const void* gate_q8,
                          const void* gate_f16, bool allow_wv_f16,
                          bool heads_is_half = false, int npu_wo_slot = -1) {
    if (ProjectAttnGateOnly(l, rows, v_off, heads_off, hidden, layer_v_dim,
                            v_head, gate_f16, allow_wv_f16, heads_is_half)) {
      RunAttnWoRows(l, rows, b_attn_gate_ + v_off, b_attn_out_ + h_off,
                    layer_v_dim, hidden, npu_wo_slot);
    } else {
      const bool f16_attn_gate =
          rows >= 9 && rows <= 127 && gate_f16 != nullptr &&
          l.attn_gate.type == GgmlType::kQ8_0 && l.wo.type == GgmlType::kQ8_0 &&
          layer_v_dim % 256 == 0 && hidden % 256 == 0 &&
          std::getenv("HY4_NO_F16_DENSE") == nullptr &&
          !Hy4FileExists("/tmp/hy4-no-f16-dense-mid") &&
          !Hy4FileExists("/tmp/hy4-no-f16-attn-gate") &&
          hy4_f16_dense_attn_gate(
              static_cast<int>(l.attn_gate.type), l.attn_gate.data, gate_f16,
              b_attn_gate_ + v_off, layer_v_dim, rows, hidden, 1u,
              /*X_HALF|OUT_HALF=*/3u, b_attn_proj_ + v_off, nullptr) == 0 &&
          hy4_f16_dense(
              static_cast<int>(l.wo.type), l.wo.data, b_attn_gate_ + v_off,
              b_attn_out_ + h_off, hidden, rows, layer_v_dim, 1u,
              /*X_HALF=*/1u, nullptr) == 0;
      if (!f16_attn_gate) {
        const bool gate_gemv =
            rows > 0 && rows <= 8 && l.attn_gate.type == GgmlType::kQ8_0 &&
            std::getenv("HY4_NO_GEMV_DENSE") == nullptr &&
            !Hy4FileExists("/tmp/hy4-no-gemv-dense") &&
            hy4_gemv_gate(static_cast<int>(l.attn_gate.type), l.attn_gate.data,
                          gate_in + h_off, b_attn_proj_ + v_off, layer_v_dim,
                          hidden, rows, gemv_scratch_, nullptr) == 0;
        if (!gate_gemv) {
          DenseMatmulN(l.attn_gate, gate_in + h_off, b_attn_gate_ + v_off,
                       layer_v_dim, rows, hidden, gate_q8, gate_f16);
          CheckKernel(hy4_sigmoid_mul(b_attn_proj_ + v_off, b_attn_gate_ + v_off,
                                      rows * layer_v_dim),
                      "batch attn gate");
        }
        DenseMatmulN(l.wo, b_attn_proj_ + v_off, b_attn_out_ + h_off, hidden,
                     rows, layer_v_dim);
      }
    }
  }

  void ProjectOutSliced(const DeviceLayer& l, std::uint32_t T,
                        std::uint32_t hidden, std::uint32_t layer_v_dim,
                        std::uint32_t v_head, const float* gate_input,
                        const void* gate_input_f16 = nullptr) {
    ArmArProfile();
    if (!ar_samples_.empty()) DrainArProfile();
    // AllReduce exchanges the pass in chunks of ArChunkFloats floats. Where
    // a chunk ends on a row the slices stay inside the chunks; a chunk that
    // ends inside a row would need a slice to change precision midway, so
    // there the slices are not tied to the chunks.
    const std::uint32_t chunk = ArChunkFloats();
    const std::uint32_t chunk_rows = chunk % hidden == 0 ? chunk / hidden : 0;
    // A slice is a whole chunk's rows (2048 with the deployment's chunk),
    // so that the value projection and the two GEMMs behind it run on as
    // many rows as the pass's other projections do; /tmp/hy4-slice-1024
    // halves that.
    const bool whole = chunk_rows >= 1024u;
    const std::uint32_t slice_rows =
        whole && !Hy4FileExists("/tmp/hy4-slice-1024") ? chunk_rows : 1024u;
    const bool half_ok = std::getenv("HY4_NO_AR_F16") == nullptr;
    const auto down64 = [](std::uint32_t n) { return n & ~63u; };
    std::vector<std::uint32_t> sizes;
    std::vector<std::uint8_t> halves;
    // Slices of one whole-row exchange, `count` floats over `left` rows;
    // `last` for the pass's last chunk.
    const auto plan = [&](std::uint32_t left, std::size_t count, bool last) {
      const std::uint8_t half =
          UseArF16(kArAttnOut,
                   static_cast<std::uint32_t>(
                       std::min<std::size_t>(count, std::size_t(1) << 20)))
              ? 1
              : 0;
      if (whole && slice_rows == chunk_rows && !last && left <= chunk_rows) {
        sizes.push_back(left);
        halves.push_back(half);
        return;
      }
      while (left > slice_rows + 1024u) {
        sizes.push_back(slice_rows);
        halves.push_back(half);
        left -= slice_rows;
      }
      // The last chunk is split in halves, the second halved again, so that
      // what the pass waits for at the end is short: each a whole GEMM row
      // block of 64 rows but the last.
      const std::uint32_t a = left >= 192u ? down64(left / 2) : left;
      sizes.push_back(a);
      halves.push_back(half);
      if (a != left) {
        const std::uint32_t rest = left - a;
        const std::uint32_t b = rest >= 192u ? down64(rest / 2) : rest;
        sizes.push_back(b);
        halves.push_back(half);
        if (b != rest) {
          sizes.push_back(rest - b);
          halves.push_back(half);
        }
      }
    };
    if (chunk_rows != 0) {
      for (std::uint32_t row = 0; row < T; row += chunk_rows) {
        const std::uint32_t n = std::min(chunk_rows, T - row);
        plan(n, static_cast<std::size_t>(n) * hidden, row + chunk_rows >= T);
      }
    } else {
      plan(T, static_cast<std::size_t>(T) * hidden, true);
    }
    if (std::getenv("HY4_AR_TRACE") != nullptr) {
      std::string plan_text;
      for (std::size_t i = 0; i < sizes.size(); ++i) {
        plan_text += std::to_string(sizes[i]);
        plan_text += halves[i] != 0 ? "h" : "";
        plan_text += " ";
      }
      std::fprintf(stderr,
                   "[slice] T=%u chunk_rows=%u slice_rows=%u half_ok=%d pos=%zu "
                   "plan=%s\n",
                   T, chunk_rows, slice_rows, half_ok ? 1 : 0,
                   current_ != nullptr ? current_->tokens.size() : 0,
                   plan_text.c_str());
    }
    std::vector<Communicator::QueuedPartial> queued(sizes.size());
    std::vector<std::array<hipEvent_t, 4>> profiles(sizes.size());
    for (auto& profile : profiles) profile.fill(nullptr);
    std::vector<std::uint32_t> first(sizes.size());
    std::uint32_t row = 0;
    for (std::uint32_t s = 0; s < sizes.size(); ++s) {
      first[s] = row;
      const std::uint32_t rows = sizes[s];
      const std::size_t v0 = static_cast<std::size_t>(row) * layer_v_dim;
      const std::size_t h0 = static_cast<std::size_t>(row) * hidden;
      const std::size_t heads0 =
          static_cast<std::size_t>(row) * l.heads * config_.kv_lora_rank;
      const void* gate_f16 =
          gate_input_f16 != nullptr
              ? static_cast<const void*>(
                    static_cast<const __half*>(gate_input_f16) + h0)
              : nullptr;
      ProjectAttnOutRows(l, rows, h0, v0, heads0, hidden, layer_v_dim, v_head,
                         gate_input, nullptr, gate_f16, true);
      if (s >= 2) {
        const std::uint32_t d = s - 2;
        FinishSliced(queued[d],
                     b_attn_out_ +
                         static_cast<std::size_t>(first[d]) * hidden,
                     sizes[d] * hidden, halves[d] != 0, kArAttnOut,
                     profiles[d].data());
      }
      StartSliced(b_attn_out_ + h0, rows * hidden, &queued[s], halves[s] != 0,
                  profiles[s].data());
      row += rows;
    }
    for (std::uint32_t s = sizes.size() > 2 ? sizes.size() - 2 : 0;
         s < sizes.size(); ++s) {
      FinishSliced(queued[s],
                   b_attn_out_ + static_cast<std::size_t>(first[s]) * hidden,
                   sizes[s] * hidden, halves[s] != 0, kArAttnOut,
                   profiles[s].data());
    }
  }

  // The exchange chunk size. The RDMA receive window is smaller than a
  // 1024-token engram batch's reduce buffer, and the USB4 write-striping path
  // has a sharp large-message cliff, so the best size is a deployment
  // property; the file is re-read at most every quarter second.
  /// The largest partial one exchange carries, in floats. Read once: the
  /// number decides how a reduce is sliced, so it is wire format. Two ranks
  /// that read different values post different exchanges under the same
  /// operation ids and poison the communicator, which used to happen when one
  /// host's file changed while the pair ran.
  std::uint32_t ArChunkFloats() {
    std::call_once(ar_chunk_once_, [&] {
      ar_chunk_floats_ = 6u * 1024u * 1024u;  // 24 MiB
      if (std::FILE* f = std::fopen("/tmp/hy4-ar-chunk-floats", "r")) {
        int value = 0;
        if (std::fscanf(f, "%d", &value) == 1 && value >= 65536) {
          ar_chunk_floats_ = static_cast<std::uint32_t>(value);
        }
        std::fclose(f);
      }
      if (comm_ && comm_->world_size() > 1) {
        std::fprintf(stderr,
                     "[tp] event=exchange_plan chunk_floats=%u world=%u\n",
                     ar_chunk_floats_, comm_->world_size());
      }
    });
    return ar_chunk_floats_;
  }

  /// Diagnostics that read whole buffers must not change the exchange plan:
  /// the plan is wire format, and one rank running with a probe armed while
  /// the other does not would post different exchanges for the same ids.
  /// Kept as a named predicate so the remaining, shared inputs are explicit.
  [[nodiscard]] bool SlicedExchangeEligible(std::uint32_t rows,
                                            std::uint32_t min_rows) {
    return tp_attn_ && rows >= min_rows &&
           std::getenv("HY4_NO_SLICED_AR") == nullptr;
  }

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

  [[nodiscard]] bool UseArF16(int site, std::uint32_t count) const {
    if (std::getenv("HY4_NO_AR_F16") != nullptr) return false;
    if (count >= (1u << 20)) return true;
    if (count < 1024u || (count & 1u) != 0u) return false;
    if (std::getenv("HY4_NO_AR_F16_SMALL") != nullptr ||
        Hy4FileExists("/tmp/hy4-no-ar-f16-small")) {
      return false;
    }
    if (site == kArAttnOut) {
      return count >= (32u << 10) && count <= (64u * 3072u) &&
             std::getenv("HY4_NO_AR_F16_ATTN") == nullptr &&
             !Hy4FileExists("/tmp/hy4-no-ar-f16-attn");
    }
    if (site == kArLatent) {
      return count >= (16u << 10) && count <= (64u * 1536u) &&
             std::getenv("HY4_NO_AR_F16_LATENT") == nullptr &&
             !Hy4FileExists("/tmp/hy4-no-ar-f16-latent");
    }
    if (site == kArEngram) {
      return count >= (160u << 10) &&
             std::getenv("HY4_NO_AR_F16_ENGRAM") == nullptr &&
             !Hy4FileExists("/tmp/hy4-no-ar-f16-engram");
    }
    return false;
  }

  // A count in /tmp/hy4-ar-profile (read at most every quarter second, then
  // consumed) starts a profile of that many exchanges.
  void ArmArProfile() {
    const auto now = std::chrono::steady_clock::now();
    if (now - ar_profile_read_ < std::chrono::milliseconds(250)) return;
    ar_profile_read_ = now;
    std::FILE* f = std::fopen("/tmp/hy4-ar-profile", "r");
    if (f == nullptr) return;
    int value = 0;
    const bool read = std::fscanf(f, "%d", &value) == 1;
    std::fclose(f);
    std::remove("/tmp/hy4-ar-profile");
    if (read && value > 0) {
      // A new window starts clean: whatever the previous one still held is
      // not read.
      for (const ArSample& sample : ar_samples_) {
        Check(hipEventDestroy(sample.start), "tp all-reduce profile destroy");
        Check(hipEventDestroy(sample.stage_end),
              "tp all-reduce profile destroy");
        Check(hipEventDestroy(sample.wait_start),
              "tp all-reduce profile destroy");
        Check(hipEventDestroy(sample.wait_end), "tp all-reduce profile destroy");
      }
      ar_samples_.clear();
      for (auto& site : ar_profile_n_)
        for (auto& n : site) n = 0;
      for (auto& site : ar_profile_ms_)
        for (auto& ms : site) ms[0] = ms[1] = ms[2] = 0.0;
      for (auto& site : ar_profile_wait_max_)
        for (auto& ms : site) ms = 0.0;
      ar_profile_left_ = ar_profile_total_ = static_cast<std::uint32_t>(value);
      ar_profile_done_ = false;
    }
  }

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

  void DrainArProfile() {
    while (!ar_samples_.empty() &&
           hipEventQuery(ar_samples_.front().wait_end) == hipSuccess) {
      const ArSample sample = ar_samples_.front();
      ar_samples_.pop_front();
      float stage = 0.0F;
      float queue = 0.0F;
      float wait = 0.0F;
      Check(hipEventElapsedTime(&stage, sample.start, sample.stage_end),
            "tp all-reduce profile elapsed");
      Check(hipEventElapsedTime(&queue, sample.stage_end, sample.wait_start),
            "tp all-reduce profile elapsed");
      Check(hipEventElapsedTime(&wait, sample.wait_start, sample.wait_end),
            "tp all-reduce profile elapsed");
      Check(hipEventDestroy(sample.start), "tp all-reduce profile destroy");
      Check(hipEventDestroy(sample.stage_end),
            "tp all-reduce profile destroy");
      Check(hipEventDestroy(sample.wait_start),
            "tp all-reduce profile destroy");
      Check(hipEventDestroy(sample.wait_end), "tp all-reduce profile destroy");
      ++ar_profile_n_[sample.site][sample.bucket];
      ar_profile_ms_[sample.site][sample.bucket][0] += stage;
      ar_profile_ms_[sample.site][sample.bucket][1] += queue;
      ar_profile_ms_[sample.site][sample.bucket][2] += wait;
      ar_profile_wait_max_[sample.site][sample.bucket] =
          std::max(ar_profile_wait_max_[sample.site][sample.bucket],
                   static_cast<double>(wait));
    }
    if (ar_profile_total_ != 0 && ar_profile_left_ == 0 &&
        ar_samples_.empty() && !ar_profile_done_) {
      ar_profile_done_ = true;
      std::fprintf(stderr, "[ar-profile]");
      for (int site = 0; site < kArSites; ++site) {
        std::uint64_t n = 0;
        double stage_ms = 0.0, queue_ms = 0.0, wait_ms = 0.0,
               wait_max = 0.0;
        for (int bucket = 0; bucket < 3; ++bucket) {
          n += ar_profile_n_[site][bucket];
          stage_ms += ar_profile_ms_[site][bucket][0];
          queue_ms += ar_profile_ms_[site][bucket][1];
          wait_ms += ar_profile_ms_[site][bucket][2];
          wait_max = std::max(wait_max, ar_profile_wait_max_[site][bucket]);
        }
        if (n == 0) continue;
        const double count = static_cast<double>(n);
        std::fprintf(stderr,
                     "  %s n=%llu stage=%.1fus queue=%.1fus wait=%.1fus "
                     "wait_ms=%.1f max=%.1fus",
                     kArSiteNames[site], static_cast<unsigned long long>(n),
                     stage_ms * 1000.0 / count, queue_ms * 1000.0 / count,
                     wait_ms * 1000.0 / count, wait_ms, wait_max * 1000.0);
      }
      std::fprintf(stderr, "\n");
    }
  }

  // The profile events of one exchange, when a profile is armed: four
  // events, the first recorded now, before the stage.
  void ArmExchange(hipEvent_t profile[4]) {
    for (int i = 0; i < 4; ++i) profile[i] = nullptr;
    if (ar_profile_left_ == 0) return;
    --ar_profile_left_;
    for (int i = 0; i < 4; ++i) {
      Check(hipEventCreate(&profile[i]), "tp all-reduce profile event");
    }
    Check(hipEventRecord(profile[0]), "tp all-reduce profile record");
  }

  // The last event of the exchange `profile`, recorded now, after its add.
  void CloseExchange(hipEvent_t profile[4], int site, std::uint32_t count) {
    if (profile[0] == nullptr) return;
    Check(hipEventRecord(profile[3]), "tp all-reduce profile record");
    // small: decode and verify rows; mid: under one F16 chunk; large: F16.
    const int bucket = count <= 65536 ? 0 : count < (1u << 20) ? 1 : 2;
    ar_samples_.push_back(ArSample{.start = profile[0],
                                   .stage_end = profile[1],
                                   .wait_start = profile[2],
                                   .wait_end = profile[3],
                                   .bucket = bucket,
                                   .site = site});
    DrainArProfile();
  }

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
  void ArmArProbes() {
    const auto now = std::chrono::steady_clock::now();
    if (now - ar_probe_read_ < std::chrono::milliseconds(250)) return;
    ar_probe_read_ = now;
    if (std::FILE* f = std::fopen("/tmp/hy4-ar-probes", "r")) {
      int value = 3;
      if (std::fscanf(f, "%d", &value) == 1 && ar_diag_ != nullptr) {
        ar_probe_mode_ = static_cast<std::uint32_t>(value) & 3u;
      }
      std::fclose(f);
    }
    if (std::FILE* f = std::fopen("/tmp/hy4-ar-settle-us", "r")) {
      long long value = 0;
      if (std::fscanf(f, "%lld", &value) == 1) ar_settle_us_ = value > 0 ? static_cast<std::uint64_t>(value) : 0;
      std::fclose(f);
    }
    ar_gate_on_ = ArSwitch("/tmp/hy4-ar-gate", ar_gate_on_ ? 1 : 0) != 0;
    ar_gate_tries_ = static_cast<std::uint32_t>(ArSwitch(
                         "/tmp/hy4-ar-gate-tries",
                         static_cast<int>(ar_gate_tries_)));
    ar_pre_noop_ = ArSwitch("/tmp/hy4-ar-pre-noop", ar_pre_noop_ ? 1 : 0) != 0;
    ar_pre_us_ = static_cast<std::uint64_t>(std::max(
                     0, ArSwitch("/tmp/hy4-ar-pre-us",
                                 static_cast<int>(ar_pre_us_))));
    ar_recheck_ = ArSwitch("/tmp/hy4-ar-recheck", ar_recheck_ ? 1 : 0) != 0;
    engram_copy_ = ArSwitch("/tmp/hy4-engram-copy", engram_copy_ ? 1 : 0) != 0;
    // The probes on every row of the focused layers, as a decimal mask.
    focus_mask_ = static_cast<std::uint32_t>(std::max(
        0, ArSwitch("/tmp/hy4-nan-focus-mask", static_cast<int>(focus_mask_))));
  }

  // The recheck's counters: see hy4_recheck.
  void ResetRecheckCounters() {
    Check(hipMemset(ar_recheck_counters_, 0, 6 * sizeof(std::uint32_t)),
          "ar recheck clear");
    const std::uint32_t never[2] = {0xffffffffu, 0xffffffffu};
    Check(hipMemcpy(ar_recheck_counters_ + 1, never, sizeof(never),
                    hipMemcpyHostToDevice),
          "ar recheck arm");
    Check(hipMemcpy(ar_recheck_counters_ + 4, never, sizeof(never[0]),
                    hipMemcpyHostToDevice),
          "ar recheck arm");
  }

  // Prints the blocks whose values differed under the stage kernel, and the
  // blocks that did not read the same twice, then re-arms the counters.
  void ReportRecheck(const char* where) {
    if (ar_recheck_counters_ == nullptr) return;
    std::uint32_t counts[8] = {};
    Check(hipMemcpy(counts, ar_recheck_counters_, sizeof(counts),
                    hipMemcpyDeviceToHost),
          "ar recheck copy");
    // The first reports show the comparison agrees with the stage kernel.
    if (counts[0] != 0 || counts[3] != 0 || ar_recheck_reports_ < 3) {
      std::fprintf(stderr,
                   "[recheck] %s checked=%u matched=%u changed=%u"
                   " first(note %u block %u) unstable=%u first(note %u block %u)\n",
                   where, counts[6], counts[7], counts[0], counts[1],
                   counts[2], counts[3], counts[4], counts[5]);
    }
    ++ar_recheck_reports_;
    ResetRecheckCounters();
  }

  // Engram exchanges keep what arrived and what they added, and an Engram
  // layer whose gate made a row non-finite keeps its buffers too, all for a
  // look once the chunk ends. /tmp/hy4-engram-copy holding 1 turns it on.
  static constexpr std::uint32_t kEngramDumpChunks = 24;

  bool EngramDumpReady(std::uint32_t chunk_floats) {
    if (!engram_copy_ || nan_flags_ == nullptr) return false;
    if (engram_post_ == nullptr) {
      engram_post_ = NewDevice<float>(static_cast<std::size_t>(kEngramDumpChunks) * chunk_floats);
      engram_peer_ = NewDevice<std::uint16_t>(static_cast<std::size_t>(kEngramDumpChunks) * chunk_floats);
      engram_final_ = NewDevice<float>(static_cast<std::size_t>(chunk_tokens_) * config_.hidden_size * (config_.hc_mult + 1));
      engram_state_ = NewDevice<float>(static_cast<std::size_t>(chunk_tokens_) * config_.hc_mult * config_.hidden_size);
      engram_rows_kept_ = NewDevice<float>(static_cast<std::size_t>(chunk_tokens_) * config_.engram_columns * config_.engram_head_dim);
      engram_kept_ = NewDevice<std::uint32_t>(1);
      Check(hipMemset(engram_kept_, 0, sizeof(std::uint32_t)), "engram kept clear");
      engram_chunk_floats_ = chunk_floats;
    }
    return engram_chunk_floats_ == chunk_floats;
  }

  // After an Engram chunk's add: what arrived, and the sum it went into.
  void EngramDumpChunk(const Exchange& exchange) {
    const std::size_t at = static_cast<std::size_t>(exchange.engram_chunk);
    CheckKernel(hy4_copy_bytes(
                    exchange.queued.peer, engram_peer_ + at * engram_chunk_floats_,
                    static_cast<std::size_t>(exchange.count) *
                        (exchange.half ? sizeof(__half) : sizeof(float))),
                "engram peer keep");
    CheckKernel(hy4_copy_floats(exchange.data,
                                engram_post_ + at * engram_chunk_floats_,
                                exchange.count),
                "engram post keep");
  }

  // With an Engram layer's gate done and its probe enqueued: keep the
  // layer's buffers if that probe found a row non-finite.
  void EngramKeepLayer(std::uint32_t il, std::uint32_t count) {
    if (engram_post_ == nullptr) return;
    const unsigned int* flag = nan_flags_ + il * kNanProbes + 6;
    CheckKernel(hy4_copy_if(b_engram_rows_, engram_rows_kept_,
                            static_cast<std::size_t>(count) * config_.engram_columns *
                                config_.engram_head_dim,
                            flag, engram_kept_, il + 1),
                "engram rows keep");
    CheckKernel(hy4_copy_if(b_engram_kv_, engram_final_,
                            static_cast<std::size_t>(count) * config_.hidden_size *
                                (config_.hc_mult + 1),
                            flag, engram_kept_, il + 1),
                "engram kv keep");
    CheckKernel(hy4_copy_if(b_hc_state_, engram_state_,
                            static_cast<std::size_t>(count) * config_.hc_mult * config_.hidden_size,
                            flag, engram_kept_, il + 1),
                "engram state keep");
  }

  // Writes what an Engram layer kept to a new directory under ~/gufo-ops/hy4,
  // then forgets it.
  void EngramDumpWrite(std::uint32_t T) {
    if (engram_kept_ == nullptr) return;
    std::uint32_t kept = 0;
    Check(hipMemcpy(&kept, engram_kept_, sizeof(kept), hipMemcpyDeviceToHost),
          "engram kept copy");
    if (kept == 0) return;
    Check(hipMemset(engram_kept_, 0, sizeof(kept)), "engram kept clear");
    const std::string dir =
        std::string(std::getenv("HOME") ? std::getenv("HOME") : ".") +
        "/gufo-ops/hy4/engram-" + std::to_string(std::time(nullptr)) + "-r" +
        std::to_string(rank_);
    std::filesystem::create_directories(dir);
    const auto write = [&](const std::string& file, const void* device,
                           std::size_t bytes) {
      std::vector<std::uint8_t> data(bytes);
      Check(hipMemcpy(data.data(), device, bytes, hipMemcpyDeviceToHost),
            "engram dump copy");
      FILE* f = std::fopen((dir + "/" + file).c_str(), "wb");
      if (f == nullptr) throw std::runtime_error("cannot open " + file);
      std::fwrite(data.data(), 1, bytes, f);
      std::fclose(f);
    };
    const std::size_t width =
        static_cast<std::size_t>(config_.hidden_size) * (config_.hc_mult + 1);
    const std::size_t total = static_cast<std::size_t>(T) * width;
    const std::size_t chunks = (total + engram_chunk_floats_ - 1) / engram_chunk_floats_;
    for (std::size_t chunk = 0; chunk < chunks; ++chunk) {
      const std::size_t at = chunk * engram_chunk_floats_;
      const std::size_t floats =
          std::min<std::size_t>(engram_chunk_floats_, total - at);
      write("peer-" + std::to_string(chunk) + ".f16", engram_peer_ + at, floats * 2);
      write("post-" + std::to_string(chunk) + ".f32", engram_post_ + at, floats * 4);
    }
    write("final.f32", engram_final_, total * sizeof(float));
    write("state.f32", engram_state_,
          static_cast<std::size_t>(T) * config_.hc_mult * config_.hidden_size * sizeof(float));
    write("rows.f32", engram_rows_kept_,
          static_cast<std::size_t>(T) * config_.engram_columns * config_.engram_head_dim * sizeof(float));
    FILE* f = std::fopen((dir + "/info.txt").c_str(), "w");
    if (f == nullptr) throw std::runtime_error("cannot open engram info");
    std::fprintf(f, "T %u\nlayer %u\nstart %zu\nhidden %u\nhc %u\nengram_columns %u\nengram_head_dim %u\nchunk_floats %zu\nchunks %zu\n",
                 T, kept - 1, current_->tokens.size(), config_.hidden_size, config_.hc_mult,
                 config_.engram_columns, config_.engram_head_dim, engram_chunk_floats_, chunks);
    std::fclose(f);
    std::fprintf(stderr, "[engram] kept layer %u, %u tokens, to %s\n", kept - 1, T, dir.c_str());
  }

  // A small hot-switch file holding one integer, or `fallback`.
  static int ArSwitch(const char* path, int fallback) {
    std::FILE* f = std::fopen(path, "r");
    if (f == nullptr) return fallback;
    int value = 0;
    const bool read = std::fscanf(f, "%d", &value) == 1;
    std::fclose(f);
    return read ? value : fallback;
  }

  void ResetArProbes() {
    Check(hipMemset(ar_diag_, 0xff, kArProbeSlots * sizeof(std::uint32_t)),
          "ar probes arm");
    // The three flags and the magnitude slot start at zero.
    for (const std::uint32_t slot : {0u, 3u, 6u, 9u}) {
      Check(hipMemset(ar_diag_ + slot, 0, sizeof(std::uint32_t)),
            "ar probes clear");
    }
  }

  // The gate's counters, eight words: see hy4_gate.
  static constexpr std::uint32_t kGateWords = 8;

  void ResetGateCounters() {
    Check(hipMemset(ar_gate_counters_, 0, kGateWords * sizeof(std::uint32_t)),
          "ar gate counters clear");
    // The lowest failing note starts out above every note.
    const std::uint32_t never = 0xffffffffu;
    Check(hipMemcpy(ar_gate_counters_ + 3, &never, sizeof(never),
                    hipMemcpyHostToDevice),
          "ar gate counters arm");
  }

  // Prints what the gate had to do since its last report, then resets it.
  void ReportGate(const char* where) {
    if (ar_gate_counters_ == nullptr) return;
    std::uint32_t counts[kGateWords] = {};
    Check(hipMemcpy(counts, ar_gate_counters_, sizeof(counts),
                    hipMemcpyDeviceToHost),
          "ar gate counters copy");
    if (counts[0] != 0 || counts[2] != 0) {
      std::fprintf(stderr,
                   "[gate] %s retried=%u max_tries=%u failed=%u"
                   " first(note %u block %u expected %08x found %08x)\n",
                   where, counts[0], counts[1], counts[2], counts[3],
                   counts[4], counts[5], counts[6]);
    }
    ResetGateCounters();
  }

  // Prints the all-reduce probes when any of them tripped, or the largest
  // staged value for a prefill chunk, then re-arms them.
  void ReportArProbes(const char* where) {
    if (ar_diag_ == nullptr) return;
    std::uint32_t slots[kArProbeSlots] = {};
    Check(hipMemcpy(slots, ar_diag_, sizeof(slots), hipMemcpyDeviceToHost),
          "ar probes copy");
    if (slots[0] != 0 || slots[3] != 0 || slots[6] != 0 ||
        std::strncmp(where, "prefill", 7) == 0) {
      // The magnitude slot is a float kept as its bits.
      float maxabs = 0.0f;
      Check(hipMemcpy(&maxabs, ar_maxabs_, sizeof(maxabs),
                      hipMemcpyDeviceToHost),
            "ar probes magnitude");
      std::fprintf(stderr,
                   "[nan] %s all-reduce peer=%u(note %u elt %u) local=%u"
                   "(note %u elt %u) sum=%u(note %u elt %u) local_maxabs=%g\n",
                   where, slots[0], slots[1], slots[2], slots[3], slots[4],
                   slots[5], slots[6], slots[7], slots[8], maxabs);
    }
    ResetArProbes();
  }

  // Queues the exchange and stages the partial into the RDMA window, the
  // registered MR the worker sends from. Returns without waiting.
  void ExchangeStage(Exchange& exchange) {
    exchange.half = UseArF16(exchange.site, exchange.count);
    const std::size_t bytes =
        static_cast<std::size_t>(exchange.count) *
        (exchange.half ? sizeof(__half) : sizeof(float));
    std::string error;
    if (!exchange.comm->QueuePartial(bytes, &exchange.queued, &error)) {
      throw std::runtime_error("TP2 all-reduce queue failed: " + error);
    }
    if (NoStep13() || NoStep13Ar()) {
      Check(hipMemsetAsync(exchange.queued.arrivals, 0, sizeof(std::uint32_t),
                           nullptr),
            "tp all-reduce arrivals reset");
    }
    if (exchange.pre_noop) CheckKernel(hy4_noop(), "tp all-reduce pre noop");
    if (exchange.pre_us != 0) {
      CheckKernel(hy4_spin_us(exchange.pre_us), "tp all-reduce pre pause");
    }
    if (exchange.probe_before) {
      CheckKernel(hy4_check_finite_note(exchange.data, exchange.count, 0,
                                        ar_diag_ + 3, exchange.note,
                                        ar_maxabs_),
                  "tp all-reduce local probe");
    }
    if (exchange.half) {
      CheckKernel(hy4_stage_partial_f16(exchange.data, exchange.queued.send,
                                        exchange.count,
                                        SumsOf(exchange.queued.send, bytes),
                                        exchange.queued.arrivals,
                                        exchange.queued.ready,
                                        exchange.queued.value),
                  "tp all-reduce stage f16");
    } else {
      CheckKernel(hy4_stage_partial(exchange.data, exchange.queued.send,
                                    exchange.count,
                                    SumsOf(exchange.queued.send, bytes),
                                    exchange.queued.arrivals,
                                    exchange.queued.ready, exchange.queued.value),
                  "tp all-reduce stage");
    }
  }

  // Holds the stream until the peer partial has arrived, then adds it.
  void ExchangeFinish(const Exchange& exchange) {
    CheckKernel(hy4_wait_value(exchange.queued.arrived, exchange.queued.value,
                               exchange.queued.wait_ticks,
                               exchange.queued.timed_out),
                "tp all-reduce wait");
    if (exchange.settle_us != 0) {
      CheckKernel(hy4_spin_us(exchange.settle_us), "tp all-reduce settle");
    }
    if (exchange.recheck) {
      const std::uint32_t payload = static_cast<std::uint32_t>(
          exchange.count * (exchange.half ? sizeof(__half) : sizeof(float)));
      CheckKernel(hy4_recheck(exchange.data, exchange.count,
                              exchange.half ? 1 : 0,
                              SumsOf(exchange.queued.send, payload),
                              exchange.queued.value, exchange.note,
                              ar_recheck_counters_),
                  "tp all-reduce recheck");
    }
    if (exchange.gate) {
      const std::uint32_t payload = static_cast<std::uint32_t>(
          exchange.count * (exchange.half ? sizeof(__half) : sizeof(float)));
      CheckKernel(hy4_gate(exchange.queued.peer, payload,
                           exchange.queued.value, ar_gate_tries_,
                           exchange.note, ar_gate_counters_),
                  "tp all-reduce gate");
    }
    if (exchange.half) {
      CheckKernel(hy4_add_rows_f16_peer(exchange.data, exchange.queued.peer,
                                        exchange.count),
                  "tp all-reduce add f16");
    } else {
      CheckKernel(hy4_add_rows(exchange.data, exchange.queued.peer,
                               exchange.count),
                  "tp all-reduce add");
    }
    if (exchange.engram_chunk >= 0) EngramDumpChunk(exchange);
    if (exchange.probe_after) {
      CheckKernel(hy4_check_finite_note(exchange.queued.peer, exchange.count,
                                        exchange.half ? 1 : 0, ar_diag_,
                                        exchange.note, ar_maxabs_),
                  "tp all-reduce peer probe");
      CheckKernel(hy4_check_finite_note(exchange.data, exchange.count, 0,
                                        ar_diag_ + 6, exchange.note,
                                        ar_maxabs_),
                  "tp all-reduce sum probe");
    }
  }

  void ExchangeChunk(float* data, std::uint32_t count,
                     std::int32_t engram_chunk, int site) {
    hipEvent_t profile[4] = {};
    ArmExchange(profile);
    // The peer partial of `count` floats, staged, waited for and added.
    Exchange exchange{.comm = comm_.get(),
                      .queued = {},
                      .data = data,
                      .count = count,
                      .half = false,
                      .note = ar_note_++,
                      .probe_before = ar_diag_ != nullptr && (ar_probe_mode_ & 1u) != 0,
                      .probe_after = ar_diag_ != nullptr && (ar_probe_mode_ & 2u) != 0,
                      .settle_us = ar_settle_us_,
                      .gate = ar_gate_on_ && ar_gate_counters_ != nullptr,
                      .pre_noop = ar_pre_noop_,
                      .pre_us = ar_pre_us_,
                      .recheck = ar_recheck_ && ar_recheck_counters_ != nullptr,
                      .engram_chunk = engram_chunk,
                      .site = site};
    ExchangeStage(exchange);
    if (profile[0] != nullptr) {
      Check(hipEventRecord(profile[1]), "tp all-reduce profile record");
      Check(hipEventRecord(profile[2]), "tp all-reduce profile record");
    }
    ExchangeFinish(exchange);
    CloseExchange(profile, site, count);
  }

  // The all-reduce of `device`: exchanged in place, chunk for chunk, each
  // chunk staged, waited for and added. `site` names the caller for the
  // exchange profile.
  void AllReduce(float* device, std::uint32_t count, int site,
                 std::int32_t engram_layer = -1) {
    // HY4_AR_TRACE: one line per collective, numbered per rank. A poisoned
    // communicator reports the sizes; this reports which call diverged first.
    if (std::getenv("HY4_AR_TRACE") != nullptr) {
      static std::uint64_t trace_seq = 0;
      std::fprintf(stderr, "[ar] %llu kind=%d count=%u pos=%zu\n",
                   static_cast<unsigned long long>(trace_seq++), site, count,
                   current_ != nullptr ? current_->tokens.size() : 0);
    }
    if (!comm_ || comm_->world_size() <= 1) {
      ++ar_count_;
      return;
    }
    ArmArProfile();
    ArmArProbes();
    if (!ar_samples_.empty()) DrainArProfile();
    // Each chunk stays inside the receive window.
    const std::uint32_t chunk_floats = std::min(ArChunkFloats(), 24u << 20);
    std::int32_t chunk_index = 0;
    for (std::uint32_t offset = 0; offset < count; offset += chunk_floats) {
      const std::uint32_t chunk = std::min(chunk_floats, count - offset);
      ++ar_count_;
      const auto ar_start = std::chrono::steady_clock::now();
      const std::int32_t engram_chunk =
          engram_layer >= 0 && EngramDumpReady(chunk_floats) &&
                  static_cast<std::uint32_t>(chunk_index) < kEngramDumpChunks
              ? chunk_index
              : -1;
      ExchangeChunk(device + offset, chunk, engram_chunk, site);
      ++chunk_index;
      dbg_ar_ms_ += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - ar_start)
                       .count();
      ++dbg_ar_calls_;
    }
  }

  bool AllReduceDeferAdd(float* device, std::uint32_t count, int site,
                         const void** peer_out, int* peer_mode_out) {
    *peer_out = nullptr;
    *peer_mode_out = 0;
    const std::uint32_t chunk_floats = std::min(ArChunkFloats(), 24u << 20);
    if (!comm_ || comm_->world_size() <= 1 || count == 0u ||
        count > chunk_floats || ar_diag_ != nullptr || ar_recheck_ ||
        std::getenv("HY4_AR_TRACE") != nullptr) {
      return false;
    }
    ArmArProfile();
    if (!ar_samples_.empty()) DrainArProfile();
    ++ar_count_;
    const auto ar_start = std::chrono::steady_clock::now();
    hipEvent_t profile[4] = {};
    ArmExchange(profile);
    Exchange exchange{.comm = comm_.get(),
                      .queued = {},
                      .data = device,
                      .count = count,
                      .half = false,
                      .note = ar_note_++,
                      .probe_before = false,
                      .probe_after = false,
                      .settle_us = ar_settle_us_,
                      .gate = ar_gate_on_ && ar_gate_counters_ != nullptr,
                      .pre_noop = ar_pre_noop_,
                      .pre_us = ar_pre_us_,
                      .recheck = false,
                      .engram_chunk = -1,
                      .site = site};
    ExchangeStage(exchange);
    if (profile[0] != nullptr) {
      Check(hipEventRecord(profile[1]), "tp all-reduce profile record");
      Check(hipEventRecord(profile[2]), "tp all-reduce profile record");
    }
    CheckKernel(hy4_wait_value(exchange.queued.arrived, exchange.queued.value,
                               exchange.queued.wait_ticks,
                               exchange.queued.timed_out),
                "tp all-reduce wait");
    if (exchange.settle_us != 0) {
      CheckKernel(hy4_spin_us(exchange.settle_us), "tp all-reduce settle");
    }
    if (exchange.gate) {
      const std::uint32_t payload = static_cast<std::uint32_t>(
          exchange.count * (exchange.half ? sizeof(__half) : sizeof(float)));
      CheckKernel(hy4_gate(exchange.queued.peer, payload,
                           exchange.queued.value, ar_gate_tries_,
                           exchange.note, ar_gate_counters_),
                  "tp all-reduce gate");
    }
    CloseExchange(profile, site, count);
    *peer_out = exchange.queued.peer;
    *peer_mode_out = exchange.half ? 1 : 2;
    dbg_ar_ms_ += std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - ar_start)
                      .count();
    ++dbg_ar_calls_;
    return true;
  }

  void StartOverlappedAllReduce(float* device, std::uint32_t count,
                                Communicator::QueuedPartial* queued) {
    if (std::getenv("HY4_AR_TRACE") != nullptr) {
      static std::uint64_t trace_seq = 0;
      std::fprintf(stderr, "[arq] %llu count=%u pos=%zu\n",
                   static_cast<unsigned long long>(trace_seq++), count,
                   current_ != nullptr ? current_->tokens.size() : 0);
    }
    ++ar_count_;
    if (!comm_ || comm_->world_size() <= 1) return;
    std::string error;
    if (!comm_->QueuePartial(static_cast<std::size_t>(count) * sizeof(float),
                             queued, &error)) {
      throw std::runtime_error("TP2 all-reduce queue failed: " + error);
    }
    StageQueued(*queued, device, count);
  }

  void FinishOverlappedAllReduce(float* device, std::uint32_t count,
                                 const Communicator::QueuedPartial& queued) {
    if (!comm_ || comm_->world_size() <= 1) return;
    FinishQueued(queued, device, count);
  }

  void Prefill(State& state, std::span<const int> tokens, bool want_logits) {
    current_ = &state;
    PrefillChunk(tokens, want_logits);
  }
  void PrefillBatch(std::span<State*> states, std::span<const int> tokens,
                    std::vector<std::int32_t>* argmax,
                    std::span<const std::uint32_t> positions = {}) {
    if (states.size() != tokens.size() || states.empty() ||
        states.size() > 8) {
      throw std::runtime_error(
          "batch prefill needs one state per token (at most 8)");
    }
    // The batched decode plan: one row per state, and the plan's sampling and
    // speculative rows want full logits.
    std::vector<std::uint32_t> identity(states.size());
    std::vector<std::uint32_t> at;
    for (std::uint32_t i = 0; i < identity.size(); ++i) {
      identity[i] = i;
      at.push_back(positions.empty() ? static_cast<std::uint32_t>(
                                           states[i]->tokens.size())
                                     : positions[i]);
    }
    PrefillBatchRows(states, tokens, identity, at, argmax, true);
  }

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
                        bool rank0_only_logits = false) {
    if (states.empty() || tokens.empty() ||
        state_indices.size() != tokens.size() ||
        positions.size() != tokens.size()) {
      throw std::runtime_error("invalid multi-row batch prefill");
    }
    // The drafter taps one row per state: the pass stored the state's last
    // hidden row under that state's tap buffer. `dfly_batch_row` is written for
    // parity with the single-row batch path, which never reads it.
    for (auto* state : states) {
      state->dfly_batch_row = 0;
      state->dfly_tap_base = 0;
      state->dfly_tap_rows = 1;
      state->dfly_tap_row = 0;
    }
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      if (state_indices[i] >= states.size()) {
        throw std::runtime_error("multi-row batch state index out of range");
      }
      if (positions[i] < states[state_indices[i]]->tokens.size() ||
          positions[i] >= context_) {
        throw std::runtime_error("multi-row batch position out of range");
      }
    }
    if (Hy4FileExists("/tmp/hy4-mixed-debug")) {
      std::fprintf(stderr, "[mixed] prefill_batch_rows states=%zu rows=%zu\n",
                   states.size(), tokens.size());
      std::fflush(stderr);
    }
    batch_states_ = states;
    batch_token_state_.assign(state_indices.begin(), state_indices.end());
    batch_token_pos_.assign(positions.begin(), positions.end());
    current_ = states[0];
    try {
      PrefillChunk(tokens, false, argmax, need_full_logits, argmax_first,
                   nullptr, rank0_only_logits);
    } catch (...) {
      batch_states_ = {};
      batch_token_state_.clear();
      batch_token_pos_.clear();
      throw;
    }
    batch_states_ = {};
    batch_token_state_.clear();
    batch_token_pos_.clear();
  }

  void SaveBatchSpecRow(State& state, std::uint32_t row) {
    if (row >= kMaxBatchVerifyRows) {
      throw std::runtime_error("batched verify row out of range");
    }
    Check(hipMemcpyAsync(
              state.spec_h,
              verify_rows_ + static_cast<std::size_t>(row) *
                                 config_.hidden_size,
              static_cast<std::size_t>(config_.hidden_size) * sizeof(float),
              hipMemcpyDeviceToDevice, nullptr),
          "batch spec h store");
    state.spec_valid = true;
  }

  std::size_t StateTokenCount(const State& state) const {
    return state.tokens.size();
  }
  bool HasSpecHidden(const State& state) const {
    return state.spec_h != nullptr && state.spec_valid;
  }

  void PrepareBatchSpecState(State& state, std::uint32_t rows) {
    state.dfly_tap_base = 0;
    state.dfly_tap_rows = rows;
    state.dfly_tap_row = 0;
  }

  void CommitBatchSpecState(State& state, std::size_t keep,
                            std::uint32_t accepted) {
    if (state.tokens.size() > keep) state.tokens.resize(keep);
    if (accepted < state.dfly_tap_rows) {
      state.dfly_tap_row = accepted;
    } else {
      state.dfly_tap_rows = 0;
    }
    const std::uint32_t kpool =
        std::max<std::uint32_t>(1, config_.indexer_kpool);
    for (auto& ix : state.indexers) {
      ix.pool_count = static_cast<std::uint32_t>(keep / kpool);
      ix.pool_f16_synced = std::min(ix.pool_f16_synced, ix.pool_count);
    }
  }
  void CopyBatchLogits(std::size_t tokens, std::span<float> out) const {
    if (tokens == 0 || out.size() < tokens * config_.vocab_size ||
        verify_logits_ == nullptr) {
      throw std::runtime_error("no batch logits to copy");
    }
    Check(hipMemcpy(out.data(), verify_logits_,
                    tokens * config_.vocab_size * sizeof(float),
                    hipMemcpyDeviceToHost),
          "batch logits copy");
  }
  void CopyBatchLogitsRange(std::size_t row_offset, std::size_t rows,
                            std::span<float> out) const {
    if (rows == 0 || row_offset + rows > kMaxBatchVerifyRows ||
        out.size() < rows * config_.vocab_size || verify_logits_ == nullptr) {
      throw std::runtime_error("batch logits range out of bounds");
    }
    Check(hipMemcpy(out.data(),
                    verify_logits_ + row_offset * config_.vocab_size,
                    rows * config_.vocab_size * sizeof(float),
                    hipMemcpyDeviceToHost),
          "batch logits range copy");
  }
  void SyncBatchVerifyDecisions(
      std::span<Hy4Engine::BatchVerifyDecision> decisions) {
    if (decisions.empty() || !comm_ || comm_->world_size() <= 1) return;
    const std::size_t words = decisions.size() * 3u;
    if (words > 2u * kMaxBatchVerifyRows) {
      throw std::runtime_error("batch verify sync size out of range");
    }
    if (batch_draft_ids_ == nullptr) {
      batch_draft_ids_ = NewDevice<float>(2 * kMaxBatchVerifyRows);
    }
    std::vector<float> pkt(words, 0.0F);
    if (rank_ == 0) {
      for (std::size_t i = 0; i < decisions.size(); ++i) {
        pkt[3u * i + 0u] = static_cast<float>(decisions[i].accepted);
        pkt[3u * i + 1u] = static_cast<float>(decisions[i].corrected);
        pkt[3u * i + 2u] = decisions[i].stopped ? 1.0F : 0.0F;
      }
    }
    Check(hipMemcpy(batch_draft_ids_, pkt.data(), words * sizeof(float),
                    hipMemcpyHostToDevice),
          "batch verify sync upload");
    AllReduce(batch_draft_ids_, static_cast<std::uint32_t>(words), kArSync);
    Check(hipMemcpy(pkt.data(), batch_draft_ids_, words * sizeof(float),
                    hipMemcpyDeviceToHost),
          "batch verify sync download");
    if (rank_ != 0) {
      for (std::size_t i = 0; i < decisions.size(); ++i) {
        decisions[i].accepted =
            pkt[3u * i + 0u] >= 0.0F
                ? static_cast<std::uint32_t>(pkt[3u * i + 0u] + 0.5F)
                : 0u;
        decisions[i].corrected =
            pkt[3u * i + 1u] >= -0.5F
                ? static_cast<int>(pkt[3u * i + 1u] + 0.5F)
                : -1;
        decisions[i].stopped = pkt[3u * i + 2u] >= 0.5F;
      }
    }
  }

  std::vector<float> Evaluate(State& state, int token, bool want_logits = true) {
    current_ = &state;
    state.restored_logits.clear();
    RefreshStep5bToggles();
    const bool eval_trace =
        std::getenv("HY4_DETAIL_TIMING") != nullptr;
    if (eval_trace) {
      if (eval_start_ == nullptr) {
        Check(hipEventCreate(&eval_start_), "eval start event");
        Check(hipEventCreate(&eval_end_), "eval end event");
      }
      Check(hipEventRecord(eval_start_), "eval start");
    }
    const auto eval_start = std::chrono::steady_clock::now();
    const bool eval_prof =
        std::getenv("HY4_EVAL_PROFILE") != nullptr ||
        Hy4FileExists("/tmp/hy4-eval-profile");
    if (eval_prof && eval_ev_.empty()) {
      eval_ev_.resize(static_cast<std::size_t>(run_layers_) * 4 + 2);
      for (auto& ev : eval_ev_) Check(hipEventCreate(&ev), "eval event");
    }
    dbg_ar_ms_ = 0.0;
    dbg_ar_calls_ = 0;
    dbg_attn_ms_ = 0.0;
    dbg_moe_ms_ = 0.0;
    if (current_->tokens.size() >= context_) {
      throw std::runtime_error("context is full");
    }
    const std::uint32_t pos = static_cast<std::uint32_t>(current_->tokens.size());
    const int trace_pos = LayerTraceTargetPos();
    const bool ltrace =
        trace_pos >= 0 && pos == static_cast<std::uint32_t>(trace_pos);
    EnsureState(*current_, pos + 1);
    const std::uint32_t hc = config_.hc_mult;
    const std::uint32_t hidden = config_.hidden_size;
    const bool hc_fused = HcFused();

    CheckKernel(hy4_embedding(token_embd_.data, TypeCode(token_embd_.type),
                              token, config_.vocab_size, hidden, hc,
                              hc_state_),
                "embedding");

    for (std::uint32_t il = 0; il < run_layers_; ++il) {
      const DeviceLayer& l = layers_[il];
      if (l.engram_index >= 0 && std::getenv("HY4_NO_ENGRAM") == nullptr) {
        AddEngram(l, il, token, pos);
        if (ltrace) {
          LogLayerTrace("ltrace-eng", "eval", pos, 1, il, hc_state_,
                        hc * hidden);
        }
      }

      const std::uint32_t cur_pos = pos;
      const std::uint32_t graph_pos = cur_pos;
      (void)graph_pos;

      // Attention hyper-connection pre-mix.
      if (hc_fused) {
        CheckKernel(hy4_hc_norm_mix(hc_state_, l.hc_attn_fn.as<float>(),
                                    hc_mixes_, 1, hc * hidden, 2 * hc,
                                    config_.rms_eps),
                    "hc attn norm mix");
      } else {
        CheckKernel(hy4_rms_norm(hc_state_, nullptr, flat_norm_, 1,
                                 hc * hidden, config_.rms_eps),
                    "hc attn norm");
        DenseMatvec(l.hc_attn_fn, flat_norm_, hc_mixes_, 2 * hc,
                    hc * hidden);
      }
      CheckKernel(hy4_hc_mix(hc_mixes_, l.hc_attn_scale.as<float>(),
                             l.hc_attn_base.as<float>(), hc,
                             config_.hc_magnitude, config_.hc_eps, hc_pre_,
                             hc_post_),
                  "hc attn mix");
      CheckKernel(hy4_hc_reduce(hc_state_, hc_pre_, hc, hidden, cur_),
                  "hc attn reduce");
      CheckKernel(hy4_rms_norm(cur_, l.attn_norm.as<float>(), norm_, 1, hidden,
                               config_.rms_eps),
                  "attn norm");
      if (eval_prof) Check(hipEventRecord(eval_ev_[il * 4]), "eval ev");
      const auto attn_start = std::chrono::steady_clock::now();
      Attention(l, il, pos);
      if (eval_prof) Check(hipEventRecord(eval_ev_[il * 4 + 1]), "eval ev");
      dbg_attn_ms_ += std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - attn_start)
                          .count();

      CheckKernel(hy4_hc_post(hc_state_, attn_out_, hc_post_, hc, hidden,
                              hc_next_),
                  "hc attn post");
      std::swap(hc_state_, hc_next_);
      if (ltrace) {
        LogLayerTrace("ltrace-attn", "eval", pos, 1, il, hc_state_,
                      hc * hidden);
      }
      if (const char* layer_env = std::getenv("HY4_DUMP_ATTN_LAYER")) {
        if (il == static_cast<std::uint32_t>(std::atoi(layer_env))) {
          if (const char* path = std::getenv("HY4_DUMP_ATTN_FILE")) {
            DumpState(*current_, path);
          }
        }
      }

      // FFN hyper-connection pre-mix.
      if (hc_fused) {
        CheckKernel(hy4_hc_norm_mix(hc_state_, l.hc_ffn_fn.as<float>(),
                                    hc_mixes_, 1, hc * hidden, 2 * hc,
                                    config_.rms_eps),
                    "hc ffn norm mix");
      } else {
        CheckKernel(hy4_rms_norm(hc_state_, nullptr, flat_norm_, 1,
                                 hc * hidden, config_.rms_eps),
                    "hc ffn norm");
        DenseMatvec(l.hc_ffn_fn, flat_norm_, hc_mixes_, 2 * hc, hc * hidden);
      }
      CheckKernel(hy4_hc_mix(hc_mixes_, l.hc_ffn_scale.as<float>(),
                             l.hc_ffn_base.as<float>(), hc,
                             config_.hc_magnitude, config_.hc_eps, hc_pre_,
                             hc_post_),
                  "hc ffn mix");
      CheckKernel(hy4_hc_reduce(hc_state_, hc_pre_, hc, hidden, cur_),
                  "hc ffn reduce");
      CheckKernel(hy4_rms_norm(cur_, l.ffn_norm.as<float>(), norm_, 1, hidden,
                               config_.rms_eps),
                  "ffn norm");

      if (eval_prof) Check(hipEventRecord(eval_ev_[il * 4 + 2]), "eval ev");
      const auto ffn_start = std::chrono::steady_clock::now();
      if (l.dense_ffn) {
        DenseFfn(l, il);
      } else {
        MoE(l, il);
      }
      if (eval_prof) Check(hipEventRecord(eval_ev_[il * 4 + 3]), "eval ev");
      dbg_moe_ms_ += std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - ffn_start)
                         .count();

      CheckKernel(hy4_rms_norm(ffn_out_, l.ffn_post_norm.as<float>(), norm_, 1,
                               hidden, config_.rms_eps),
                  "ffn post norm");
      CheckKernel(hy4_hc_post(hc_state_, norm_, hc_post_, hc, hidden,
                              hc_next_),
                  "hc ffn post");
      std::swap(hc_state_, hc_next_);
      if (ltrace) {
        LogLayerTrace("ltrace", "eval", pos, 1, il, hc_state_, hc * hidden);
      }
      if (std::getenv("HY4_DEBUG_LAYERS") != nullptr) {
        Check(hipDeviceSynchronize(), "layer debug sync");
        std::vector<float> state(hc * hidden);
        Check(hipMemcpy(state.data(), hc_state_,
                        state.size() * sizeof(float), hipMemcpyDeviceToHost),
              "layer debug copy");
        std::uint64_t h = 1469598103934665603ULL;
        for (float v : state) {
          std::uint32_t bits = 0;
          std::memcpy(&bits, &v, sizeof(bits));
          h = (h ^ bits) * 1099511628211ULL;
        }
        std::fprintf(stderr, "[layer] rank%u il=%u hash=%016llx first=%.6f\n",
                     rank_, il, static_cast<unsigned long long>(h), state[0]);
      }
    }

    // Same output head as prefill, including the TP2 vocab split. The
    // previous decode path duplicated the unsplit head here, so the split
    // only ever helped prefill.
    if (eval_prof) {
      Check(hipEventRecord(eval_ev_[static_cast<std::size_t>(run_layers_) * 4]),
            "eval ev head in");
    }
    OutputHead(hc_state_);
    RememberSpecH();
    if (want_logits) DumpLogits("eval");
    if (eval_prof) {
      Check(hipEventRecord(
                eval_ev_[static_cast<std::size_t>(run_layers_) * 4 + 1]),
            "eval ev head out");
      Check(hipDeviceSynchronize(), "eval profile sync");
      double attn = 0.0, moe = 0.0, head = 0.0;
      for (std::uint32_t i = 0; i < run_layers_; ++i) {
        float a = 0.0F, m = 0.0F;
        Check(hipEventElapsedTime(&a, eval_ev_[i * 4], eval_ev_[i * 4 + 1]),
              "eval ev elapsed");
        Check(hipEventElapsedTime(&m, eval_ev_[i * 4 + 2],
                                  eval_ev_[i * 4 + 3]),
              "eval ev elapsed");
        attn += a;
        moe += m;
      }
      float h = 0.0F;
      Check(hipEventElapsedTime(
                &h, eval_ev_[static_cast<std::size_t>(run_layers_) * 4],
                eval_ev_[static_cast<std::size_t>(run_layers_) * 4 + 1]),
            "eval ev elapsed");
      head = h;
      std::fprintf(stderr,
                   "[eval] gpu attn=%.1f moe=%.1f head=%.1f total=%.1f ms\n",
                   attn, moe, head, attn + moe + head);
    }
    if (std::getenv("HY4_LAYER_TIMING") != nullptr ||
        Hy4FileExists("/tmp/hy4-layer-timing")) {
      const double total = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - eval_start)
                               .count();
      std::fprintf(stderr,
                   "[hy4] decode token %.1f ms: attn %.1f moe %.1f ar %.1f "
                   "(%llu calls)\n",
                   total, dbg_attn_ms_, dbg_moe_ms_, dbg_ar_ms_,
                   static_cast<unsigned long long>(dbg_ar_calls_));
    }
    if (eval_trace) Check(hipEventRecord(eval_end_), "eval end");
    current_->tokens.push_back(token);
    return {};
  }

  // Debug: append the current logit row to $HY4_DUMP_LOGITS as
  // "<tag>\n" + vocab floats, so two runs can be compared bit for bit.
  void DumpLogits(const char* tag) {
    const char* path = std::getenv("HY4_DUMP_LOGITS");
    if (path == nullptr) return;
    std::vector<float> host(config_.vocab_size);
    if (hipMemcpy(host.data(), logits_,
                  host.size() * sizeof(float), hipMemcpyDeviceToHost) !=
        hipSuccess) {
      return;
    }
    FILE* f = std::fopen(path, "ab");
    if (f == nullptr) return;
    std::fwrite(tag, 1, std::strlen(tag), f);
    std::fwrite("\n", 1, 1, f);
    std::fwrite(host.data(), sizeof(float), host.size(), f);
    std::fclose(f);
  }

  void DumpInt(const std::string& path, const std::int32_t* ptr,
               std::size_t count) {
    Check(hipDeviceSynchronize(), "dump int sync");
    std::vector<std::int32_t> data(count);
    Check(hipMemcpy(data.data(), ptr, count * sizeof(std::int32_t),
                    hipMemcpyDeviceToHost),
          "dump int copy");
    FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) throw std::runtime_error("cannot open int dump");
    std::fwrite(data.data(), sizeof(std::int32_t), data.size(), f);
    std::fclose(f);
  }

  void DumpRaw(const std::string& path, const void* ptr, std::size_t bytes) {
    Check(hipDeviceSynchronize(), "dump raw sync");
    std::vector<std::uint8_t> data(bytes);
    Check(hipMemcpy(data.data(), ptr, bytes, hipMemcpyDeviceToHost),
          "dump raw copy");
    FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) throw std::runtime_error("cannot open raw dump");
    std::fwrite(data.data(), 1, data.size(), f);
    std::fclose(f);
  }

  void DumpBuffer(const std::string& path, const void* ptr,
                  std::size_t count) {
    Check(hipDeviceSynchronize(), "dump buffer sync");
    std::vector<float> data(count);
    Check(hipMemcpy(data.data(), ptr, count * sizeof(float),
                    hipMemcpyDeviceToHost),
          "dump buffer copy");
    FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) throw std::runtime_error("cannot open buffer dump");
    std::fwrite(data.data(), sizeof(float), data.size(), f);
    std::fclose(f);
  }

  // Writes what the probes kept of every layer's last row, and the KV cache
  // of the layers around `bad`, to a new directory under ~/gufo-ops/hy4, for
  // a look at why the chunk's attention went non-finite.
  void DumpBadLayer(std::uint32_t bad, std::uint32_t T) {
    if (row_heads_ == nullptr || current_ == nullptr) return;
    const std::string dir =
        std::string(std::getenv("HOME") ? std::getenv("HOME") : ".") +
        "/gufo-ops/hy4/dump-" + std::to_string(std::time(nullptr)) + "-r" +
        std::to_string(rank_);
    std::filesystem::create_directories(dir);
    const std::size_t layers = run_layers_;
    const auto write = [&](const std::string& file, const void* device,
                           std::size_t bytes) {
      std::vector<std::uint8_t> data(bytes);
      Check(hipMemcpy(data.data(), device, bytes, hipMemcpyDeviceToHost),
            "dump copy");
      FILE* f = std::fopen((dir + "/" + file).c_str(), "wb");
      if (f == nullptr) throw std::runtime_error("cannot open " + file);
      std::fwrite(data.data(), 1, bytes, f);
      std::fclose(f);
    };
    const std::uint32_t hidden = config_.hidden_size;
    const std::uint32_t width = config_.kv_row_width;
    const std::uint32_t latent = config_.kv_lora_rank;
    write("norm.f32", row_norm_, layers * hidden * sizeof(float));
    write("out.f32", row_out_, layers * hidden * sizeof(float));
    write("q.f16", row_q_,
          layers * archive_heads_ * width * sizeof(std::uint16_t));
    write("heads.f32", row_heads_,
          layers * archive_heads_ * latent * sizeof(float));
    write("cells.i32", row_cells_,
          layers * archive_cells_ * sizeof(std::int32_t));
    // A sliding-window layer keeps fewer rows than a long prompt has tokens.
    const std::size_t rows = current_->tokens.size() + T;
    for (std::uint32_t il = 0; il < run_layers_; ++il) {
      const std::size_t kept = layers_[il].is_swa ? SwaRows() : context_;
      write("kv-" + std::to_string(il) + ".f16", current_->kv_cache[il],
            std::min(rows, kept) * KvRowBytes());
    }
    FILE* f = std::fopen((dir + "/info.txt").c_str(), "w");
    if (f == nullptr) throw std::runtime_error("cannot open info");
    std::fprintf(f, "T %u\nstart %zu\nbad %u\nlayers %zu\nhidden %u\n"
                    "kv_row_width %u\nkv_lora_rank %u\nkey_length_mla %u\n"
                    "rotary_dim %u\narchive_heads %u\narchive_cells %u\n"
                    "kpool %u\ntop_k %u\nselect_tail %d\nvalue_length_mla %u\n"
                    "swa_rows %u\n",
                 T, current_->tokens.size(), bad, layers, hidden, width, latent,
                 config_.key_length_mla, config_.rotary_dim, archive_heads_,
                 archive_cells_, config_.indexer_kpool, config_.indexer_top_k,
                 config_.indexer_select_tail ? 1 : 0,
                 config_.value_length_mla, SwaRows());
    for (std::uint32_t il = 0; il < run_layers_; ++il) {
      std::fprintf(f, "layer %u heads %u indexer %d pool_count %u\n", il,
                   layers_[il].heads, layers_[il].owns_indexer ? 1 : 0,
                   current_->indexers[il].pool_count);
    }
    std::fclose(f);
    std::fprintf(stderr, "[nan] dumped layer %u to %s\n", bad, dir.c_str());
  }

  void DumpState(State& state, const std::string& path) {
    current_ = &state;
    Check(hipDeviceSynchronize(), "dump state sync");
    std::vector<float> data(config_.hc_mult * config_.hidden_size);
    Check(hipMemcpy(data.data(), hc_state_,
                    data.size() * sizeof(float), hipMemcpyDeviceToHost),
          "dump state copy");
    FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) throw std::runtime_error("cannot open state dump");
    std::fwrite(data.data(), sizeof(float), data.size(), f);
    std::fclose(f);
  }

  void PrintFinalStats() {
    Check(hipDeviceSynchronize(), "final stats sync");
    std::vector<float> data(config_.hidden_size);
    Check(hipMemcpy(data.data(), final_norm_,
                    data.size() * sizeof(float), hipMemcpyDeviceToHost),
          "final stats copy");
    float lo = data[0], hi = data[0];
    double sum = 0.0, sq = 0.0;
    for (float v : data) {
      lo = std::min(lo, v);
      hi = std::max(hi, v);
      sum += v;
      sq += static_cast<double>(v) * v;
    }
    const double mean = sum / data.size();
    std::fprintf(stderr,
                 "[hy4] final hidden min=%.5f max=%.5f mean=%.5f rms=%.5f\n",
                 lo, hi, mean, std::sqrt(sq / data.size()));
  }

  void DebugOutputPipeline() {
    std::vector<float> x(config_.hidden_size);
    std::vector<float> gamma(config_.hidden_size);
    Check(hipMemcpy(x.data(), final_, x.size() * sizeof(float),
                    hipMemcpyDeviceToHost),
          "debug final copy");
    Check(hipMemcpy(gamma.data(), output_norm_.data,
                    gamma.size() * sizeof(float), hipMemcpyDeviceToHost),
          "debug norm copy");
    double ss = 0.0;
    for (float v : x) ss += static_cast<double>(v) * v;
    const float inv = 1.0F / std::sqrt(ss / x.size() + config_.rms_eps);
    std::vector<float> norm(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) norm[i] = x[i] * inv * gamma[i];
    std::vector<float> got(config_.hidden_size);
    Check(hipMemcpy(got.data(), final_norm_, got.size() * sizeof(float),
                    hipMemcpyDeviceToHost),
          "debug normed copy");
    double diff = 0.0;
    for (std::size_t i = 0; i < norm.size(); ++i) {
      diff = std::max(diff, static_cast<double>(std::abs(norm[i] - got[i])));
    }
    std::fprintf(stderr, "[hy4] norm ref-check maxdiff=%.6g\n", diff);

    const std::size_t row_bytes =
        static_cast<std::size_t>(config_.hidden_size) * sizeof(std::uint16_t);
    std::vector<std::uint16_t> w5(row_bytes * 5 / sizeof(std::uint16_t));
    Check(hipMemcpy(w5.data(), output_.data, row_bytes * 5,
                    hipMemcpyDeviceToHost),
          "debug output copy");
    auto bf16 = [](std::uint16_t h) {
      const std::uint32_t u = static_cast<std::uint32_t>(h) << 16;
      float f = 0.0F;
      std::memcpy(&f, &u, sizeof(f));
      return f;
    };
    for (int r = 0; r < 5; ++r) {
      double dot = 0.0;
      for (std::uint32_t i = 0; i < config_.hidden_size; ++i) {
        dot += static_cast<double>(got[i]) *
               bf16(w5[r * config_.hidden_size + i]);
      }
      std::fprintf(stderr, "[hy4] output row %d cpu=%.6f\n", r, dot);
    }
  }

  std::vector<float> LogitsHost() {
    Check(hipDeviceSynchronize(), "sync logits");
    if (comm_ && comm_->world_size() > 1) {
      std::string error;
      if (!comm_->CheckQueued(&error)) {
        throw std::runtime_error("TP2 queued exchange failed: " + error);
      }
    }
    std::vector<float> out(config_.vocab_size);
    Check(hipMemcpy(out.data(), logits_, out.size() * sizeof(float),
                    hipMemcpyDeviceToHost),
          "copy logits");
    return out;
  }

  std::vector<float> LogitsHost(const State& state) {
    if (state.restored_logits.size() == config_.vocab_size) {
      return state.restored_logits;
    }
    return LogitsHost();
  }

  void SetStateLogits(State& state, std::span<const float> values) {
    state.restored_logits.assign(values.begin(), values.end());
  }

  void PushToken(int token) { current_->tokens.push_back(token); }
  static bool SpeculationEnabled() {
    const char* v = std::getenv("HY4_SPEC_K");
    int n = v != nullptr ? std::atoi(v) : 0;
    if (std::FILE* f = std::fopen("/tmp/hy4-spec-k", "r")) {
      int file_n = 0;
      if (std::fscanf(f, "%d", &file_n) == 1) n = file_n;
      std::fclose(f);
    }
    return n > 0;
  }

  static void DebugStream(const char* tag) {
    if (std::getenv("HY4_DRAIN_DEBUG") != nullptr) {
      const hipError_t q = hipStreamQuery(nullptr);
      std::fprintf(stderr, "[drain] %s: %s\n", tag, hipGetErrorString(q));
    }
  }

  void RememberSpecH() {
    // With no draft width the saved hidden row is never consumed. Skipping
    // the async copy also keeps the per-token Drain from waiting on an
    // otherwise idle stream (about 16 ms on this TP2 setup).
    if (current_ == nullptr || current_->spec_h == nullptr ||
        !SpeculationEnabled()) {
      DebugStream("spec-skip");
      return;
    }
    Check(hipMemcpyAsync(current_->spec_h, final_norm_,
                         static_cast<std::size_t>(config_.hidden_size) *
                             sizeof(float),
                         hipMemcpyDeviceToDevice, nullptr),
          "spec h store");
    current_->spec_valid = true;
  }

  static void ResetNgramIndex(State& s) noexcept {
    if (!s.ngram_head.empty()) {
      std::fill(s.ngram_head.begin(), s.ngram_head.end(), -1);
    }
    s.ngram_prev.clear();
    s.ngram_indexed = 0u;
    s.ngram_crc_pos = 0u;
    s.tokens_crc_acc = 2166136261u;
    s.tokens_crc6 = 0u;
    s.ngram_last_tok = -1;
    s.pld_cooldown = 0u;
    s.pld_streak = 0u;
    s.pld_fail_shift = 0u;
  }

  static std::uint32_t Hash3Gram(std::int32_t t0, std::int32_t t1,
                                 std::int32_t t2) noexcept {
    std::uint32_t h = static_cast<std::uint32_t>(t0) * 2654435761u;
    h ^= static_cast<std::uint32_t>(t1) * 2246822519u;
    h = (h << 13) | (h >> 19);
    h = (h + static_cast<std::uint32_t>(t2)) * 3266489917u;
    return h ^ (h >> 16);
  }

  static void SyncNgramIndex(State& s) {
    const std::uint32_t n = static_cast<std::uint32_t>(s.tokens.size());
    if (n < s.ngram_crc_pos || s.ngram_indexed > n ||
        (s.ngram_crc_pos > 0u &&
         s.tokens[s.ngram_crc_pos - 1u] != s.ngram_last_tok)) {
      const std::uint32_t keep_cd = s.pld_cooldown;
      const std::uint32_t keep_st = s.pld_streak;
      const std::uint32_t keep_fs = s.pld_fail_shift;
      ResetNgramIndex(s);
      s.pld_cooldown = keep_cd;
      s.pld_streak = keep_st;
      s.pld_fail_shift = keep_fs;
    }
    if (n == 0u) return;
    if (s.ngram_head.empty()) {
      s.ngram_head.assign(State::kNgramBuckets, -1);
    }
    if (s.ngram_prev.size() < n) {
      s.ngram_prev.resize(n, -1);
    }
    for (std::uint32_t p = s.ngram_crc_pos; p < n; ++p) {
      s.tokens_crc_acc =
          (s.tokens_crc_acc * 16777619u) ^
          static_cast<std::uint32_t>(s.tokens[p] + 1);
    }
    if (s.ngram_crc_pos < n) {
      s.tokens_crc6 =
          ((s.tokens_crc_acc >> 26) ^ (s.tokens_crc_acc >> 20) ^
           (s.tokens_crc_acc >> 12) ^ s.tokens_crc_acc) &
          0x3Fu;
      s.ngram_crc_pos = n;
      s.ngram_last_tok = s.tokens[n - 1u];
    }
    const std::uint32_t start_i = std::max<std::uint32_t>(2u, s.ngram_indexed);
    for (std::uint32_t i = start_i; i + 1u < n; ++i) {
      const std::uint32_t b =
          Hash3Gram(s.tokens[i - 2u], s.tokens[i - 1u], s.tokens[i]) &
          (State::kNgramBuckets - 1u);
      s.ngram_prev[i] = s.ngram_head[b];
      s.ngram_head[b] = static_cast<std::int32_t>(i);
    }
    if (n >= 3u && s.ngram_indexed < n - 1u) {
      s.ngram_indexed = n - 1u;
    }
  }

  static void LookupPromptNgram(State& s, std::span<const int> tail,
                                std::uint32_t max_out,
                                std::vector<int>* out_cont,
                                std::uint32_t* out_match_len,
                                std::vector<int>* out_alt_cont = nullptr) {
    out_cont->clear();
    *out_match_len = 0u;
    if (out_alt_cont != nullptr) out_alt_cont->clear();
    const std::size_t hist_n = s.tokens.size();
    const std::size_t V = hist_n + tail.size();
    if (max_out == 0u || tail.empty() || hist_n < 4u || V < 3u) return;
    SyncNgramIndex(s);
    if (s.ngram_head.empty()) return;
    const auto at = [&](std::size_t idx) -> std::int32_t {
      return idx < hist_n ? s.tokens[idx]
                          : static_cast<std::int32_t>(tail[idx - hist_n]);
    };
    const std::int32_t q0 = at(V - 3u);
    const std::int32_t q1 = at(V - 2u);
    const std::int32_t q2 = at(V - 1u);
    if (q0 < 0 || q1 < 0 || q2 < 0) return;
    const std::uint32_t b =
        Hash3Gram(q0, q1, q2) & (State::kNgramBuckets - 1u);
    std::uint32_t best_mlen = 0u;
    std::int32_t best_pos = -1;
    std::uint32_t alt_mlen = 0u;
    std::int32_t alt_pos = -1;
    std::uint32_t probes = 0u;
    for (std::int32_t pos = s.ngram_head[b];
         pos >= 2 && probes < 64u;
         pos = s.ngram_prev[static_cast<std::size_t>(pos)], ++probes) {
      const std::size_t upos = static_cast<std::size_t>(pos);
      if (upos + 1u >= hist_n) continue;
      if (s.tokens[upos] != q2 || s.tokens[upos - 1u] != q1 ||
          s.tokens[upos - 2u] != q0) {
        continue;
      }
      std::uint32_t mlen = 3u;
      while (mlen < 8u && upos >= mlen && V > mlen &&
             s.tokens[upos - mlen] == at(V - 1u - mlen)) {
        ++mlen;
      }
      if (mlen > best_mlen) {
        if (best_pos >= 0 && best_mlen >= 4u &&
            s.tokens[static_cast<std::size_t>(best_pos) + 1u] !=
                s.tokens[upos + 1u] &&
            best_mlen > alt_mlen) {
          alt_mlen = best_mlen;
          alt_pos = best_pos;
        }
        best_mlen = mlen;
        best_pos = pos;
        if (best_mlen == 8u && (out_alt_cont == nullptr || alt_pos >= 0)) {
          break;
        }
      } else if (out_alt_cont != nullptr && mlen >= 4u && mlen > alt_mlen &&
                 best_pos >= 0 &&
                 s.tokens[upos + 1u] !=
                     s.tokens[static_cast<std::size_t>(best_pos) + 1u]) {
        alt_mlen = mlen;
        alt_pos = pos;
      }
    }
    if (best_pos < 0) return;
    *out_match_len = best_mlen;
    const std::size_t bstart = static_cast<std::size_t>(best_pos) + 1u;
    const std::size_t bend = std::min<std::size_t>(hist_n, bstart + max_out);
    out_cont->reserve(bend - bstart);
    for (std::size_t p = bstart; p < bend; ++p) {
      out_cont->push_back(static_cast<int>(s.tokens[p]));
    }
    if (out_alt_cont != nullptr && alt_pos >= 0 &&
        s.tokens[static_cast<std::size_t>(alt_pos) + 1u] !=
            s.tokens[bstart]) {
      const std::size_t astart = static_cast<std::size_t>(alt_pos) + 1u;
      const std::size_t aend =
          std::min<std::size_t>(hist_n, astart + std::min<std::uint32_t>(max_out, 3u));
      out_alt_cont->reserve(aend - astart);
      for (std::size_t p = astart; p < aend; ++p) {
        out_alt_cont->push_back(static_cast<int>(s.tokens[p]));
      }
    }
  }

  void Reset(State& state) {
    current_ = &state;
    state.spec_valid = false;
    state.restored_spec_valid = false;
    state.restored_logits.clear();
    state.dfly_tap_rows = 0;
    state.dfly_tap_row = 0;
    state.dfly_tap_base = 0;
    ResetNgramIndex(state);
    state.vision_prompt.reset();
    state.encoded_images.clear();
    state.rope = {};
    state.rope_prefix_len = 0;
    state.rope_delta = 0;
    state.rope_images_count = 0;
    current_->tokens.clear();
    // A K/V region allocated whole is zeroed as it was at creation. The
    // pages of a demand-mapped one go back to the pool: a session that lost
    // its state has no rows to keep, and its next write maps zero pages.
    // (Unmapping a page takes tens of microseconds here; a remap from the
    // pool no device drain.) The regions are trimmed first, so the account's
    // own trim releases nothing and tells no peer of a reclaim it did not
    // make.
    if (current_->account) {
      if (current_->kv_region) current_->kv_region->TrimTo(0);
      if (current_->pool_region) current_->pool_region->TrimTo(0);
      if (current_->pool_f16_region) current_->pool_f16_region->TrimTo(0);
      (void)current_->account->TrimTo(0);
    } else if (current_->kv_region) {
      Check(hipMemset(current_->kv_region->data(), 0,
                      current_->kv_region->bytes()),
            "reset kv region");
    }
    for (std::uint32_t il = 0; il < run_layers_; ++il) {
      if (layers_[il].is_swa)
        Check(hipMemset(current_->kv_cache[il], 0,
                        static_cast<std::size_t>(SwaRows()) *
                            config_.kv_row_width * sizeof(__half)),
              "reset sliding-window kv");
      if (layers_[il].owns_indexer) {
        IndexerState& st = current_->indexers[il];
        const std::size_t iv_bytes =
            static_cast<std::size_t>(IndexerRingRows()) *
            config_.indexer_head_dim * sizeof(float);
        Check(hipMemset(st.iv, 0, iv_bytes), "reset indexer iv");
        Check(hipMemset(st.ig, 0, iv_bytes), "reset indexer ig");
        st.pool_count = 0;
        st.pool_f16_synced = 0;
      }
    }
  }
  [[nodiscard]] std::uint32_t Context() const { return context_; }
  [[nodiscard]] std::uint32_t RunLayers() const { return run_layers_; }
  [[nodiscard]] std::size_t WeightBytes() const {
    return weight_bytes_ +
           (vision_encoder_ ? vision_encoder_->ResidentBytes() : 0) +
           (npu_offload_ ? npu_offload_->ResidentBytes() : 0);
  }
  [[nodiscard]] bool HasVision() const { return vision_encoder_ != nullptr; }
  [[nodiscard]] const Hy4VisionConfig& VisionConfig() const {
    if (!vision_encoder_) {
      throw std::invalid_argument("vision sidecar is not loaded");
    }
    return vision_encoder_->config();
  }
  [[nodiscard]] const std::string& VisionIdentity() const {
    if (!vision_encoder_) {
      throw std::invalid_argument("vision sidecar is not loaded");
    }
    return vision_encoder_->identity();
  }
  void PrepareVisionForServing() {
    if (vision_encoder_) vision_encoder_->PrepareForServing();
  }
  void ConfigureVision(State& state,
                       std::shared_ptr<const Hy4VisionPrompt> prompt) {
    if (!prompt || prompt->rope.images.empty()) {
      state.vision_prompt.reset();
      state.encoded_images.clear();
      state.rope = {};
      state.rope_prefix_len = 0;
      state.rope_delta = 0;
      state.rope_images_count = 0;
      return;
    }
    prompt->rope.Validate(context_);
    const auto count =
        static_cast<std::uint32_t>(prompt->rope.images.size());
    if (count > state.rope_images_cap) {
      if (state.rope_images_dev != nullptr) {
        Check(hipFree(state.rope_images_dev), "free state rope images");
        state.rope_images_dev = nullptr;
        state.rope_images_cap = 0;
      }
      Check(hipMalloc(&state.rope_images_dev,
                      std::size_t{count} * sizeof(Hy4DeviceImageGrid)),
            "alloc state rope images");
      state.rope_images_cap = count;
    }
    std::vector<Hy4DeviceImageGrid> grids(count);
    for (std::uint32_t i = 0; i < count; ++i) {
      grids[i] = {prompt->rope.images[i].offset, prompt->rope.images[i].height,
                  prompt->rope.images[i].width};
    }
    Check(hipMemcpy(state.rope_images_dev, grids.data(),
                    std::size_t{count} * sizeof(Hy4DeviceImageGrid),
                    hipMemcpyHostToDevice),
          "copy state rope images");
    state.rope_images_count = count;
    state.rope = prompt->rope;
    state.rope_prefix_len = prompt->rope.PrefixLength();
    state.rope_delta = prompt->rope.Delta();
    state.vision_prompt = std::move(prompt);
    state.encoded_images.assign(state.vision_prompt->images.size(), nullptr);
  }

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
  void EncodeImagesDataParallel(State& state, std::uint64_t start_pos) {
    const auto& images = state.vision_prompt->images;
    std::vector<std::size_t> missing;
    missing.reserve(images.size());
    for (std::size_t idx = 0; idx < images.size(); ++idx) {
      if (state.encoded_images[idx]) continue;
      const std::uint64_t img_end =
          static_cast<std::uint64_t>(images[idx].grid.offset) +
          images[idx].grid.TokenCount();
      // Images already behind this chunk are never injected again: the serial
      // loop cannot reach them either, so neither rank encodes them.
      if (img_end <= start_pos) continue;
      missing.push_back(idx);
    }
    const std::size_t pairs = missing.size() / 2u;
    if (pairs == 0u) return;
    // Every payload is checked before the first exchange, so a missing image
    // fails both ranks locally instead of stranding one at an exchange.
    for (const std::size_t idx : missing) {
      if (!images[idx].pixels) {
        throw std::invalid_argument("image payload is missing");
      }
    }
    const std::uint32_t width = config_.hidden_size;
    const std::size_t max_chunk =
        (std::min<std::size_t>(std::size_t{24} << 20,
                               comm_->MaxPartialBytes()) /
         sizeof(float)) *
        sizeof(float);
    if (max_chunk == 0u) return;
    for (std::size_t p = 0; p < pairs; ++p) {
      const std::size_t idx_a = missing[2u * p];
      const std::size_t idx_b = missing[2u * p + 1u];
      const std::uint64_t rows_a = images[idx_a].grid.TokenCount();
      const std::uint64_t rows_b = images[idx_b].grid.TokenCount();
      const std::size_t bytes_a =
          static_cast<std::size_t>(rows_a) * width * sizeof(float);
      const std::size_t bytes_b =
          static_cast<std::size_t>(rows_b) * width * sizeof(float);
      // Both ranks carry the larger of the two images, so the chunk count and
      // every chunk's byte count are identical on both sides.
      const std::size_t pair_bytes = std::max(bytes_a, bytes_b);
      const bool rank0 = comm_->rank() == 0u;
      const std::size_t own_idx = rank0 ? idx_a : idx_b;
      const std::size_t peer_idx = rank0 ? idx_b : idx_a;
      const std::uint64_t own_rows = rank0 ? rows_a : rows_b;
      const std::uint64_t peer_rows = rank0 ? rows_b : rows_a;
      const std::size_t own_bytes = rank0 ? bytes_a : bytes_b;
      const std::size_t peer_bytes = rank0 ? bytes_b : bytes_a;
      auto emb_own = vision_encoder_->Encode(*images[own_idx].pixels);
      if (!emb_own || emb_own->rows() != own_rows ||
          emb_own->width() != width) {
        throw std::runtime_error("vision embedding shape mismatch");
      }
      state.encoded_images[own_idx] = emb_own;
      auto emb_peer = Hy4VisionEncoder::AllocateEmbedding(
          static_cast<std::uint32_t>(peer_rows), width);
      if (!emb_peer) {
        throw std::runtime_error("vision embedding allocation failed");
      }
      // This rank's image may be the smaller of the pair while the exchange
      // carries pair_bytes, so a chunk that runs past own_bytes needs a live
      // GPU pointer of chunk_bytes to hand over. Zeroed once: the padded
      // bytes are read by neither rank.
      std::unique_ptr<GpuBuffer> pad_buf;
      if (own_bytes < pair_bytes) {
        pad_buf = std::make_unique<GpuBuffer>(std::min(max_chunk, pair_bytes));
        Check(hipMemsetAsync(pad_buf->ptr, 0, pad_buf->bytes, nullptr),
              "multi-image DP pad");
      }
      for (std::size_t off = 0; off < pair_bytes; off += max_chunk) {
        const std::size_t chunk_bytes = std::min(max_chunk, pair_bytes - off);
        const float* send_ptr = nullptr;
        if (off + chunk_bytes <= own_bytes) {
          // Wholly inside this rank's embedding: no copy at all.
          send_ptr = emb_own->data() + (off / sizeof(float));
        } else {
          if (off < own_bytes && pad_buf != nullptr) {
            Check(hipMemcpyAsync(pad_buf->ptr,
                                 emb_own->data() + (off / sizeof(float)),
                                 own_bytes - off, hipMemcpyDeviceToDevice,
                                 nullptr),
                  "multi-image DP tail");
          }
          send_ptr = static_cast<const float*>(pad_buf->ptr);
        }
        std::string error;
        const float* peer_ptr =
            comm_->ExchangePartial(send_ptr, chunk_bytes, nullptr, &error);
        if (peer_ptr == nullptr) {
          throw std::runtime_error("multi-image DP exchange failed: " + error);
        }
        // Queued on the default stream before the next exchange starts, which
        // is the communicator's requirement for its reused window.
        if (off < peer_bytes) {
          const std::size_t copy_bytes = std::min(chunk_bytes, peer_bytes - off);
          Check(hipMemcpyAsync(
                    emb_peer->mutable_data() + (off / sizeof(float)), peer_ptr,
                    copy_bytes, hipMemcpyDeviceToDevice, nullptr),
                "multi-image DP copy peer");
        }
      }
      Check(hipStreamSynchronize(nullptr), "multi-image DP sync");
      state.encoded_images[peer_idx] = emb_peer;
      // Both ranks keep both images, so a later chunk of this prompt (or a
      // re-encode of the same pixels) hits the LRU on either rank.
      vision_encoder_->CacheEmbedding(*images[peer_idx].pixels, emb_peer);
    }
  }

  void InjectImageEmbeddings(State& state, std::uint32_t start_pos,
                             std::uint32_t T) {
    if (!state.vision_prompt || state.vision_prompt->images.empty()) return;
    if (!vision_encoder_) {
      throw std::invalid_argument("image input requires --mmproj");
    }
    const auto& images = state.vision_prompt->images;
    if (state.encoded_images.size() != images.size()) {
      state.encoded_images.assign(images.size(), nullptr);
    }
    const std::uint64_t chunk_end = static_cast<std::uint64_t>(start_pos) + T;
    // Step 24 Track C: the extra pass only runs when an image overlapping this
    // chunk is still unencoded and at least 2 remaining images can pair up;
    // single-image prompts pay zero extra RDMA, and multi-image prompts settle
    // Step24MultiImgDpEnabled() with a 4-byte AllReduce so an asymmetric
    // /tmp/hy4-no-step24-imgdp on one rank can never deadlock RDMA.
    if (comm_ != nullptr && comm_->world_size() == 2) {
      std::size_t unencoded_remaining = 0;
      bool needs_encode = false;
      for (std::size_t idx = 0; idx < images.size(); ++idx) {
        if (state.encoded_images[idx]) continue;
        const std::uint64_t img_start = images[idx].grid.offset;
        const std::uint64_t img_end =
            img_start + images[idx].grid.TokenCount();
        if (img_end <= start_pos) continue;
        ++unencoded_remaining;
        if (img_start < chunk_end) needs_encode = true;
      }
      if (needs_encode && unencoded_remaining >= 2u &&
          SyncTp2BoolAnd(Step24MultiImgDpEnabled())) {
        EncodeImagesDataParallel(state, start_pos);
      }
    }
    for (std::size_t idx = 0; idx < state.vision_prompt->images.size(); ++idx) {
      const auto& img = state.vision_prompt->images[idx];
      const std::uint64_t img_start = img.grid.offset;
      const std::uint64_t img_end = img_start + img.grid.TokenCount();
      const std::uint64_t ov_b =
          std::max<std::uint64_t>(start_pos, img_start);
      const std::uint64_t ov_e = std::min<std::uint64_t>(chunk_end, img_end);
      if (ov_b >= ov_e) continue;
      if (!state.encoded_images[idx]) {
        if (!img.pixels) {
          throw std::invalid_argument("image payload is missing");
        }
        const unsigned patches =
            (img.pixels->width / 16u) * (img.pixels->height / 16u);
        if (comm_ != nullptr && comm_->world_size() == 2u) {
          // Step 25: both ranks must enter (or skip) the TP2 collectives
          // together; evaluate both enable and min-patches inside one 8-byte
          // AllReduce so even an asymmetric /tmp/hy4-vit-tp-min-patches or
          // one-sided LRU eviction can never deadlock RDMA.
          const bool local_en =
              Step25TpVitEnabled() && patches >= Step25TpVitMinPatches();
          auto cached =
              local_en ? vision_encoder_->LookupEmbedding(*img.pixels,
                                                          /*tp2=*/true)
                       : nullptr;
          bool both_en = false;
          bool both_hit = false;
          SyncTpVitDecision(local_en, cached != nullptr, &both_en, &both_hit);
          if (both_en) {
            if (both_hit) {
              state.encoded_images[idx] = std::move(cached);
            } else {
              state.encoded_images[idx] =
                  vision_encoder_->EncodeTp2(*img.pixels, comm_.get());
            }
          } else {
            state.encoded_images[idx] = vision_encoder_->Encode(*img.pixels);
          }
        } else {
          state.encoded_images[idx] = vision_encoder_->Encode(*img.pixels);
        }
      }
      const auto& emb = state.encoded_images[idx];
      if (!emb || emb->rows() != img.grid.TokenCount() ||
          emb->width() != config_.hidden_size) {
        throw std::runtime_error("vision embedding shape mismatch");
      }
      CheckKernel(
          hy4_inject_image_embeddings(
              b_hc_state_, emb->data(), static_cast<std::uint32_t>(ov_b - start_pos),
              static_cast<std::uint32_t>(ov_b - img_start),
              static_cast<std::uint32_t>(ov_e - ov_b), config_.hc_mult,
              config_.hidden_size),
          "inject image embeddings");
    }
  }

  [[nodiscard]] std::span<const std::int32_t> MaskEngramHistory(
      const State& s, std::vector<std::int32_t>* scratch) const {
    if (!s.HasVisionRope()) return s.tokens;
    *scratch = s.tokens;
    for (const auto& img : s.rope.images) {
      const std::size_t b = std::min<std::size_t>(img.offset, scratch->size());
      const std::size_t e = std::min<std::size_t>(
          std::uint64_t{img.offset} + img.TokenCount(), scratch->size());
      for (std::size_t p = b; p < e; ++p) (*scratch)[p] = -1;
    }
    return *scratch;
  }

  [[nodiscard]] std::span<const std::int32_t> MaskEngramSlice(
      const State& s, std::span<const std::int32_t> tokens,
      std::uint32_t start_pos, std::vector<std::int32_t>* scratch) const {
    if (!s.HasVisionRope() || start_pos >= s.rope_prefix_len) return tokens;
    scratch->assign(tokens.begin(), tokens.end());
    for (std::size_t t = 0; t < scratch->size(); ++t) {
      const std::uint64_t p = std::uint64_t{start_pos} + t;
      if (p < s.rope_prefix_len &&
          s.rope.ContainsImageToken(static_cast<std::uint32_t>(p))) {
        (*scratch)[t] = -1;
      }
    }
    return *scratch;
  }

  void ApplyRopePairs(const State& s, float* x, std::uint32_t n_tokens,
                      std::uint32_t heads, std::uint32_t rot,
                      std::uint32_t pos0, float theta, const char* what) const {
    if (s.HasVisionRope() && pos0 < s.rope_prefix_len) {
      CheckKernel(hy4_rope_pairs_mrope(x, n_tokens, heads, rot, pos0,
                                       s.DeviceRope(), theta),
                  what);
    } else {
      CheckKernel(hy4_rope_pairs(x, n_tokens, heads, rot, s.TextRopePos(pos0),
                                 theta),
                  what);
    }
  }

  void StoreKvRingF16(const State& s, const float* kv, const float* norm_weight,
                      void* cache, std::uint32_t n_tokens,
                      std::uint32_t kv_width, std::uint32_t v_width,
                      std::uint32_t rot, std::uint32_t pos0,
                      std::uint32_t cache_row0, std::uint32_t ring_capacity,
                      float theta, float eps, const char* what) const {
    if (s.HasVisionRope() && pos0 < s.rope_prefix_len) {
      CheckKernel(hy4_kv_store_ring_f16_mrope(
                      kv, norm_weight, cache, n_tokens, kv_width, v_width, rot,
                      pos0, cache_row0, ring_capacity, s.DeviceRope(), theta,
                      eps),
                  what);
    } else {
      CheckKernel(hy4_kv_store_ring_f16(kv, norm_weight, cache, n_tokens,
                                        kv_width, v_width, rot,
                                        s.TextRopePos(pos0), cache_row0,
                                        ring_capacity, theta, eps),
                  what);
    }
  }

  void RopeTailTokens(const State& s, float* x, std::uint32_t tokens,
                      std::uint32_t heads, std::uint32_t width,
                      std::uint32_t rot, std::uint32_t pos0, float theta,
                      const char* what) const {
    if (s.HasVisionRope() && pos0 < s.rope_prefix_len) {
      CheckKernel(hy4_rope_tail_tokens_mrope(x, tokens, heads, width, rot, pos0,
                                             s.DeviceRope(), theta),
                  what);
    } else {
      CheckKernel(hy4_rope_tail_tokens(x, tokens, heads, width, rot,
                                       s.TextRopePos(pos0), theta),
                  what);
    }
  }

  void IndexerPoolOne(const State& s, const float* iv, const float* ig,
                      const float* ape, const float* norm_weight,
                      float* pool_out, std::uint32_t group_start,
                      std::uint32_t kpool, std::uint32_t width,
                      std::uint32_t rot, float theta, float eps,
                      const char* what) const {
    if (s.HasVisionRope() && group_start < s.rope_prefix_len) {
      CheckKernel(hy4_indexer_pool_mrope(iv, ig, ape, norm_weight, pool_out,
                                         group_start, kpool, width, rot,
                                         s.DeviceRope(), theta, eps),
                  what);
    } else {
      CheckKernel(hy4_indexer_pool(iv, ig, ape, norm_weight, pool_out,
                                   s.TextRopePos(group_start), kpool, width,
                                   rot, theta, eps),
                  what);
    }
  }
  [[nodiscard]] const hy4::Config& config() const { return config_; }
  [[nodiscard]] const gufo::core::GgufReader* reader_for_tokenizer() const {
    return reader_.get();
  }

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

  void DebugHash(const char* label, const void* ptr, std::size_t count) {
    if (std::getenv("HY4_DEBUG_ATTN") == nullptr) return;
    Check(hipDeviceSynchronize(), "debug attn sync");
    std::vector<float> data(count);
    Check(hipMemcpy(data.data(), ptr, count * sizeof(float),
                    hipMemcpyHostToDevice),
          "debug attn copy");
    std::uint64_t h = 1469598103934665603ULL;
    for (float v : data) {
      std::uint32_t bits = 0;
      std::memcpy(&bits, &v, sizeof(bits));
      h = (h ^ bits) * 1099511628211ULL;
    }
    std::fprintf(stderr, "[attn] rank%u %s hash=%016llx first=%.6f\n", rank_,
                 label, static_cast<unsigned long long>(h), data[0]);
  }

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

  DeviceTensor UploadFull(const hy4::TensorRef& t, const char* label) {
    if (t.empty()) return {};
    const std::size_t bytes = t.SizeBytes();
    auto b = std::make_unique<GpuBuffer>(bytes);
    UploadMapped(t.data, b->ptr, bytes, label);
    if (fast_upload_ != nullptr && bytes >= (std::size_t{16} << 20)) {
      fast_upload_->EvictPageCache(t.data, bytes);
    }
    weight_bytes_ += bytes;
    DeviceTensor d;
    d.data = b->ptr;
    d.type = t.type;
    d.cols = static_cast<std::uint32_t>(t.cols);
    d.rows = static_cast<std::uint32_t>(t.rows);
    d.experts = static_cast<std::uint32_t>(t.experts);
    buffers_.push_back(std::move(b));
    return d;
  }

  // Copies `bytes` of the model's file mapping to the device in pieces
  // through a host buffer, never straight from the mapping. A device copy
  // from a file mapping registers its pages with the GPU driver's shared
  // virtual memory; once the kernel reclaims them, the driver reads the
  // mapping back in, and every virtual-memory call made meanwhile (a
  // session state page mapped) waits for that: minutes of disk reads on
  // one rank while the other rank waits at its exchange.
  void UploadMapped(const void* source, void* dest, std::size_t bytes,
                    const char* label) {
    const auto* from = static_cast<const std::uint8_t*>(source);
    auto* to = static_cast<std::uint8_t*>(dest);
    if (fast_upload_ != nullptr) {
      constexpr std::size_t kPiece = FastUploadPool::kChunk;
      constexpr std::size_t kStripe = std::size_t{1} << 20;
      // Step 23 Track 3: read the shard file directly when this span lives in
      // a mapped region. The data still lands in pinned host memory, so the
      // SVM invariant (never a device copy straight from a file mapping) is
      // untouched. Any short read falls back to the mapping copy.
      int pread_fd = -1;
      std::uint64_t pread_base = 0;
      const bool pread_ok =
          fast_upload_->ResolveFileSpan(from, bytes, &pread_fd, &pread_base);
      for (std::size_t done = 0; done < bytes;) {
        const std::size_t n = std::min(kPiece, bytes - done);
        if (!pread_ok && done + n < bytes) {
          const std::size_t next_n = std::min(kPiece, bytes - (done + n));
          FastUploadPool::AdviseInterior(from + done + n, next_n,
                                         MADV_WILLNEED);
        }
        std::uint8_t* dst = fast_upload_->AcquireSlot(label);
        if (pread_ok) {
          if (n >= (std::size_t{2} << 20)) {
            const std::uint64_t stripes = (n + kStripe - 1u) / kStripe;
            fast_upload_->ParallelFor(
                stripes, [&](std::uint64_t s0, std::uint64_t s1) {
                  const std::size_t off =
                      static_cast<std::size_t>(s0) * kStripe;
                  const std::size_t end =
                      std::min(n, static_cast<std::size_t>(s1) * kStripe);
                  if (end <= off) return;
                  if (!FastUploadPool::PreadExact(pread_fd, dst + off,
                                                  end - off,
                                                  pread_base + done + off)) {
                    std::memcpy(dst + off, from + done + off, end - off);
                  }
                });
          } else if (!FastUploadPool::PreadExact(pread_fd, dst, n,
                                                 pread_base + done)) {
            std::memcpy(dst, from + done, n);
          }
        } else if (n >= (std::size_t{2} << 20)) {
          constexpr std::size_t kStripeMmap = std::size_t{256} << 10;
          const std::uint64_t stripes = (n + kStripeMmap - 1u) / kStripeMmap;
          fast_upload_->ParallelFor(
              stripes, [&](std::uint64_t s0, std::uint64_t s1) {
                const std::size_t off =
                    static_cast<std::size_t>(s0) * kStripeMmap;
                const std::size_t end =
                    std::min(n, static_cast<std::size_t>(s1) * kStripeMmap);
                if (end > off) {
                  std::memcpy(dst + off, from + done + off, end - off);
                }
              });
        } else {
          std::memcpy(dst, from + done, n);
        }
        fast_upload_->SubmitSlot(to + done, n, label);
        done += n;
      }
      return;
    }
    constexpr std::size_t kPiece = std::size_t{64} << 20;
    if (upload_staging_.size() != kPiece) upload_staging_.resize(kPiece);
    for (std::size_t done = 0; done < bytes;) {
      const std::size_t n = std::min(kPiece, bytes - done);
      std::memcpy(upload_staging_.data(), from + done, n);
      Check(hipMemcpy(to + done, upload_staging_.data(), n,
                      hipMemcpyHostToDevice),
            label);
      done += n;
    }
  }

  // A Q8_0 mirror of a BF16 tensor. Used only by the draft block and by the
  // draft's LM head: the target path keeps its original weights.
  DeviceTensor MakeQ8Mirror(const DeviceTensor& src, const char* label) {
    if (fast_upload_ != nullptr) {
      fast_upload_->Sync(label);
    }
    if (src.empty() ||
        (src.type != GgmlType::kBF16 && src.type != GgmlType::kF32) ||
        src.cols == 0 || src.cols % 32 != 0 || src.rows == 0) {
      return src;
    }
    const std::uint64_t elements = static_cast<std::uint64_t>(src.rows) *
                                   src.cols * src.experts;
    const std::size_t bytes =
        static_cast<std::size_t>(elements / 32) * 34;
    auto b = std::make_unique<GpuBuffer>(bytes);
    if (src.type == GgmlType::kF32) {
      CheckKernel(hy4_f32_to_q8_0(static_cast<const float*>(src.data), b->ptr,
                                 elements, nullptr),
                  label);
    } else {
      CheckKernel(hy4_bf16_to_q8_0(src.data, b->ptr, elements, nullptr),
                  label);
    }
    DeviceTensor d;
    d.data = b->ptr;
    d.type = GgmlType::kQ8_0;
    d.cols = src.cols;
    d.rows = src.rows;
    d.experts = src.experts;
    buffers_.push_back(std::move(b));
    return d;
  }

  DeviceTensor MakeQ4KFromQ8Mirror(const DeviceTensor& src, const char* label) {
    if (src.empty() || src.type != GgmlType::kQ8_0 || src.cols == 0 ||
        src.cols % 256 != 0) {
      return src;
    }
    const std::uint64_t total_rows =
        static_cast<std::uint64_t>(src.rows) * src.experts;
    if (total_rows == 0 || total_rows > 0xffffffffULL) {
      return src;
    }
    const std::size_t bytes =
        static_cast<std::size_t>(total_rows) * (src.cols / 256) * 144;
    auto b = std::make_unique<GpuBuffer>(bytes);
    CheckKernel(hy4_q8_0_to_q4_k(src.data, b->ptr,
                                 static_cast<std::uint32_t>(total_rows),
                                 src.cols, nullptr),
                label);
    DeviceTensor d;
    d.data = b->ptr;
    d.type = GgmlType::kQ4_K;
    d.cols = src.cols;
    d.rows = src.rows;
    d.experts = src.experts;
    buffers_.push_back(std::move(b));
    return d;
  }

  const DeviceTensor& DflyHead() const {
    if (!NoStep14() && !NoStep14Head() && !dfly_head_q4k_.empty()) {
      return dfly_head_q4k_;
    }
    return draft_head_.empty() ? output_ : draft_head_;
  }

  const DeviceTensor& DflyCorrGate() const {
    return (!NoStep14() && !NoStep14Head() && !dfly_corr_gate_q4k_.empty())
               ? dfly_corr_gate_q4k_
               : dfly_corr_gate_;
  }

  const DeviceTensor& DflyCorrUp() const {
    return (!NoStep14() && !NoStep14Head() && !dfly_corr_up_q4k_.empty())
               ? dfly_corr_up_q4k_
               : dfly_corr_up_;
  }

  const DeviceTensor& DflyCorrDown() const {
    return (!NoStep14() && !NoStep14Head() && !dfly_corr_down_q4k_.empty())
               ? dfly_corr_down_q4k_
               : dfly_corr_down_;
  }

  // Quantize a [experts, rows, cols] tensor expert by expert into one Q8
  // buffer, reading each expert through a window so the file is never fully
  // resident.
  DeviceTensor UploadDflyExperts(DflySafeTensors& st, const std::string& name,
                                 std::uint32_t experts, std::uint64_t rows,
                                 std::uint64_t cols, const char* label) {
    const std::size_t per_expert = static_cast<std::size_t>(rows) * cols;
    if (per_expert % 32 != 0)
      throw std::runtime_error(std::string("dfly moe shape: ") + label);
    const std::size_t blocks = per_expert / 32;
    DeviceTensor d;
    d.rows = static_cast<std::uint32_t>(rows * experts);
    d.cols = static_cast<std::uint32_t>(cols);
    d.experts = experts;
    d.type = GgmlType::kQ8_0;
    d.data = NewDevice<DflyQ8Block>(blocks * experts);
    std::vector<float> host;
    std::vector<DflyQ8Block> q(blocks);
    std::string error;
    for (std::uint32_t e = 0; e < experts; ++e) {
      if (!st.ReadSlice(name, static_cast<std::uint64_t>(e) * per_expert,
                        per_expert, &host, &error))
        throw std::runtime_error("dfly: " + error);
      for (std::size_t b = 0; b < blocks; ++b) {
        const float* v = host.data() + b * 32;
        float amax = 0.0F;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(v[i]));
        const float scale = amax / 127.0F;
        const float inv = scale > 0.0F ? 1.0F / scale : 0.0F;
        q[b].d = __float2half(scale);
        for (int i = 0; i < 32; ++i)
          q[b].qs[i] = static_cast<std::int8_t>(std::lrintf(v[i] * inv));
      }
      Check(hipMemcpy(d.as<DflyQ8Block>() + e * blocks, q.data(),
                      blocks * sizeof(DflyQ8Block), hipMemcpyHostToDevice),
            label);
    }
    return d;
  }

  void MirrorDraftLayerToQ8(DeviceLayer& d) {
    d.wq_a = MakeQ8Mirror(d.wq_a, "draft wq_a q8");
    d.wq_b = MakeQ8Mirror(d.wq_b, "draft wq_b q8");
    d.wkv_a_mqa = MakeQ8Mirror(d.wkv_a_mqa, "draft wkv q8");
    d.wk_b = MakeQ8Mirror(d.wk_b, "draft wk_b q8");
    d.wv_b = MakeQ8Mirror(d.wv_b, "draft wv_b q8");
    d.wo = MakeQ8Mirror(d.wo, "draft wo q8");
    d.attn_gate = MakeQ8Mirror(d.attn_gate, "draft attn_gate q8");
    d.router = MakeQ8Mirror(d.router, "draft router q8");
    d.routed_down = MakeQ8Mirror(d.routed_down, "draft routed_down q8");
    d.routed_up = MakeQ8Mirror(d.routed_up, "draft routed_up q8");
    d.gate_exps = MakeQ8Mirror(d.gate_exps, "draft gate_exps q8");
    d.up_exps = MakeQ8Mirror(d.up_exps, "draft up_exps q8");
    d.down_exps = MakeQ8Mirror(d.down_exps, "draft down_exps q8");
    d.gate_shexp = MakeQ8Mirror(d.gate_shexp, "draft gate_shexp q8");
    d.up_shexp = MakeQ8Mirror(d.up_shexp, "draft up_shexp q8");
    d.down_shexp = MakeQ8Mirror(d.down_shexp, "draft down_shexp q8");
    d.nextn_eh_proj = MakeQ8Mirror(d.nextn_eh_proj, "draft eh_proj q8");
  }

  DeviceTensor UploadDfly(const std::vector<float>& host, std::uint64_t rows,
                          std::uint64_t cols, bool quantize,
                          const char* label) {
    DeviceTensor d;
    d.rows = static_cast<std::uint32_t>(rows);
    d.cols = static_cast<std::uint32_t>(cols);
    d.experts = 1;
    std::size_t bytes = 0;
    std::vector<DflyQ8Block> blocks;
    if (quantize) {
      if (cols % 32 != 0 || host.size() != rows * cols) {
        throw std::runtime_error(std::string("dfly shape: ") + label);
      }
      blocks.resize(rows * cols / 32);
      for (std::size_t b = 0; b < blocks.size(); ++b) {
        const float* v = host.data() + b * 32;
        float amax = 0.0F;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(v[i]));
        const float scale = amax / 127.0F;
        const float inv = scale > 0.0F ? 1.0F / scale : 0.0F;
        blocks[b].d = __float2half(scale);
        for (int i = 0; i < 32; ++i) {
          blocks[b].qs[i] =
              static_cast<std::int8_t>(std::lrintf(v[i] * inv));
        }
      }
      bytes = blocks.size() * sizeof(DflyQ8Block);
      d.type = GgmlType::kQ8_0;
    } else {
      bytes = host.size() * sizeof(float);
      d.type = GgmlType::kF32;
    }
    auto b = std::make_unique<GpuBuffer>(bytes);
    Check(hipMemcpy(b->ptr,
                    quantize ? static_cast<const void*>(blocks.data())
                             : static_cast<const void*>(host.data()),
                    bytes, hipMemcpyHostToDevice),
          label);
    d.data = b->ptr;
    buffers_.push_back(std::move(b));
    return d;
  }

  void LoadDfly(const std::string& path) {
    if (config_.hidden_size != 3072 || config_.kv_lora_rank != 512 ||
        config_.rotary_dim != 64 || config_.NopeDim() != 192 ||
        config_.q_lora_rank != 1024 || config_.value_length_mla != 256) {
      std::fprintf(stderr, "[dfly] dimensions do not match this checkpoint\n");
      return;
    }
    DflySafeTensors st;
    std::string error;
    if (!st.Open(path, &error)) {
      std::fprintf(stderr, "[dfly] %s\n", error.c_str());
      return;
    }
    constexpr std::uint64_t kHidden = 3072, kHeads = 32, kQLora = 1024,
                           kKvLora = 512, kNope = 192, kRope = 64,
                           kHeadK = kNope + kRope, kHeadV = 256,
                           kLatent = kKvLora + kRope, kInter = 9216;
    std::vector<float> host;
    auto matrix = [&](const std::string& name, std::uint64_t rows,
                      std::uint64_t cols, DeviceTensor* out) {
      if (!st.Read(name, {rows, cols}, &host, &error)) {
        throw std::runtime_error("dfly: " + error);
      }
      *out = UploadDfly(host, rows, cols, true, name.c_str());
    };
    auto vector = [&](const std::string& name, std::uint64_t n,
                      DeviceTensor* out) {
      if (!st.Read(name, {n}, &host, &error)) {
        throw std::runtime_error("dfly: " + error);
      }
      *out = UploadDfly(host, 1, n, false, name.c_str());
    };
    const std::string top = "model.dfly_layers.";
    // The file states its own geometry. A converted checkpoint carries
    // `block_size` and `target_layers`; a file without them is the original
    // 5-layer, block-8 drafter.
    std::uint32_t dfly_layers = 0;
    while (st.Has(top + std::to_string(dfly_layers) + ".input_layernorm.weight"))
      ++dfly_layers;
    if (dfly_layers == 0 || dfly_layers > kDflyLayersMax) {
      std::fprintf(stderr, "[dfly] unsupported layer count %u\n", dfly_layers);
      return;
    }
    std::vector<float> geo;
    if (st.Read(top + "block_size", {1}, &geo, nullptr) && geo.size() == 1) {
      const auto block = static_cast<std::uint32_t>(std::lround(geo.front()));
      if (block < 2 || block > kDflyBlockMax) {
        std::fprintf(stderr, "[dfly] unsupported block size %u\n", block);
        return;
      }
      dfly_block_ = block;
    }
    geo.clear();
    if (st.Read(top + "target_layers", {dfly_layers}, &geo, nullptr) &&
        geo.size() == dfly_layers) {
      dfly_taps_.clear();
      for (const float value : geo)
        dfly_taps_.push_back(static_cast<std::uint32_t>(std::lround(value)));
    }
    // Test knob: run a drafter outside its trained block. Slots past the
    // trained block are out of distribution, so this exists to measure what
    // they are worth, never to serve.
    if (std::FILE* f = std::fopen("/tmp/hy4-dfly-block", "r")) {
      unsigned value = 0;
      if (std::fscanf(f, "%u", &value) == 1 && value >= 2 &&
          value <= kDflyBlockMax)
        dfly_block_ = value;
      std::fclose(f);
    }
    if (dfly_taps_.size() != dfly_layers) {
      std::fprintf(stderr, "[dfly] %u draft layers need %u target layers\n",
                   dfly_layers, dfly_layers);
      return;
    }
    for (const std::uint32_t tl : dfly_taps_) {
      if (tl >= layers_.size() || layers_[tl].is_swa ||
          !layers_[tl].owns_indexer) {
        std::fprintf(stderr,
                     "[dfly] target layer %u is not a sparse indexer layer\n",
                     tl);
        return;
      }
    }
    {
      std::vector<std::uint64_t> dims;
      if (st.Shape(top + "0.mlp.gate_proj.weight", &dims) && dims.size() == 2 &&
          dims[0] >= 1 && dims[0] <= (std::uint64_t{1} << 16))
        dfly_inter_ = static_cast<std::uint32_t>(dims[0]);
    }
    const bool moe = st.Has(top + "0.mlp.experts.gate_up_proj");
    dfly_layers_.resize(dfly_layers);
    for (std::uint32_t i = 0; i < dfly_layers; ++i) {
      DflyLayer& l = dfly_layers_[i];
      const std::string p = top + std::to_string(i) + ".";
      const std::string a = p + "self_attn.";
      vector(p + "input_layernorm.weight", kHidden, &l.attn_norm);
      matrix(a + "q_a_proj.weight", kQLora, kHidden, &l.q_a);
      vector(a + "q_a_layernorm.weight", kQLora, &l.q_a_norm);
      matrix(a + "q_b_proj.weight", kHeads * kHeadK, kQLora, &l.q_b);
      matrix(a + "kv_a_proj_with_mqa.weight", kLatent, kHidden, &l.kv_a);
      vector(a + "kv_a_layernorm.weight", kKvLora, &l.kv_a_norm);
      matrix(a + "linear_gate.weight", kHeads * kHeadV, kHidden, &l.gate);
      matrix(a + "o_proj.weight", kHidden, kHeads * kHeadV, &l.o);
      if (world_ == 2 && (kHeads % 2 == 0)) {
        const std::uint64_t half_cols = (kHeads / 2) * kHeadV;
        const std::uint64_t col0 = static_cast<std::uint64_t>(rank_) * half_cols;
        std::vector<float> slice(kHidden * half_cols);
        for (std::uint64_t r = 0; r < kHidden; ++r) {
          std::memcpy(slice.data() + r * half_cols,
                      host.data() + r * (kHeads * kHeadV) + col0,
                      half_cols * sizeof(float));
        }
        l.o_tp = UploadDfly(slice, kHidden, half_cols, true, "dfly o_tp");
      }
      vector(a + "post_proj_norm.weight", kHidden, &l.post_proj_norm);
      vector(a + "learnable_sink_param", kHeads, &l.sinks);
      vector(p + "post_attention_layernorm.weight", kHidden, &l.ffn_norm);
      if (moe) {
        std::vector<std::uint64_t> dims;
        if (!st.Shape(p + "mlp.gate.weight", &dims) || dims.size() != 2)
          throw std::runtime_error("dfly: moe router shape");
        l.moe = true;
        l.moe_experts = static_cast<std::uint32_t>(dims[0]);
        // The published drafter routes to three experts with the target's
        // sigmoid router and scales the renormalized weights by 3.998.
        l.moe_used = 3;
        l.moe_scale = 3.998F;
        if (!st.Shape(p + "mlp.routed_expert_down_proj.weight", &dims) ||
            dims.size() != 2)
          throw std::runtime_error("dfly: moe latent shape");
        l.moe_latent = static_cast<std::uint32_t>(dims[0]);
        if (!st.Shape(p + "mlp.shared_experts.gate_proj.weight", &dims) ||
            dims.size() != 2)
          throw std::runtime_error("dfly: moe shared shape");
        l.moe_ff = static_cast<std::uint32_t>(dims[0]);
        {
          std::vector<float> router;
          if (!st.Read(p + "mlp.gate.weight", {l.moe_experts, kHidden},
                       &router, &error))
            throw std::runtime_error("dfly: " + error);
          l.moe_router = UploadDfly(router, l.moe_experts, kHidden, false,
                                    "dfly moe router");
        }
        vector(p + "mlp.expert_bias", l.moe_experts, &l.moe_bias);
        matrix(p + "mlp.routed_expert_down_proj.weight", l.moe_latent, kHidden,
               &l.moe_routed_down);
        matrix(p + "mlp.routed_expert_up_proj.weight", kHidden, l.moe_latent,
               &l.moe_routed_up);
        matrix(p + "mlp.shared_experts.gate_proj.weight", l.moe_ff, kHidden,
               &l.moe_shared_gate);
        matrix(p + "mlp.shared_experts.up_proj.weight", l.moe_ff, kHidden,
               &l.moe_shared_up);
        matrix(p + "mlp.shared_experts.down_proj.weight", kHidden, l.moe_ff,
               &l.moe_shared_down);
        vector(p + "mlp.combine_output_norm.weight", kHidden,
               &l.moe_combine_norm);
        l.moe_gate_up =
            UploadDflyExperts(st, p + "mlp.experts.gate_up_proj",
                              l.moe_experts, 2 * l.moe_ff, l.moe_latent,
                              "dfly moe gate_up");
        l.moe_down = UploadDflyExperts(st, p + "mlp.experts.down_proj",
                                       l.moe_experts, l.moe_latent, l.moe_ff,
                                       "dfly moe down");
      } else {
        matrix(p + "mlp.gate_proj.weight", dfly_inter_, kHidden, &l.ffn_gate);
        matrix(p + "mlp.up_proj.weight", dfly_inter_, kHidden, &l.ffn_up);
        matrix(p + "mlp.down_proj.weight", kHidden, dfly_inter_, &l.ffn_down);
        if (world_ == 2 && (dfly_inter_ % 2 == 0) &&
            ((dfly_inter_ / 2) % 256 == 0)) {
          const std::uint64_t half_inter = dfly_inter_ / 2;
          const std::uint64_t col0 =
              static_cast<std::uint64_t>(rank_) * half_inter;
          std::vector<float> slice(kHidden * half_inter);
          for (std::uint64_t r = 0; r < kHidden; ++r) {
            std::memcpy(slice.data() + r * half_inter,
                        host.data() + r * dfly_inter_ + col0,
                        half_inter * sizeof(float));
          }
          l.ffn_down_tp =
              UploadDfly(slice, kHidden, half_inter, true, "dfly ffn_down_tp");
        }
      }
      std::vector<float> kv_b;
      if (!st.Read(a + "kv_b_proj.weight",
                   {kHeads * (kNope + kHeadV), kKvLora}, &kv_b, &error)) {
        throw std::runtime_error("dfly: " + error);
      }
      host.assign(static_cast<std::size_t>(kHeads) * kKvLora * kNope, 0.0F);
      for (std::uint32_t h = 0; h < kHeads; ++h) {
        for (std::uint32_t r = 0; r < kNope; ++r) {
          const float* row =
              kv_b.data() +
              (static_cast<std::size_t>(h) * (kNope + kHeadV) + r) * kKvLora;
          for (std::uint32_t m = 0; m < kKvLora; ++m) {
            host[(static_cast<std::size_t>(h) * kKvLora + m) * kNope + r] =
                row[m];
          }
        }
      }
      l.wk_b = UploadDfly(host, kHeads * kKvLora, kNope, true, "dfly wk_b");
      host.assign(static_cast<std::size_t>(kHeads) * kHeadV * kKvLora, 0.0F);
      for (std::uint32_t h = 0; h < kHeads; ++h) {
        std::memcpy(
            host.data() + static_cast<std::size_t>(h) * kHeadV * kKvLora,
            kv_b.data() +
                (static_cast<std::size_t>(h) * (kNope + kHeadV) + kNope) *
                    kKvLora,
            static_cast<std::size_t>(kHeadV) * kKvLora * sizeof(float));
      }
      l.wv_b = UploadDfly(host, kHeads * kHeadV, kKvLora, true, "dfly wv_b");
    }
    vector(top + "mtp_fusion.enorm.weight", kHidden, &dfly_fuse_enorm_);
    vector(top + "mtp_fusion.hnorm.weight", kHidden, &dfly_fuse_hnorm_);
    matrix(top + "mtp_fusion.eh_proj.weight", kHidden, 2 * kHidden,
           &dfly_fuse_eh_);
    vector(top + "mtp_fusion.gate", kHidden, &dfly_fuse_gate_);
    vector(top + "hidden_correction.hidden_norm.weight", kHidden,
           &dfly_corr_hnorm_);
    vector(top + "hidden_correction.embed_norm.weight", kHidden,
           &dfly_corr_enorm_);
    matrix(top + "hidden_correction.gate_proj.weight", kHidden, 2 * kHidden,
           &dfly_corr_gate_);
    matrix(top + "hidden_correction.up_proj.weight", kHidden, 2 * kHidden,
           &dfly_corr_up_);
    matrix(top + "hidden_correction.down_proj.weight", kHidden, kHidden,
           &dfly_corr_down_);
    dfly_corr_gate_q4k_ =
        MakeQ4KFromQ8Mirror(dfly_corr_gate_, "dfly corr gate q4k");
    dfly_corr_up_q4k_ =
        MakeQ4KFromQ8Mirror(dfly_corr_up_, "dfly corr up q4k");
    dfly_corr_down_q4k_ =
        MakeQ4KFromQ8Mirror(dfly_corr_down_, "dfly corr down q4k");
    if (st.Has(top + "hidden_correction.attention.q_in.weight")) {
      dfly_corr_attn_ = true;
      matrix(top + "hidden_correction.attention.q_in.weight", kQLora,
             2 * kHidden, &dfly_corr_q_in_);
      vector(top + "hidden_correction.attention.q_a_layernorm.weight", kQLora,
             &dfly_corr_q_norm_);
      matrix(top + "hidden_correction.attention.q_b_proj.weight",
             kHeads * kHeadK, kQLora, &dfly_corr_q_b_);
      matrix(top + "hidden_correction.attention.kv_in.weight", kLatent,
             2 * kHidden, &dfly_corr_kv_in_);
      vector(top + "hidden_correction.attention.kv_a_layernorm.weight", kKvLora,
             &dfly_corr_kv_norm_);
      matrix(top + "hidden_correction.attention.kv_b_proj.weight",
             kHeads * (kNope + kHeadV), kKvLora, &dfly_corr_kv_b_);
      matrix(top + "hidden_correction.attention.o_proj.weight", kHidden,
             kHeads * kHeadV, &dfly_corr_o_);
      {
        std::vector<float> kv_b;
        if (!st.Read(top + "hidden_correction.attention.kv_b_proj.weight",
                     {kHeads * (kNope + kHeadV), kKvLora}, &kv_b, &error))
          throw std::runtime_error("dfly: " + error);
        std::vector<float> wk(static_cast<std::size_t>(kHeads) * kKvLora * kNope);
        for (std::uint32_t h = 0; h < kHeads; ++h)
          for (std::uint32_t r = 0; r < kNope; ++r) {
            const float* row =
                kv_b.data() +
                (static_cast<std::size_t>(h) * (kNope + kHeadV) + r) * kKvLora;
            for (std::uint32_t m = 0; m < kKvLora; ++m)
              wk[(static_cast<std::size_t>(h) * kKvLora + m) * kNope + r] =
                  row[m];
          }
        dfly_corr_wk_b_ = UploadDfly(wk, kHeads * kKvLora, kNope, true,
                                     "dfly corr wk_b");
        std::vector<float> wv(static_cast<std::size_t>(kHeads) * kHeadV * kKvLora);
        for (std::uint32_t h = 0; h < kHeads; ++h)
          std::memcpy(
              wv.data() + static_cast<std::size_t>(h) * kHeadV * kKvLora,
              kv_b.data() +
                  (static_cast<std::size_t>(h) * (kNope + kHeadV) + kNope) *
                      kKvLora,
              static_cast<std::size_t>(kHeadV) * kKvLora * sizeof(float));
        dfly_corr_wv_b_ = UploadDfly(wv, kHeads * kHeadV, kKvLora, true,
                                     "dfly corr wv_b");
      }
      {
        // F32 on the host side: the gate is read back per slot.
        std::vector<float> table;
        if (!st.Read(top + "hidden_correction.attention.block_gate.weight",
                     {kHeads, 2 * kHidden}, &table, &error))
          throw std::runtime_error("dfly: " + error);
        dfly_corr_block_gate_ = UploadDfly(table, kHeads, 2 * kHidden, false,
                                           "dfly corr block gate");
      }
      {  // F32 tables: 32 heads x 16 slots, plus the per-head sink.
        std::vector<float> table;
        if (!st.Read(top + "hidden_correction.attention.block_gate_bias",
                     {kHeads, 16}, &table, &error))
          throw std::runtime_error("dfly: " + error);
        dfly_corr_block_gate_bias_ =
            UploadDfly(table, kHeads * 16, 1, false, "dfly corr block gate bias");
        if (!st.Read(top + "hidden_correction.attention.block_rel_bias",
                     {kHeads, 16}, &table, &error))
          throw std::runtime_error("dfly: " + error);
        dfly_corr_block_rel_bias_ =
            UploadDfly(table, kHeads * 16, 1, false, "dfly corr block rel bias");
        if (!st.Read(top + "hidden_correction.attention.block_sink", {kHeads},
                     &table, &error))
          throw std::runtime_error("dfly: " + error);
        dfly_corr_block_sink_ =
            UploadDfly(table, kHeads, 1, false, "dfly corr block sink");
      }
    }
    vector(top + "final_norm.weight", kHidden, &dfly_final_norm_);
    // The confidence head is what the early-stop gate reads. A drafter
    // without one (the published DFly2-B6) drafts its whole block; the gate is
    // skipped rather than silencing every draft.
    dfly_conf_enabled_ = false;
    if (st.Has(top + "confidence_head.proj.weight")) {
      if (!st.Read(top + "confidence_head.proj.weight", {1, kHidden}, &host,
                   &error)) {
        throw std::runtime_error("dfly: " + error);
      }
      dfly_conf_w_ =
          UploadDfly(host, 1, kHidden, false, "dfly confidence weight");
      if (!st.Read(top + "confidence_head.proj.bias", {1}, &host, &error)) {
        throw std::runtime_error("dfly: " + error);
      }
      dfly_conf_b_ = host[0];
      dfly_conf_enabled_ = true;
    }
    dfly_x_ = NewDevice<float>(kDflyBatchRows * kHidden);
    dfly_xn_ = NewDevice<float>(kDflyBatchRows * kHidden);
    dfly_y_ = NewDevice<float>(kDflyBatchRows * kHidden);
    dfly_qr_ = NewDevice<float>(kDflyBatchRows * kQLora);
    dfly_q_ = NewDevice<float>(kDflyBatchRows * kHeads * kHeadK);
    dfly_q_nope_ = NewDevice<float>(kDflyBatchRows * kHeads * kNope);
    dfly_q_pe_ = NewDevice<float>(kDflyBatchRows * kHeads * kRope);
    dfly_kva_ = NewDevice<float>(kDflyBatchRows * kLatent);
    dfly_qfull_ = NewDevice<float>(kDflyBatchRows * kHeads * kLatent);
    dfly_att_ = NewDevice<float>(kDflyBatchRows * kHeads * kKvLora);
    dfly_attv_ = NewDevice<float>(kDflyBatchRows * kHeads * kHeadV);
    dfly_gate_ = NewDevice<float>(kDflyBatchRows * kHeads * kHeadV);
    dfly_ffa_ = NewDevice<float>(kDflyBatchRows * dfly_inter_);
    dfly_ffb_ = NewDevice<float>(kDflyBatchRows * dfly_inter_);
    dfly_ffc_ = NewDevice<float>(kDflyBatchRows * dfly_inter_);
    dfly_hs_ = NewDevice<float>(kHidden);
    dfly_hk_ = NewDevice<float>(kHidden);
    dfly_cat_ = NewDevice<float>(2 * kHidden);
    dfly_f_ = NewDevice<float>(kHidden);
    dfly_conf_ = NewDevice<float>(1);
    dfly_logits_ = NewDevice<float>(config_.vocab_size);
    dfly_argmax_ = NewDevice<std::int32_t>(1);
    dfly_tokens_ = NewDevice<std::int32_t>(kDflyBatchRows);
    dfly_slot_out_ = NewDevice<float>(2 * kDflyBlockMax);
    dfly_f_batch_ = NewDevice<float>(kDflyMaxSessions * kHidden);
    dfly_hs_batch_ = NewDevice<float>(kDflyMaxSessions * kHidden);
    dfly_prev_embed_ = NewDevice<float>(kDflyMaxSessions * kHidden);
    dfly_cat_batch_ = NewDevice<float>(kDflyMaxSessions * 2 * kHidden);
    dfly_hk_batch_ = NewDevice<float>(kDflyMaxSessions * kHidden);
    dfly_conf_batch_ = NewDevice<float>(std::max<std::size_t>(kDflyMaxSessions, 8));
    dfly_logits_batch_ =
        NewDevice<float>(static_cast<std::size_t>(kDflyMaxSessions) *
                         config_.vocab_size);
    dfly_argmax_batch_ =
        NewDevice<std::int32_t>(kDflyMaxSessions);
    dfly_prev_tokens_ =
        NewDevice<std::int32_t>(kDflyMaxSessions);
    dfly_q_abs_f16_ = NewDevice<__half>(kDflyBatchRows * kHeads * kLatent);
    dfly_block_kv_f16_ = NewDevice<__half>(kDflyBatchRows * kLatent);
    dfly_rope_pos_ = NewDevice<std::uint32_t>(kDflyBatchRows);
    dfly_keys_ = NewDevice<__half>((kDflyMaxKeys + kDflyBlockMax) * kLatent);
    dfly_cells_ = NewDevice<std::int32_t>(
        kDflyBlockMax * (kDflyMaxKeys + kDflyBlockMax));
    dfly_scores_ = NewDevice<float>(
        static_cast<std::size_t>(kDflyBlockMax) * kHeads *
        (kDflyMaxKeys + kDflyBlockMax));
    if (moe) {
      const auto& d0 = dfly_layers_.front();
      const std::size_t rows = kDflyBatchRows;
      dfly_moe_logits_ = NewDevice<float>(rows * d0.moe_experts);
      dfly_moe_routed_ = NewDevice<float>(rows * d0.moe_latent);
      dfly_moe_gate_ = NewDevice<float>(rows * d0.moe_used * d0.moe_ff);
      dfly_moe_up_ = NewDevice<float>(rows * d0.moe_used * d0.moe_ff);
      dfly_moe_mid_ = NewDevice<float>(rows * d0.moe_used * d0.moe_ff);
      dfly_moe_down_ = NewDevice<float>(rows * d0.moe_used * d0.moe_latent);
      dfly_moe_wts_ = NewDevice<float>(rows * d0.moe_used);
      dfly_moe_sum_ = NewDevice<float>(rows * d0.moe_latent);
      dfly_moe_routed_up_ = NewDevice<float>(rows * kHidden);
      dfly_moe_shared_gate_ = NewDevice<float>(rows * d0.moe_ff);
      dfly_moe_shared_up_ = NewDevice<float>(rows * d0.moe_ff);
      dfly_moe_shared_mid_ = NewDevice<float>(rows * d0.moe_ff);
      dfly_moe_shared_out_ = NewDevice<float>(rows * kHidden);
      dfly_moe_gather_ = NewDevice<float>(rows * 3 * 2048);
      dfly_moe_gate2_ = NewDevice<float>(rows * 3 * 2048);
      dfly_moe_up2_ = NewDevice<float>(rows * 3 * 2048);
      dfly_moe_src_ = NewDevice<std::uint32_t>(rows * 3);
      dfly_moe_expert_ = NewDevice<std::int32_t>(rows * 3);
      dfly_corr_in_ = NewDevice<float>(
          static_cast<std::size_t>(kDflyMaxSessions) * kDflyBlockMax * 2 *
          kHidden);
      dfly_corr_blk_ = NewDevice<float>(kDflyBlockMax * kLatent);
      dfly_corr_block_out_ = NewDevice<float>(32 * 512);
      dfly_corr_keys_batch_ = NewDevice<float>(
          static_cast<std::size_t>(kDflyMaxSessions) * kDflyBlockMax *
          kLatent);
      dfly_corr_block_in_batch_ = NewDevice<float>(
          static_cast<std::size_t>(kDflyMaxSessions) * kDflyBlockMax * 2 *
          kHidden);
    }
    // Numerical self-test for the MoE draft layer: a fixed input row through
    // DflyMoeRows, dumped for comparison against the reference implementation.
    if (moe && std::filesystem::exists("/tmp/hy4-dfly-moe-selftest")) {
      std::vector<float> in(kHidden), out(kHidden);
      std::uint32_t seed = 12345;
      for (auto& v : in) {
        seed = seed * 1664525u + 1013904223u;
        v = static_cast<float>(static_cast<std::int32_t>(seed)) / 2147483648.0F;
      }
      DflyMoeRows(dfly_layers_.front(), in.data(), out.data(), 1);
      if (std::FILE* f = std::fopen("/tmp/hy4-moe-selftest.bin", "wb")) {
        std::fwrite(in.data(), sizeof(float), in.size(), f);
        std::fwrite(out.data(), sizeof(float), out.size(), f);
        std::fclose(f);
      }
      std::fprintf(stderr, "[dfly] moe selftest in=%.4f out=%.4f\n", in[0],
                   out[0]);
    }
    dfly_loaded_ = true;
    std::fprintf(stderr, "[dfly] loaded DFly2 drafter: %s (%u layers, block %u%s)\n",
                 path.c_str(), DflyLayerCount(), dfly_block_,
                 moe ? ", moe" : "");
  }

  DeviceTensor UploadExpertRows(const hy4::TensorRef& t,
                                std::uint32_t ff_begin,
                                std::uint32_t ff_count, const char* label) {
    const std::size_t src_row = t.RowBytes();
    const std::size_t per_expert = src_row * ff_count;
    const std::size_t bytes = per_expert * t.experts;
    auto b = std::make_unique<GpuBuffer>(bytes);
    const auto* src = static_cast<const std::uint8_t*>(t.data);
    const std::size_t src_expert = src_row * t.rows;
    const bool step22_fast_load = Step22FastLoadEnabled();
    if (fast_upload_ != nullptr) {
      auto* dst_dev = static_cast<std::uint8_t*>(b->ptr);
      int pread_fd = -1;
      std::uint64_t pread_base = 0;
      const bool pread_ok = fast_upload_->ResolveFileSpan(
          src, t.SizeBytes(), &pread_fd, &pread_base);
      if (t.experts == 1u) {
        UploadMapped(src + ff_begin * src_row, dst_dev, bytes, label);
      } else if (per_expert > FastUploadPool::kChunk) {
        for (std::uint64_t e = 0; e < t.experts; ++e) {
          UploadMapped(src + e * src_expert + ff_begin * src_row,
                       dst_dev + e * per_expert, per_expert, label);
        }
      } else {
        const std::uint64_t per_chunk =
            std::max<std::uint64_t>(1u, FastUploadPool::kChunk / per_expert);
        for (std::uint64_t e0 = 0; e0 < t.experts; e0 += per_chunk) {
          const std::uint64_t e1 = std::min<std::uint64_t>(t.experts, e0 + per_chunk);
          if (!pread_ok && e1 < t.experts) {
            const std::uint64_t e2 =
                std::min<std::uint64_t>(t.experts, e1 + per_chunk);
            if (step22_fast_load) {
              // Touch only this rank's own row window of each expert: the
              // legacy span also faults in the peer rank's half.
              for (std::uint64_t e = e1; e < e2; ++e) {
                FastUploadPool::AdviseInterior(
                    src + e * src_expert + ff_begin * src_row, per_expert,
                    MADV_WILLNEED);
              }
            } else {
              FastUploadPool::AdviseInterior(src + e1 * src_expert,
                                             (e2 - e1) * src_expert,
                                             MADV_WILLNEED);
            }
          }
          std::uint8_t* dst = fast_upload_->AcquireSlot(label);
          fast_upload_->ParallelFor(
              e1 - e0, [&](std::uint64_t i0, std::uint64_t i1) {
                for (std::uint64_t i = i0; i < i1; ++i) {
                  const std::uint64_t e = e0 + i;
                  const std::uint64_t src_off =
                      e * src_expert + ff_begin * src_row;
                  if (pread_ok &&
                      FastUploadPool::PreadExact(pread_fd, dst + i * per_expert,
                                                 per_expert,
                                                 pread_base + src_off)) {
                    continue;
                  }
                  std::memcpy(dst + i * per_expert, src + src_off, per_expert);
                }
              });
          fast_upload_->SubmitSlot(dst_dev + e0 * per_expert,
                                   (e1 - e0) * per_expert, label);
        }
      }
      if (t.SizeBytes() >= (std::size_t{16} << 20)) {
        fast_upload_->EvictPageCache(t.data, t.SizeBytes());
      }
    } else {
      std::vector<std::uint8_t> staging(bytes);
      auto* dst = staging.data();
      for (std::uint64_t e = 0; e < t.experts; ++e) {
        std::memcpy(dst + e * per_expert,
                    src + e * src_expert + ff_begin * src_row, per_expert);
      }
      Check(hipMemcpy(b->ptr, staging.data(), bytes, hipMemcpyHostToDevice),
            label);
    }
    weight_bytes_ += bytes;
    DeviceTensor d;
    d.data = b->ptr;
    d.type = t.type;
    d.cols = static_cast<std::uint32_t>(t.cols);
    d.rows = ff_count;
    d.experts = static_cast<std::uint32_t>(t.experts);
    buffers_.push_back(std::move(b));
    return d;
  }

  DeviceTensor UploadExpertCols(const hy4::TensorRef& t,
                                std::uint32_t ff_begin,
                                std::uint32_t ff_count, const char* label) {
    const std::size_t src_row = t.RowBytes();
    const std::size_t local_row = RowBytes(t.type, ff_count);
    const std::uint32_t block = BlockSize(t.type);
    if (ff_begin % block != 0) {
      throw std::runtime_error("expert column split is not block aligned");
    }
    const std::size_t byte_begin =
        static_cast<std::size_t>(ff_begin / block) * BlockBytes(t.type);
    const std::size_t bytes = local_row * t.rows * t.experts;
    auto b = std::make_unique<GpuBuffer>(bytes);
    const auto* src = static_cast<const std::uint8_t*>(t.data);
    if (fast_upload_ != nullptr) {
      auto* dst_dev = static_cast<std::uint8_t*>(b->ptr);
      int pread_fd = -1;
      std::uint64_t pread_base = 0;
      const bool pread_ok = fast_upload_->ResolveFileSpan(
          src, t.SizeBytes(), &pread_fd, &pread_base);
      const std::uint64_t total_rows =
          static_cast<std::uint64_t>(t.experts) * t.rows;
      if (local_row > FastUploadPool::kChunk) {
        for (std::uint64_t g = 0; g < total_rows; ++g) {
          UploadMapped(src + g * src_row + byte_begin, dst_dev + g * local_row,
                       local_row, label);
        }
      } else {
        const std::uint64_t rows_per_chunk =
            std::max<std::uint64_t>(1u, FastUploadPool::kChunk / local_row);
        for (std::uint64_t g0 = 0; g0 < total_rows; g0 += rows_per_chunk) {
          const std::uint64_t g1 =
              std::min<std::uint64_t>(total_rows, g0 + rows_per_chunk);
          if (!pread_ok && g1 < total_rows) {
            const std::uint64_t g2 =
                std::min<std::uint64_t>(total_rows, g1 + rows_per_chunk);
            FastUploadPool::AdviseInterior(src + g1 * src_row,
                                           (g2 - g1) * src_row, MADV_WILLNEED);
          }
          std::uint8_t* dst = fast_upload_->AcquireSlot(label);
          fast_upload_->ParallelForIndexed(
              g1 - g0, [&](std::size_t tid, std::uint64_t r0,
                           std::uint64_t r1) {
                if (!pread_ok) {
                  for (std::uint64_t r = r0; r < r1; ++r) {
                    const std::uint64_t g = g0 + r;
                    std::memcpy(dst + r * local_row,
                                src + g * src_row + byte_begin, local_row);
                  }
                  return;
                }
                // One pread per ~2 MiB batch of source rows: a per-row pread
                // (local_row is ~420 B for ffn_down_exps) would be pure
                // per-call overhead across 786k rows.
                constexpr std::size_t kIoBytes = std::size_t{2} << 20;
                const std::uint64_t rows_per_io =
                    std::max<std::uint64_t>(1u, kIoBytes / src_row);
                const std::uint64_t buf_rows =
                    std::min<std::uint64_t>(rows_per_io, r1 - r0);
                // Step 24 Track C: this thread's own reusable staging buffer.
                // One allocation per participant instead of one ~2 MiB
                // vector per 32 MiB chunk (~7,200 mmap/munmap pairs and
                // ~3.6M minor faults per LoadWeights()).
                std::vector<std::uint8_t>& buf =
                    fast_upload_->worker_scratch[tid];
                const std::size_t need =
                    static_cast<std::size_t>(buf_rows) * src_row;
                if (buf.size() < need) buf.resize(need);
                for (std::uint64_t rb = r0; rb < r1; rb += rows_per_io) {
                  const std::uint64_t cnt =
                      std::min<std::uint64_t>(rows_per_io, r1 - rb);
                  const std::uint64_t g = g0 + rb;
                  if (FastUploadPool::PreadExact(
                          pread_fd, buf.data(),
                          static_cast<std::size_t>(cnt) * src_row,
                          pread_base + g * src_row)) {
                    for (std::uint64_t k = 0; k < cnt; ++k) {
                      std::memcpy(dst + (rb + k) * local_row,
                                  buf.data() + k * src_row + byte_begin,
                                  local_row);
                    }
                  } else {
                    for (std::uint64_t k = 0; k < cnt; ++k) {
                      std::memcpy(dst + (rb + k) * local_row,
                                  src + (g + k) * src_row + byte_begin,
                                  local_row);
                    }
                  }
                }
              });
          fast_upload_->SubmitSlot(dst_dev + g0 * local_row,
                                   (g1 - g0) * local_row, label);
        }
      }
      if (t.SizeBytes() >= (std::size_t{16} << 20)) {
        fast_upload_->EvictPageCache(t.data, t.SizeBytes());
      }
    } else {
      std::vector<std::uint8_t> staging(bytes);
      auto* dst = staging.data();
      const std::size_t src_expert = src_row * t.rows;
      for (std::uint64_t e = 0; e < t.experts; ++e) {
        const std::uint8_t* expert = src + e * src_expert;
        for (std::uint64_t r = 0; r < t.rows; ++r) {
          std::memcpy(dst + (e * t.rows + r) * local_row,
                      expert + r * src_row + byte_begin, local_row);
        }
      }
      Check(hipMemcpy(b->ptr, staging.data(), bytes, hipMemcpyHostToDevice),
            label);
    }
    weight_bytes_ += bytes;
    DeviceTensor d;
    d.data = b->ptr;
    d.type = t.type;
    d.cols = ff_count;
    d.rows = static_cast<std::uint32_t>(t.rows);
    d.experts = static_cast<std::uint32_t>(t.experts);
    buffers_.push_back(std::move(b));
    return d;
  }

  void LoadWeights() {
    const auto load_t0 = std::chrono::steady_clock::now();
    const bool use_fast_load = Step21FastLoadEnabled();
    const bool step22_fast_load = Step22FastLoadEnabled();
    if (use_fast_load) {
      auto pool = std::make_unique<FastUploadPool>();
      const bool pread = Step23PreadEnabled();
      if (pool->Init(pread)) {
        if (pread && reader_ != nullptr) {
          pool->SetRegions(reader_->GetMappedRegions());
        }
        fast_upload_ = std::move(pool);
      }
    }
    struct FastUploadCleanup {
      std::unique_ptr<FastUploadPool>* pool;
      ~FastUploadCleanup() {
        if (*pool) {
          (*pool)->Destroy();
          pool->reset();
        }
      }
    } fast_cleanup{&fast_upload_};
    std::fprintf(stderr, "[hy4] uploading weights (fast_load=%d, workers=%zu)\n",
                 fast_upload_ != nullptr ? 1 : 0,
                 fast_upload_ != nullptr ? fast_upload_->workers.size() : 0u);
    if (fast_upload_ != nullptr) {
      std::fprintf(stderr, "[hy4] step23 pread=%d regions=%zu\n",
                   fast_upload_->use_pread ? 1 : 0,
                   fast_upload_->regions_.size());
      std::fprintf(stderr, "[hy4] step24 scratch=%zu\n",
                   fast_upload_->worker_scratch.size());
    }
    token_embd_ = UploadFull(weights_->token_embd, "token_embd");
    output_ = UploadFull(weights_->output, "output");
    output_norm_ = UploadFull(weights_->output_norm, "output_norm");
    output_hc_fn_ = UploadFull(weights_->output_hc_fn, "output_hc_fn");
    output_hc_base_ = UploadFull(weights_->output_hc_base, "output_hc_base");
    output_hc_scale_ = UploadFull(weights_->output_hc_scale, "output_hc_scale");
    output_hc_scale_value_ =
        static_cast<const float*>(weights_->output_hc_scale.data)[0];
    std::fprintf(stderr,
                 "[hy4] hc_head out_fn=%s scale=%.6f\n",
                 std::string(gufo::core::ToString(output_hc_fn_.type)).c_str(),
                 output_hc_scale_value_);
    // Upload the MTP (nextn) block too: it is the draft head for speculative
    // decoding and is never part of the trunk loop.
    // Off by default until the MTP draft/verify loop lands; the block costs
    // ~2 GiB of device memory per rank.
    const bool has_draft =
        config_.nextn_layers > 0 && std::getenv("HY4_MTP") != nullptr;
    const char* dfly_env = std::getenv("HY4_DFLY_MODEL");
    const bool has_dfly_env = dfly_env != nullptr && dfly_env[0] != '\0' &&
                              std::getenv("HY4_NO_DFLY") == nullptr;
    const bool upload_mtp =
        has_draft &&
        (!has_dfly_env || std::getenv("HY4_KEEP_MTP_WEIGHTS") != nullptr);
    const char* draft_q8_env = std::getenv("HY4_DRAFT_Q8");
    const bool draft_q8 =
        (draft_q8_env != nullptr && draft_q8_env[0] != '0') ||
        Hy4FileExists("/tmp/hy4-draft-q8");
    std::vector<std::uint32_t> upload_idx;
    for (std::uint32_t il = 0; il < run_layers_; ++il) upload_idx.push_back(il);
    if (upload_mtp) upload_idx.push_back(config_.num_layers);
    layers_.resize(upload_mtp ? config_.num_layers + 1 : run_layers_);
    for (std::uint32_t u = 0; u < upload_idx.size(); ++u) {
      const std::uint32_t il = upload_idx[u];
      const hy4::LayerWeights& w = weights_->layers[il];
      DeviceLayer& d = layers_[il];
      d.is_swa = w.is_swa;
      d.dense_ffn = w.dense_ffn;
      d.owns_indexer = w.owns_indexer;
      d.heads = w.num_heads;
      d.engram_index = w.engram_index;
      d.attn_norm = UploadFull(w.attn_norm, "attn_norm");
      d.attn_sinks = UploadFull(w.attn_sinks, "attn_sinks");
      const bool local_attn =
          tp_attn_ && il < config_.num_layers && world_ == 2;
      const std::uint32_t head_begin =
          local_attn ? (w.num_heads / world_) * rank_ : 0;
      const std::uint32_t head_count =
          local_attn ? w.num_heads / world_ : w.num_heads;
      if (local_attn && (w.num_heads % world_ != 0 || head_count == 0)) {
        throw std::runtime_error("attention heads do not split across TP ranks");
      }
      d.heads = head_count;
      if (fast_upload_ != nullptr && !fast_upload_->HasPreadRegions() &&
          !w.dense_ffn && !w.ffn_gate_exps.empty()) {
        if (step22_fast_load && w.ffn_gate_exps.experts > 1u) {
          // Every rank maps the same shard file: advise exactly its own
          // expert rows so the first decode does not fault in the peer's.
          const std::size_t gate_row =
              RowBytes(w.ffn_gate_exps.type, w.ffn_gate_exps.cols);
          const std::uint64_t gate_src_expert = gate_row * w.ffn_gate_exps.rows;
          const std::uint64_t gate_per_expert =
              gate_row * plan_.experts.ff_count;
          const std::uint64_t gate_e_end = std::min<std::uint64_t>(
              w.ffn_gate_exps.experts,
              std::max<std::uint64_t>(
                  1u, FastUploadPool::kChunk /
                          std::max<std::size_t>(1u, gate_per_expert)));
          const auto* gate_src =
              static_cast<const std::uint8_t*>(w.ffn_gate_exps.data);
          for (std::uint64_t e = 0; e < gate_e_end; ++e) {
            FastUploadPool::AdviseInterior(
                gate_src + e * gate_src_expert +
                    plan_.experts.ff_begin * gate_row,
                gate_per_expert, MADV_WILLNEED);
          }
        } else {
          FastUploadPool::AdviseInterior(
              w.ffn_gate_exps.data,
              std::min<std::size_t>(w.ffn_gate_exps.SizeBytes(),
                                    FastUploadPool::kChunk),
              MADV_WILLNEED);
        }
      }
      d.wq_a = UploadFull(w.wq_a, "wq_a");
      d.q_a_norm = UploadFull(w.q_a_norm, "q_a_norm");
      d.wq_b = local_attn
                   ? UploadExpertRows(w.wq_b, head_begin * config_.key_length_mla,
                                      head_count * config_.key_length_mla,
                                      "wq_b")
                   : UploadFull(w.wq_b, "wq_b");
      d.wkv_a_mqa = UploadFull(w.wkv_a_mqa, "wkv_a_mqa");
      d.kv_a_norm = UploadFull(w.kv_a_norm, "kv_a_norm");
      d.wk_b = UploadFull(w.wk_b, "wk_b");
      d.wv_b = UploadFull(w.wv_b, "wv_b");
      d.wo = local_attn
                 ? UploadExpertCols(w.wo,
                                    head_begin * config_.value_length_mla,
                                    head_count * config_.value_length_mla,
                                    "wo")
                 : UploadFull(w.wo, "wo");
      d.attn_gate =
          local_attn
              ? UploadExpertRows(w.attn_gate,
                                 head_begin * config_.value_length_mla,
                                 head_count * config_.value_length_mla,
                                 "attn_gate")
              : UploadFull(w.attn_gate, "attn_gate");
      d.attn_sinks = UploadFull(w.attn_sinks, "attn_sinks");
      if (local_attn) {
        const std::size_t wk_head =
            RowBytes(w.wk_b.type, config_.NopeDim()) * config_.kv_lora_rank;
        const std::size_t wv_head =
            RowBytes(w.wv_b.type, config_.kv_lora_rank) *
            config_.value_length_mla;
        d.wk_b.data =
            static_cast<char*>(d.wk_b.data) + head_begin * wk_head;
        d.wv_b.data =
            static_cast<char*>(d.wv_b.data) + head_begin * wv_head;
        d.attn_sinks.data =
            static_cast<float*>(d.attn_sinks.data) + head_begin;
        d.attn_sinks.rows = head_count;
      }
      d.attn_post_norm = UploadFull(w.attn_post_norm, "attn_post_norm");
      if (w.owns_indexer) {
        d.indexer_attn_k = UploadFull(w.indexer_attn_k, "indexer_attn_k");
        d.indexer_k_norm = UploadFull(w.indexer_k_norm, "indexer_k_norm");
        d.indexer_kpool_value =
            UploadFull(w.indexer_kpool_value, "indexer_kpool_value");
        d.indexer_kpool_gate =
            UploadFull(w.indexer_kpool_gate, "indexer_kpool_gate");
        d.indexer_kpool_ape =
            UploadFull(w.indexer_kpool_ape, "indexer_kpool_ape");
        d.indexer_kpool_norm =
            UploadFull(w.indexer_kpool_norm, "indexer_kpool_norm");
        d.indexer_attn_q_b =
            UploadFull(w.indexer_attn_q_b, "indexer_attn_q_b");
        d.indexer_proj = UploadFull(w.indexer_proj, "indexer_proj");
      }
      d.ffn_norm = UploadFull(w.ffn_norm, "ffn_norm");
      d.ffn_post_norm = UploadFull(w.ffn_post_norm, "ffn_post_norm");
      if (w.dense_ffn) {
        d.dense_gate = UploadFull(w.ffn_gate, "ffn_gate");
        d.dense_up = UploadFull(w.ffn_up, "ffn_up");
        d.dense_down = UploadFull(w.ffn_down, "ffn_down");
      } else {
        d.router = UploadFull(w.router, "router");
        // Keep the exact F32/BF16-valued router for wide prompt passes. The
        // Q8 mirror remains the decode/small-batch copy: its smaller reads
        // matter there, while a prompt pass benefits from the exact tiled
        // FP32 GEMM.
        d.router_f32 = d.router;
        d.router = MakeQ8Mirror(d.router, "router q8");
        d.router_bias = UploadFull(w.router_bias, "router_bias");
        d.routed_down = UploadFull(w.routed_down, "routed_down");
        d.routed_up = UploadFull(w.routed_up, "routed_up");
        d.gate_exps = UploadExpertRows(
            w.ffn_gate_exps, plan_.experts.ff_begin, plan_.experts.ff_count,
            "ffn_gate_exps");
        d.up_exps = UploadExpertRows(w.ffn_up_exps, plan_.experts.ff_begin,
                                     plan_.experts.ff_count, "ffn_up_exps");
        d.down_exps = UploadExpertCols(w.ffn_down_exps,
                                       plan_.experts.ff_begin,
                                       plan_.experts.ff_count, "ffn_down_exps");
        d.gate_shexp = UploadFull(w.ffn_gate_shexp, "ffn_gate_shexp");
        d.up_shexp = UploadFull(w.ffn_up_shexp, "ffn_up_shexp");
        d.down_shexp = UploadFull(w.ffn_down_shexp, "ffn_down_shexp");
      }
      if (w.engram_index >= 0) {
        d.engram_kv = UploadFull(w.engram_kv, "engram_kv");
        d.engram_kv_b = UploadFull(w.engram_kv_b, "engram_kv_b");
        d.engram_gate = UploadFull(w.engram_gate, "engram_gate");
        d.engram_lookup_norm =
            UploadFull(w.engram_lookup_norm, "engram_lookup_norm");
        d.engram_pre_gamma = UploadFull(w.engram_pre_gamma, "engram_pre_gamma");
        d.engram_hc_scale = UploadFull(w.engram_hc_scale, "engram_hc_scale");
      }
      if (w.is_draft) {
        std::fprintf(stderr,
                     "[hy4] draft layer: heads=%u is_swa=%d engram=%d sinks=%zu "
                     "nope=%u rot=%u kvw=%u\n",
                     w.num_heads, static_cast<int>(w.is_swa), w.engram_index,
                     static_cast<std::size_t>(w.attn_sinks.rows) *
                         w.attn_sinks.cols,
                     config_.NopeDim(), config_.rotary_dim,
                     config_.kv_row_width);
        std::fprintf(stderr,
                     "[hy4] draft layer types: wq_a=%s wq_b=%s wkv=%s wo=%s "
                     "gate_exps=%s up_exps=%s down_exps=%s shexp=%s eh=%s\n",
                     std::string(gufo::core::ToString(w.wq_a.type)).c_str(),
                     std::string(gufo::core::ToString(w.wq_b.type)).c_str(),
                     std::string(gufo::core::ToString(w.wkv_a_mqa.type)).c_str(),
                     std::string(gufo::core::ToString(w.wo.type)).c_str(),
                     std::string(gufo::core::ToString(w.ffn_gate_exps.type)).c_str(),
                     std::string(gufo::core::ToString(w.ffn_up_exps.type)).c_str(),
                     std::string(gufo::core::ToString(w.ffn_down_exps.type)).c_str(),
                     std::string(gufo::core::ToString(w.ffn_gate_shexp.type)).c_str(),
                     std::string(gufo::core::ToString(w.nextn_eh_proj.type)).c_str());
        d.nextn_eh_proj = UploadFull(w.nextn_eh_proj, "nextn_eh_proj");
        d.nextn_enorm = UploadFull(w.nextn_enorm, "nextn_enorm");
        d.nextn_hnorm = UploadFull(w.nextn_hnorm, "nextn_hnorm");
        d.nextn_shared_head_norm =
            UploadFull(w.nextn_shared_head_norm, "nextn_shared_head_norm");
        // The draft block is run densely: at the contexts the draft is useful
        // for (<= indexer_top_k keys) the indexer selects every pool anyway.
        d.owns_indexer = false;
        // Draft weights are BF16 in the checkpoint.  The draft only proposes
        // tokens (the target verifies them), so quantize it to Q8_0: the
        // decode GEMV/MoE kernels then run the same fast paths as the trunk.
        if (draft_q8) MirrorDraftLayerToQ8(d);
      }
      d.hc_attn_fn = UploadFull(w.hc_attn_fn, "hc_attn_fn");
      d.hc_attn_base = UploadFull(w.hc_attn_base, "hc_attn_base");
      d.hc_attn_scale = UploadFull(w.hc_attn_scale, "hc_attn_scale");
      d.hc_ffn_fn = UploadFull(w.hc_ffn_fn, "hc_ffn_fn");
      d.hc_ffn_base = UploadFull(w.hc_ffn_base, "hc_ffn_base");
      d.hc_ffn_scale = UploadFull(w.hc_ffn_scale, "hc_ffn_scale");
      if (((u + 1) % 8) == 0 || u + 1 == upload_idx.size()) {
        std::fprintf(stderr, "[hy4] loaded layer %u/%u\n", u + 1,
                     upload_idx.size());
      }
    }
    if (fast_upload_ != nullptr) {
      fast_upload_->Sync("weight upload drain");
      fast_upload_.reset();
    }
    upload_staging_.clear();
    upload_staging_.shrink_to_fit();
    const double upload_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      load_t0)
            .count();
    std::fprintf(stderr,
                 "[hy4] weights uploaded in %.2f s (%.2f GiB, %.0f MiB/s)\n",
                 upload_s,
                 static_cast<double>(weight_bytes_) / (1024.0 * 1024.0 * 1024.0),
                 upload_s > 0.0
                     ? static_cast<double>(weight_bytes_) /
                           (1024.0 * 1024.0 * upload_s)
                     : 0.0);
    // The weights are on the device; let the host copy go. The page cache
    // holding the model is memory the session pages cannot get, and those
    // pages need free, contiguous 2 MiB: made beside a full page cache,
    // each one costs a reclaim and a compaction, and a compaction next to
    // running work evicts the GPU queues. A rank then trails the other
    // for as long as its page pool keeps making pages, half a second each:
    // tens of minutes after its load.
    //
    // Letting the mapping's pages go is safe because the upload copies
    // through host memory (UploadMapped): the GPU never touched them, so
    // the driver's shared virtual memory has nothing to fault back in.
    // Only a device copy straight from the mapping registers the pages
    // that way, and letting go of those made the driver read the whole
    // model back (100-400 MB/s for tens of minutes). Whatever reads the
    // mapping later, the tokenizer's header, faults its pages in again.
    // Only the tensor data: the tokenizer, made after this, reads the header
    // and metadata ahead of it, and whatever reads the mapping later faults
    // its pages in again.
    const auto regions = reader_->GetMappedRegions();
    for (std::size_t s = 0; s < regions.size(); ++s) {
      const auto& region = regions[s];
      const std::uint64_t start =
          s < weights_->data_start.size() ? weights_->data_start[s] : 0;
      if (region.data != nullptr && region.size > start) {
        constexpr std::uint64_t kHostPage = 4096;
        const std::uint64_t first = start / kHostPage * kHostPage;
        (void)madvise(
            const_cast<std::uint8_t*>(static_cast<const std::uint8_t*>(
                            region.data) +
                        first),
            region.size - first, MADV_DONTNEED);
      }
      if (region.file_descriptor >= 0) {
        (void)posix_fadvise(region.file_descriptor, 0, 0,
                            POSIX_FADV_DONTNEED);
      }
    }
    if (!dfly_loaded_ && std::getenv("HY4_NO_DFLY") == nullptr) {
      if (const char* path = std::getenv("HY4_DFLY_MODEL")) {
        LoadDfly(path);
      }
    }
    if ((upload_mtp || dfly_loaded_) && draft_q8) {
      draft_head_ = MakeQ8Mirror(output_, "draft head q8");
      if (dfly_loaded_ && !draft_head_.empty()) {
        dfly_head_q4k_ = MakeQ4KFromQ8Mirror(draft_head_, "dfly head q4k");
      }
      Check(hipStreamSynchronize(nullptr), "draft head mirrors sync");
      std::fprintf(stderr, "[hy4] draft head: %s%s\n",
                   std::string(gufo::core::ToString(draft_head_.type)).c_str(),
                   dfly_head_q4k_.empty() ? "" : " (dfly=Q4_K)");
    }
  }

  void AllocateScratch() {
    const std::uint32_t hc = config_.hc_mult;
    const std::uint32_t hidden = config_.hidden_size;
    const std::uint32_t max_heads = *std::max_element(config_.heads.begin(),
                                                       config_.heads.end());
    const std::uint32_t q_dim = max_heads * config_.key_length_mla;
    const std::uint32_t v_dim = max_heads * config_.value_length_mla;
    const std::uint32_t nope = config_.NopeDim();
    const std::uint32_t rot = config_.rotary_dim;
    const std::uint32_t kv_width = config_.kv_row_width;
    const std::uint32_t v_head = config_.value_length_mla;
    const std::uint32_t engram_rows =
        config_.engram_columns * config_.engram_head_dim;

    hc_state_ = NewDevice<float>(hc * hidden);
    hc_next_ = NewDevice<float>(hc * hidden);
    flat_norm_ = NewDevice<float>(hc * hidden);
    hc_mixes_ = NewDevice<float>(2 * hc);
    hc_pre_ = NewDevice<float>(hc);
    hc_post_ = NewDevice<float>(hc);
    cur_ = NewDevice<float>(hidden);
    norm_ = NewDevice<float>(hidden);
    qr_ = NewDevice<float>(config_.q_lora_rank);
    qr_norm_ = NewDevice<float>(config_.q_lora_rank);
    q_ = NewDevice<float>(q_dim);
    q_nope_ = NewDevice<float>(max_heads * nope);
    q_pe_ = NewDevice<float>(max_heads * rot);
    q_abs_ = NewDevice<float>(max_heads * kv_width);
    kv_ = NewDevice<float>(kv_width);
    attn_heads_ = NewDevice<float>(max_heads * config_.kv_lora_rank);
    attn_out_ = NewDevice<float>(v_dim);
    attn_gate_ = NewDevice<float>(v_dim);
    attn_proj_ = NewDevice<float>(v_dim);
    ffn_out_ = NewDevice<float>(hidden);
    router_logits_ = NewDevice<float>(config_.num_experts);
    selected_ = NewDevice<std::int32_t>(config_.experts_used);
    router_weights_ = NewDevice<float>(config_.experts_used);
    routed_in_ = NewDevice<float>(config_.expert_latent);
    expert_gate_ = NewDevice<float>(
        static_cast<std::size_t>(config_.experts_used) *
            plan_.experts.ff_count);
    expert_up_ = NewDevice<float>(
        static_cast<std::size_t>(config_.experts_used) *
            plan_.experts.ff_count);
    expert_mid_ = NewDevice<float>(
        static_cast<std::size_t>(config_.experts_used) *
            plan_.experts.ff_count);
    expert_down_ = NewDevice<float>(
        static_cast<std::size_t>(config_.experts_used) *
            config_.expert_latent);
    moe_latent_ = NewDevice<float>(config_.expert_latent);
    shared_gate_ = NewDevice<float>(config_.expert_ff);
    shared_up_ = NewDevice<float>(config_.expert_ff);
    shared_mid_ = NewDevice<float>(config_.expert_ff);
    shared_out_ = NewDevice<float>(hidden);
    dense_gate_ = NewDevice<float>(config_.dense_ff);
    dense_up_ = NewDevice<float>(config_.dense_ff);
    dense_mid_ = NewDevice<float>(config_.dense_ff);
    engram_rows_dev_ = NewDevice<float>(engram_rows);
    engram_valid_dev_ = NewDevice<float>(config_.engram_columns);
    engram_kv_dev_ = NewDevice<float>(hidden * (hc + 1));
    final_ = NewDevice<float>(hidden);
    final_norm_ = NewDevice<float>(hidden);
    logits_ = NewDevice<float>(config_.vocab_size);
    const std::uint32_t idx_width = config_.indexer_head_dim;
    const std::uint32_t max_pool = (context_ + config_.indexer_kpool - 1) /
                                   config_.indexer_kpool;
    scores_ = NewDevice<float>(
        static_cast<std::size_t>(max_heads) *
        std::max<std::uint32_t>(context_, 2048));
    idx_ik_ = NewDevice<float>(idx_width);
    idx_iv_ = NewDevice<float>(idx_width);
    idx_ig_ = NewDevice<float>(idx_width);
    idx_iq_ = NewDevice<float>(config_.indexer_heads * idx_width);
    idx_weights_ = NewDevice<float>(config_.indexer_heads);
    idx_scores_ = NewDevice<float>(std::max<std::uint32_t>(max_pool, 1));
    idx_selected_ = NewDevice<std::int32_t>(
        std::max<std::uint32_t>(config_.indexer_top_k / config_.indexer_kpool,
                                1));
    idx_used_ = NewDevice<std::uint8_t>(std::max<std::uint32_t>(max_pool, 1));
    idx_cells_ = NewDevice<std::int32_t>(config_.indexer_top_k + config_.indexer_kpool);
    const std::uint32_t B = chunk_tokens_;
    b_tokens_ = NewDevice<std::int32_t>(B);
    b_rope_pos_ = NewDevice<std::uint32_t>(B);
    b_hc_state_ = NewDevice<float>(static_cast<std::size_t>(B) * hc * hidden);
    b_hc_next_ = NewDevice<float>(static_cast<std::size_t>(B) * hc * hidden);
    b_flat_ = NewDevice<float>(static_cast<std::size_t>(B) * hc * hidden);
    b_hc_mixes_ = NewDevice<float>(static_cast<std::size_t>(B) * 2 * hc);
    b_hc_pre_ = NewDevice<float>(static_cast<std::size_t>(B) * hc);
    b_hc_post_ = NewDevice<float>(static_cast<std::size_t>(B) * hc);
    b_cur_ = NewDevice<float>(static_cast<std::size_t>(B) * hidden);
    b_norm_ = NewDevice<float>(static_cast<std::size_t>(B) * hidden);
    b_qr_ = NewDevice<float>(static_cast<std::size_t>(B) * config_.q_lora_rank);
    b_qr_norm_ = NewDevice<float>(static_cast<std::size_t>(B) * config_.q_lora_rank);
    b_q_ = NewDevice<float>(static_cast<std::size_t>(B) * q_dim);
    b_q_nope_ = NewDevice<float>(static_cast<std::size_t>(B) * max_heads * nope);
    b_q_pe_ = NewDevice<float>(static_cast<std::size_t>(B) * max_heads * rot);
    b_q_abs_ = NewDevice<float>(static_cast<std::size_t>(B) * max_heads * kv_width);
    b_q_abs_half_ =
        NewDevice<__half>(static_cast<std::size_t>(B) * max_heads * kv_width);
    const std::uint64_t gemv_scratch_bytes = hy4_gemv_scratch_bytes();
    gemv_scratch_ = NewDevice<std::uint8_t>(gemv_scratch_bytes);
    Check(hipMemset(gemv_scratch_, 0, gemv_scratch_bytes),
          "gemv scratch zero");
    b_kv_ = NewDevice<float>(static_cast<std::size_t>(B) * kv_width);
    b_attn_heads_ = NewDevice<float>(
        static_cast<std::size_t>(B) * max_heads * config_.kv_lora_rank);
    b_attn_proj_ = NewDevice<float>(static_cast<std::size_t>(B) * v_dim);
    b_attn_gate_ = NewDevice<float>(static_cast<std::size_t>(B) * v_dim);
    b_attn_out_ = NewDevice<float>(static_cast<std::size_t>(B) * hidden);
    b_ffn_out_ = NewDevice<float>(static_cast<std::size_t>(B) * hidden);
    b_router_logits_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.num_experts);
    b_selected_ = NewDevice<std::int32_t>(
        static_cast<std::size_t>(B) * config_.experts_used);
    b_router_weights_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.experts_used);
    b_routed_in_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.expert_latent);
    b_expert_down_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.experts_used *
        config_.expert_latent);
    b_moe_latent_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.expert_latent);
    // Routed F16-WMMA scratch. The compact map pads every expert bucket to 16
    // rows; a 128-token tile map needs at most one entry per bucket plus one.
    const std::size_t moe_slots =
        static_cast<std::size_t>(B) * config_.experts_used;
    const std::size_t moe_compact =
        qrocm::RoutedCompactRows(moe_slots, config_.num_experts);
    moe_counts_ = NewDevice<std::uint32_t>(config_.num_experts);
    moe_pad_bounds_ = NewDevice<std::int32_t>(config_.num_experts + 1);
    moe_cursors_ = NewDevice<std::int32_t>(config_.num_experts + 1);
    moe_rows_token_ = NewDevice<std::int32_t>(moe_compact);
    moe_rows_slot_ = NewDevice<std::int32_t>(moe_compact);
    moe_tiles_ = NewDevice<std::int32_t>(
        std::max(moe_compact + config_.num_experts + 16,
                 static_cast<std::size_t>(64u * config_.experts_used +
                                          config_.num_experts + 16)));
    moe_x_half_ = NewDevice<__half>(
        static_cast<std::size_t>(B) * config_.expert_latent);
    moe_up_half_ = NewDevice<__half>(moe_slots * plan_.experts.ff_count);
    b_shared_gate_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.expert_ff);
    b_shared_up_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.expert_ff);
    b_shared_mid_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.expert_ff);
    b_shared_out_ = NewDevice<float>(static_cast<std::size_t>(B) * hidden);
    b_dense_gate_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.dense_ff);
    b_dense_up_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.dense_ff);
    b_dense_mid_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.dense_ff);
    b_engram_rows_ = NewDevice<float>(
        static_cast<std::size_t>(B) * engram_rows);
    b_engram_valid_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.engram_columns);
    b_engram_kv_ = NewDevice<float>(
        static_cast<std::size_t>(B) * hidden * (hc + 1));
    b_idx_ik_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.indexer_head_dim);
    b_idx_iv_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.indexer_head_dim);
    b_idx_ig_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.indexer_head_dim);
    b_idx_iq_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.indexer_heads *
        config_.indexer_head_dim);
    b_idx_weights_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.indexer_heads);
    b_scores_ = NewDevice<float>(
        static_cast<std::size_t>(kScoreTokens) * max_heads *
        std::max<std::uint32_t>(config_.sliding_window, 2048));
    // Masked indexer attention: per-token cell lists plus a dense key mask.
    const std::uint32_t mask_cells =
        std::max<std::uint32_t>(1, config_.indexer_top_k / config_.indexer_kpool -
                                      (config_.indexer_select_tail ? 1U : 0U)) *
            config_.indexer_kpool +
        config_.indexer_kpool;
    b_mask_cells_ = NewDevice<std::int32_t>(
        static_cast<std::size_t>(B) * mask_cells);
    b_cell_counts_ = NewDevice<std::uint32_t>(B);
    const std::uint32_t idx_max_pools = std::max<std::uint32_t>(
        1, config_.indexer_top_k / config_.indexer_kpool -
               (config_.indexer_select_tail ? 1U : 0U));
    b_idx_pool_counts_ = NewDevice<std::uint32_t>(B);
    b_idx_selected_batch_ =
        NewDevice<std::int32_t>(static_cast<std::size_t>(B) * idx_max_pools);
    b_key_mask_ = NewDevice<std::uint32_t>(
        static_cast<std::size_t>(B) * kMaskedKeyLimit);
    if (layers_.size() > config_.num_layers) {
      mtp_e_ = NewDevice<float>(hidden);
      mtp_en_ = NewDevice<float>(hidden);
      mtp_hn_ = NewDevice<float>(hidden);
      mtp_cat_ = NewDevice<float>(2 * hidden);
      draft_kv_ = NewDevice<__half>(
          static_cast<std::size_t>(context_) * config_.kv_row_width);
      spec_h_ = NewDevice<float>(hidden);
      // Rows the draft head never writes must read as zeros: an uninitialised
      // row produces an arbitrary attention score and swamps the softmax.
      Check(hipMemset(draft_kv_, 0,
                      static_cast<std::size_t>(context_) *
                          config_.kv_row_width * sizeof(__half)),
            "draft kv zero");
    }
    moe_gidx_ = NewDevice<std::int32_t>(
        static_cast<std::size_t>(config_.num_experts) * 256);
    moe_gcnt_ = NewDevice<std::uint32_t>(config_.num_experts);
  }

  struct StateRegion {
    std::size_t offset{0};
    std::size_t bytes{0};
    const void* data{nullptr};
    bool host{false};
  };

  std::uint32_t MaxIndexerPools() const {
    return std::max<std::uint32_t>(
        1, context_ / std::max<std::uint32_t>(1, config_.indexer_kpool));
  }

  // An indexer row is read once, when the pool closes over its group of
  // kpool rows, so the values and the gates live in a ring rather than in
  // one row per token of the context. A prefill chunk stores all its rows
  // before it pools them, and the rows of its last, open group wait for the
  // next chunk: the ring holds a chunk and a group. It is a multiple of
  // kpool, so a group never wraps around it.
  std::uint32_t IndexerRingRows() const {
    const std::uint32_t kpool =
        std::max<std::uint32_t>(1, config_.indexer_kpool);
    const std::uint32_t rows = chunk_tokens_ + kpool;
    return (rows + kpool - 1) / kpool * kpool;
  }

  std::size_t RingRow(std::uint32_t pos) const {
    return pos % IndexerRingRows();
  }

  std::size_t TokensBytes() const {
    return sizeof(std::uint64_t) +
           static_cast<std::size_t>(context_) * sizeof(std::int32_t);
  }

  std::size_t KvBytesFor(std::uint32_t il) const {
    const std::uint32_t rows = layers_[il].is_swa ? SwaRows() : context_;
    return static_cast<std::size_t>(rows) * config_.kv_row_width *
           sizeof(__half);
  }

  // What a session holds from its creation: tokens, the sliding-window K/V
  // rings and the indexer value, gate and pool-norm buffers.
  std::size_t FixedStateBytesImpl() const {
    std::size_t total = TokensBytes();
    for (std::uint32_t il = 0; il < run_layers_; ++il) {
      if (layers_[il].is_swa) total += KvBytesFor(il);
      if (layers_[il].owns_indexer) {
        total += static_cast<std::size_t>(IndexerRingRows()) *
                 config_.indexer_head_dim * sizeof(float) * 2;
        total += static_cast<std::size_t>(MaxIndexerPools()) * sizeof(float);
      }
    }
    return total;
  }

  // What a session holds in its regions at the full context.
  std::size_t DemandStateBytesImpl() const {
    std::size_t total = 0;
    for (std::uint32_t il = 0; il < run_layers_; ++il) {
      if (!layers_[il].is_swa) total += KvBytesFor(il);
      if (layers_[il].owns_indexer) {
        total += static_cast<std::size_t>(MaxIndexerPools()) *
                 config_.indexer_head_dim *
                 (sizeof(float) + sizeof(__half));
      }
    }
    return total;
  }

  std::size_t SerializedStateBytesImpl() const {
    std::size_t total = TokensBytes();
    for (std::uint32_t il = 0; il < run_layers_; ++il) {
      total += KvBytesFor(il);
      if (layers_[il].owns_indexer) {
        total += static_cast<std::size_t>(IndexerRingRows()) *
                 config_.indexer_head_dim * sizeof(float) * 2;
        total += static_cast<std::size_t>(MaxIndexerPools()) *
                 config_.indexer_head_dim * sizeof(float);
      }
    }
    return total;
  }

  std::size_t StateBytesImpl() const {
    return SerializedStateBytesImpl();
  }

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
                     std::span<std::byte> out) const {
    const std::size_t first = std::max(offset, region.offset);
    const std::size_t end =
        std::min(offset + out.size(), region.offset + region.bytes);
    if (first >= end) return;
    const std::size_t length = end - first;
    const auto* source =
        static_cast<const std::byte*>(region.data) + (first - region.offset);
    auto* dest = out.data() + (first - offset);
    if (region.host) {
      std::memcpy(dest, source, length);
    } else {
      Check(hipMemcpy(dest, source, length, hipMemcpyHostToDevice),
            "state capture");
    }
  }

  void CopyRegionIn(StateRegion region, std::size_t offset,
                    std::span<const std::byte> in) {
    const std::size_t first = std::max(offset, region.offset);
    const std::size_t end =
        std::min(offset + in.size(), region.offset + region.bytes);
    if (first >= end) return;
    const std::size_t length = end - first;
    const auto* source = in.data() + (first - offset);
    auto* dest =
        static_cast<std::byte*>(const_cast<void*>(region.data)) +
        (first - region.offset);
    if (region.host) {
      std::memcpy(dest, source, length);
    } else {
      Check(hipMemcpy(dest, source, length, hipMemcpyHostToDevice),
            "state restore");
    }
  }

 public:
  std::size_t RoundedStateBytes() const {
    return (StateBytesImpl() + 4095) / 4096 * 4096;
  }

  std::size_t StateBytes() const { return RoundedStateBytes(); }

  void CaptureStatePiece(const State& state, std::size_t offset,
                         std::span<std::byte> out) const {
    if (offset > RoundedStateBytes() || out.size() > RoundedStateBytes() - offset)
      throw std::invalid_argument("state capture range is out of bounds");
    // Pages the session never wrote are not mapped: reading them faults.
    if (state.kv_region && state.kv_region->demand_mapped())
      throw std::logic_error("a demand-mapped session has no whole-state image");
    capture_count_ = state.tokens.size();
    std::fill(state.token_scratch.begin(), state.token_scratch.end(), 0);
    std::copy(state.tokens.begin(), state.tokens.end(),
              state.token_scratch.begin());
    ForEachRegion(state, true, [&](const StateRegion& region) {
      CopyRegionOut(region, offset, out);
    });
    if (offset + out.size() > StateBytesImpl()) {
      const std::size_t first =
          offset >= StateBytesImpl() ? 0 : StateBytesImpl() - offset;
      std::fill(out.begin() + static_cast<std::ptrdiff_t>(first), out.end(),
                std::byte{});
    }
  }

  void LoadStatePiece(State& state, std::size_t offset,
                      std::span<const std::byte> in) {
    if (offset > RoundedStateBytes() || in.size() > RoundedStateBytes() - offset)
      throw std::invalid_argument("state restore range is out of bounds");
    if (state.kv_region && state.kv_region->demand_mapped())
      throw std::logic_error("a demand-mapped session has no whole-state image");
    ForEachRegion(state, false,
                  [&](StateRegion region) { CopyRegionIn(region, offset, in); });
  }

  void CommitRestore(State& state) {
    state.spec_valid = false;
    state.restored_logits.clear();
    const std::size_t count = std::min<std::size_t>(
        state.restored_tokens,
        static_cast<std::size_t>(context_));
    state.tokens.assign(state.token_scratch.begin(),
                        state.token_scratch.begin() + count);
    ResetNgramIndex(state);
    for (std::uint32_t il = 0; il < run_layers_; ++il) {
      if (layers_[il].owns_indexer) {
        state.indexers[il].pool_count = static_cast<std::uint32_t>(
            count / std::max<std::uint32_t>(1, config_.indexer_kpool));
        state.indexers[il].pool_f16_synced = 0;
      }
    }
  }

  void CopyRowsDevice(const void* src, std::size_t row_bytes,
                      std::size_t ring_rows, std::size_t first,
                      std::size_t end, std::span<std::byte> out) const {
    const std::size_t count = end - first;
    if (count == 0) return;
    if (ring_rows == 0) {
      Check(hipMemcpy(out.data(),
                      static_cast<const std::byte*>(src) + first * row_bytes,
                      count * row_bytes, hipMemcpyDefault),
            "row cache capture");
      return;
    }
    const std::size_t start = first % ring_rows;
    const std::size_t first_part = std::min(count, ring_rows - start);
    Check(hipMemcpy(out.data(),
                    static_cast<const std::byte*>(src) + start * row_bytes,
                    first_part * row_bytes, hipMemcpyDefault),
          "row cache capture");
    if (count > first_part) {
      Check(hipMemcpy(out.data() + first_part * row_bytes, src,
                      (count - first_part) * row_bytes,
                      hipMemcpyDefault),
            "row cache capture wrap");
    }
  }

  void CopyRowsDeviceIn(void* dst, std::size_t row_bytes,
                        std::size_t ring_rows, std::size_t first,
                        std::size_t end, std::span<const std::byte> in,
                        gufo::hip::TransferStream* transfer = nullptr,
                        std::size_t valid_rows = 0) {
    // A ring buffer retains only the last `ring_rows` rows of `valid_rows`.
    // Chunk-aligned restores can deliver earlier rows that alias the same ring
    // slots as newer rows; clipping dead rows makes concurrent multi-stream and
    // SDMA restores race-free and avoids redundant H2D traffic.
    if (ring_rows != 0 && valid_rows > ring_rows) {
      const std::size_t live_first = valid_rows - ring_rows;
      if (end <= live_first) return;
      if (first < live_first) {
        const std::size_t skip = live_first - first;
        in = in.subspan(skip * row_bytes);
        first = live_first;
      }
    }
    const std::size_t count = end - first;
    if (count == 0) return;
    const auto copy_to_device = [&](void* d, const void* s, std::size_t bytes,
                                    const char* what) {
      if (transfer != nullptr) {
        Check(gufo::hip::CopySnapshotToDevice(d, s, bytes, *transfer), what);
      } else {
        Check(hipMemcpy(d, s, bytes, hipMemcpyDefault), what);
      }
    };
    if (ring_rows == 0) {
      copy_to_device(static_cast<std::byte*>(dst) + first * row_bytes,
                     in.data(), count * row_bytes, "row cache restore");
      return;
    }
    const std::size_t start = first % ring_rows;
    const std::size_t first_part = std::min(count, ring_rows - start);
    copy_to_device(static_cast<std::byte*>(dst) + start * row_bytes, in.data(),
                   first_part * row_bytes, "row cache restore");
    if (count > first_part) {
      copy_to_device(dst, in.data() + first_part * row_bytes,
                     (count - first_part) * row_bytes,
                     "row cache restore wrap");
    }
  }

 public:
  std::size_t LayerCount() const { return run_layers_; }
  bool LayerIsSwa(std::uint32_t layer) const {
    return layer < run_layers_ && layers_[layer].is_swa;
  }
  bool LayerHasIndexer(std::uint32_t layer) const {
    return layer < run_layers_ && layers_[layer].owns_indexer;
  }
  std::size_t KvRowBytes() const {
    return static_cast<std::size_t>(config_.kv_row_width) * sizeof(__half);
  }
  // SWA layers keep a full chunk plus one window of rows.  Prefill stores a
  // whole chunk before it attends, so a bare sliding_window ring would evict
  // the lookback that the first tokens of the chunk still need.
  std::uint32_t SwaRows() const {
    const std::uint32_t chunk = std::max<std::uint32_t>(chunk_tokens_, 512);
    return std::max<std::uint32_t>(config_.sliding_window,
                                   chunk + config_.sliding_window - 1);
  }
  std::size_t KvRows(std::uint32_t layer) const {
    return layers_[layer].is_swa ? SwaRows() : context_;
  }
  std::size_t IndexerRowBytes() const {
    return static_cast<std::size_t>(config_.indexer_head_dim) * sizeof(float);
  }
  std::size_t IndexerPoolRows() const { return MaxIndexerPools(); }
  std::size_t FixedStateBytes() const { return FixedStateBytesImpl(); }
  std::size_t DemandStateBytes() const { return DemandStateBytesImpl(); }

  void CopyKvRowsOut(const State& state, std::uint32_t layer,
                     std::size_t first, std::size_t end,
                     std::span<std::byte> out) const {
    CopyRowsDevice(state.kv_cache[layer], KvRowBytes(),
                   layers_[layer].is_swa ? KvRows(layer) : 0, first, end,
                   out);
  }
  void CopyKvRowsIn(State& state, std::uint32_t layer, std::size_t first,
                    std::size_t end, std::span<const std::byte> in,
                    gufo::hip::TransferStream* transfer = nullptr,
                    std::size_t valid_rows = 0) {
    // BeginRowRestore backs all rows on the serving thread before any
    // restore-beside-decode worker runs; keep a guard for direct callers.
    if (!layers_[layer].is_swa &&
        (!state.kv_region || state.kv_region->backed_rows() < end)) {
      EnsureState(state, static_cast<std::uint32_t>(end));
    }
    CopyRowsDeviceIn(state.kv_cache[layer], KvRowBytes(),
                     layers_[layer].is_swa ? KvRows(layer) : 0, first, end,
                     in, transfer, valid_rows);
  }
  void CopyIndexerRowsOut(const State& state, std::uint32_t layer,
                          std::uint32_t which, std::size_t first,
                          std::size_t end, std::span<std::byte> out) const {
    if (!layers_[layer].owns_indexer) return;
    const IndexerState& st = state.indexers[layer];
    // Values and gates sit in their ring; the pool rows do not.
    const std::size_t ring = which == 2 ? 0 : IndexerRingRows();
    const void* src = which == 0 ? static_cast<const void*>(st.iv)
                                 : which == 1
                                       ? static_cast<const void*>(st.ig)
                                       : static_cast<const void*>(st.pool);
    CopyRowsDevice(src, IndexerRowBytes(), ring, first, end, out);
  }
  void CopyIndexerRowsIn(State& state, std::uint32_t layer,
                         std::uint32_t which, std::size_t first,
                         std::size_t end, std::span<const std::byte> in,
                         gufo::hip::TransferStream* transfer = nullptr,
                         std::size_t valid_rows = 0) {
    if (!layers_[layer].owns_indexer) return;
    IndexerState& st = state.indexers[layer];
    const std::size_t ring = which == 2 ? 0 : IndexerRingRows();
    if (which == 2) {
      const std::uint32_t need =
          static_cast<std::uint32_t>(end * config_.indexer_kpool);
      if (!state.pool_region || state.pool_region->backed_rows() < end) {
        EnsureState(state, need);
      }
      st.pool_f16_synced = std::min<std::uint32_t>(
          st.pool_f16_synced, static_cast<std::uint32_t>(first));
    }
    void* dst = which == 0 ? static_cast<void*>(st.iv)
                           : which == 1 ? static_cast<void*>(st.ig)
                                        : static_cast<void*>(st.pool);
    CopyRowsDeviceIn(dst, IndexerRowBytes(), ring, first, end, in, transfer,
                     valid_rows);
  }
  void CopyTokenRowsOut(const State& state, std::size_t first,
                        std::size_t end, std::span<std::byte> out) const {
    if (end > state.tokens.size() || out.size() != (end - first) * 4)
      throw std::invalid_argument(
          "token row range is out of bounds: first=" + std::to_string(first) +
          " end=" + std::to_string(end) + " rows=" +
          std::to_string(state.tokens.size()) + " bytes=" +
          std::to_string(out.size()));
    std::memcpy(out.data(), state.tokens.data() + first, (end - first) * 4);
  }
  void CopyTokenRowsIn(State& state, std::size_t first, std::size_t end,
                       std::span<const std::byte> in) {
    if (in.size() != (end - first) * 4)
      throw std::invalid_argument("token row size is invalid");
    if (state.tokens.size() < end) state.tokens.resize(end, 0);
    std::memcpy(state.tokens.data() + first, in.data(), (end - first) * 4);
    state.ngram_indexed = 0u;
    state.ngram_crc_pos = 0u;
  }
  void BeginRowRestore(State& state, std::size_t valid_rows = 0) {
    state.restored_logits.clear();
    if (valid_rows > 0) {
      EnsureState(state, static_cast<std::uint32_t>(valid_rows));
    }
  }
  void CommitRowRestore(
      State& state,
      std::size_t valid_rows = static_cast<std::size_t>(-1)) {
    if (valid_rows != static_cast<std::size_t>(-1) &&
        state.tokens.size() != valid_rows) {
      state.tokens.resize(valid_rows, 0);
    }
    ResetNgramIndex(state);
    if (!state.restored_spec_valid) {
      state.spec_valid = false;
      state.dfly_tap_rows = 0;
      state.dfly_tap_row = 0;
      state.dfly_tap_base = 0;
    }
    state.restored_spec_valid = false;
    for (std::uint32_t il = 0; il < run_layers_; ++il) {
      if (layers_[il].owns_indexer) {
        state.indexers[il].pool_count = static_cast<std::uint32_t>(
            state.tokens.size() /
            std::max<std::uint32_t>(1, config_.indexer_kpool));
        state.indexers[il].pool_f16_synced = std::min(
            state.indexers[il].pool_f16_synced, state.indexers[il].pool_count);
      }
    }
  }
  void ReconcilePosition(State& state, std::size_t valid_rows) {
    if (state.tokens.size() > valid_rows) {
      state.tokens.resize(valid_rows);
      state.restored_logits.clear();
    }
    if (state.ngram_crc_pos > valid_rows || state.ngram_indexed > valid_rows) {
      ResetNgramIndex(state);
    }
    const std::uint32_t kpool =
        std::max<std::uint32_t>(1u, config_.indexer_kpool);
    const std::uint32_t max_pools =
        static_cast<std::uint32_t>(valid_rows / kpool);
    for (std::uint32_t il = 0; il < run_layers_; ++il) {
      if (layers_[il].owns_indexer) {
        state.indexers[il].pool_count =
            std::min(state.indexers[il].pool_count, max_pools);
        state.indexers[il].pool_f16_synced = std::min(
            state.indexers[il].pool_f16_synced, state.indexers[il].pool_count);
      }
    }
  }
  std::size_t LogitsBytes() const {
    return static_cast<std::size_t>(config_.vocab_size) * sizeof(float);
  }
  void CopyLogitsOut(std::span<std::byte> out) const {
    if (out.size() != LogitsBytes())
      throw std::invalid_argument("logits cache size mismatch");
    Check(hipMemcpy(out.data(), logits_, out.size(), hipMemcpyDeviceToHost),
          "logits cache capture");
  }
  void CopyLogitsIn(std::span<const std::byte> in) {
    if (in.size() != LogitsBytes())
      throw std::invalid_argument("logits cache mismatch");
    Check(hipMemcpy(logits_, in.data(), in.size(), hipMemcpyHostToDevice),
          "logits cache restore");
  }
  std::size_t PrivateStateBytes() const {
    const std::size_t tap_stride = IndexerCellCapacity();
    return LogitsBytes() + sizeof(std::uint32_t) +
           static_cast<std::size_t>(config_.hidden_size) * sizeof(float) +
           sizeof(std::uint32_t) * 2 +
           static_cast<std::size_t>(DflyLayerCount()) *
               (sizeof(std::uint32_t) + tap_stride * sizeof(std::int32_t));
  }
  void CopyPrivateOut(const State& state, std::span<std::byte> out) const {
    if (out.size() != PrivateStateBytes())
      throw std::invalid_argument("private state cache size mismatch");
    std::byte* dst = out.data();
    const std::size_t logits_bytes = LogitsBytes();
    if (state.restored_logits.size() * sizeof(float) == logits_bytes) {
      std::memcpy(dst, state.restored_logits.data(), logits_bytes);
    } else {
      Check(hipMemcpy(dst, logits_, logits_bytes, hipMemcpyDefault),
            "private logits capture");
    }
    dst += logits_bytes;

    const std::uint32_t spec_valid =
        (state.spec_valid && state.spec_h != nullptr) ? 1u : 0u;
    std::memcpy(dst, &spec_valid, sizeof(spec_valid));
    dst += sizeof(spec_valid);

    const std::size_t spec_bytes =
        static_cast<std::size_t>(config_.hidden_size) * sizeof(float);
    if (spec_valid != 0) {
      Check(hipMemcpy(dst, state.spec_h, spec_bytes, hipMemcpyDefault),
            "private spec_h capture");
    } else {
      std::memset(dst, 0, spec_bytes);
    }
    dst += spec_bytes;

    const std::uint32_t tap_stride = IndexerCellCapacity();
    const std::uint32_t has_taps =
        (dfly_loaded_ && !state.dfly_taps.empty() &&
         state.dfly_taps.size() == DflyLayerCount() && state.dfly_tap_rows > 0 &&
         state.dfly_tap_row < state.dfly_tap_rows &&
         state.dfly_tap_stride == tap_stride)
            ? 1u
            : 0u;
    std::memcpy(dst, &tap_stride, sizeof(tap_stride));
    dst += sizeof(tap_stride);
    std::memcpy(dst, &has_taps, sizeof(has_taps));
    dst += sizeof(has_taps);

    const std::size_t tap_bytes = tap_stride * sizeof(std::int32_t);
    for (std::uint32_t slot = 0; slot < DflyLayerCount(); ++slot) {
      std::uint32_t has_sel = 0u;
      if (has_taps != 0 &&
          state.dfly_tap_has_sel[static_cast<std::size_t>(slot) *
                                     kHy4DflyTapRows +
                                 state.dfly_tap_row] != 0) {
        has_sel = 1u;
      }
      std::memcpy(dst, &has_sel, sizeof(has_sel));
      dst += sizeof(has_sel);
      if (has_sel != 0) {
        Check(hipMemcpy(dst,
                        state.dfly_taps[slot] +
                            static_cast<std::size_t>(state.dfly_tap_row) *
                                state.dfly_tap_stride,
                        tap_bytes, hipMemcpyDefault),
              "private dfly tap capture");
      } else {
        std::memset(dst, 0, tap_bytes);
      }
      dst += tap_bytes;
    }
  }
  void CopyPrivateIn(State& state, std::span<const std::byte> in,
                     gufo::hip::TransferStream* transfer = nullptr) {
    if (in.size() != PrivateStateBytes())
      throw std::invalid_argument("private state cache size mismatch");
    const auto copy_to_device = [&](void* d, const void* s, std::size_t bytes,
                                    const char* what) {
      if (transfer != nullptr) {
        Check(gufo::hip::CopySnapshotToDevice(d, s, bytes, *transfer), what);
      } else {
        Check(hipMemcpy(d, s, bytes, hipMemcpyDefault), what);
      }
    };
    const std::byte* src = in.data();
    const std::size_t logits_bytes = LogitsBytes();
    // Keep restored logits per-session on the host: LogitsHost(state) and
    // CopyPrivateOut read state.restored_logits directly, and avoiding writes
    // to shared engine logits_ makes restore-beside-decode 100% race-free.
    state.restored_logits.resize(config_.vocab_size);
    std::memcpy(state.restored_logits.data(), src, logits_bytes);
    src += logits_bytes;

    std::uint32_t spec_valid = 0u;
    std::memcpy(&spec_valid, src, sizeof(spec_valid));
    src += sizeof(spec_valid);

    const std::size_t spec_bytes =
        static_cast<std::size_t>(config_.hidden_size) * sizeof(float);
    if (spec_valid != 0 && state.spec_h != nullptr) {
      copy_to_device(state.spec_h, src, spec_bytes, "private spec_h restore");
      state.spec_valid = true;
      state.restored_spec_valid = true;
    } else {
      state.spec_valid = false;
      state.restored_spec_valid = false;
    }
    src += spec_bytes;

    std::uint32_t tap_stride = 0u;
    std::uint32_t has_taps = 0u;
    std::memcpy(&tap_stride, src, sizeof(tap_stride));
    src += sizeof(tap_stride);
    std::memcpy(&has_taps, src, sizeof(has_taps));
    src += sizeof(has_taps);

    const std::size_t expected_stride = IndexerCellCapacity();
    if (tap_stride != expected_stride)
      throw std::invalid_argument("private tap stride mismatch");
    const std::size_t tap_bytes = expected_stride * sizeof(std::int32_t);
    const bool restore_taps =
        has_taps != 0 && dfly_loaded_ && !state.dfly_taps.empty() &&
        state.dfly_taps.size() == DflyLayerCount() &&
        state.dfly_tap_stride == expected_stride;
    for (std::uint32_t slot = 0; slot < DflyLayerCount(); ++slot) {
      std::uint32_t has_sel = 0u;
      std::memcpy(&has_sel, src, sizeof(has_sel));
      src += sizeof(has_sel);
      if (restore_taps) {
        state.dfly_tap_has_sel[static_cast<std::size_t>(slot) *
                               kHy4DflyTapRows] = has_sel != 0 ? 1 : 0;
        if (has_sel != 0) {
          copy_to_device(state.dfly_taps[slot], src, tap_bytes,
                         "private dfly tap restore");
        }
      }
      src += tap_bytes;
    }
    if (restore_taps) {
      state.dfly_tap_rows = 1;
      state.dfly_tap_base = 0;
      state.dfly_tap_row = 0;
    } else {
      state.dfly_tap_rows = 0;
      state.dfly_tap_base = 0;
      state.dfly_tap_row = 0;
    }
  }

 public:
  std::uint32_t IndexerCellCapacity() const {
    const std::uint32_t kpool =
        std::max<std::uint32_t>(1, config_.indexer_kpool);
    const std::uint32_t max_pools = std::max<std::uint32_t>(
        1, config_.indexer_top_k / kpool -
               (config_.indexer_select_tail ? 1U : 0U));
    return max_pools * kpool + kpool;
  }

  /// The batch selection's score buffer, room for `bytes`, grown in
  /// quarter-GiB steps: grown to the need alone, a 128K prompt freed and
  /// allocated it three times per indexer layer per chunk instead of three
  /// times in all. `/tmp/hy4-scores-alloc-exact` grows it to the need.
  /// Returns the host time the allocation took, for the caller's `[idx]` line.
  double EnsureIndexerScores(std::size_t bytes) {
    if (bytes <= b_idx_scores_batch_cap_) return 0.0;
    const auto alloc0 = std::chrono::steady_clock::now();
    if (b_idx_scores_batch_ != nullptr) {
      Check(hipFree(b_idx_scores_batch_), "free indexer scores");
    }
    constexpr std::size_t kScoresStep = std::size_t{256} << 20;
    const std::size_t room =
        Hy4FileExists("/tmp/hy4-scores-alloc-exact")
            ? bytes
            : (bytes + kScoresStep - 1) / kScoresStep * kScoresStep;
    Check(hipMalloc(&b_idx_scores_batch_, room), "alloc indexer scores");
    b_idx_scores_batch_cap_ = room;
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - alloc0)
        .count();
  }

  int DflyTapSlot(std::uint32_t il) const {
    static constexpr std::uint32_t kTargets[] = {25, 29, 33, 37, 41};
    if (!dfly_loaded_) return -1;
    for (std::uint32_t i = 0; i < DflyLayerCount(); ++i) {
      if (kTargets[i] == il) return static_cast<int>(i);
    }
    return -1;
  }

  // Store one row of a layer's target-indexer selection. `has_sel == false`
  // means the target attended to the whole prefix and the drafter must use
  // the iota fallback, exactly like the reference drafter.
  void CaptureDflySelection(State& state, std::uint32_t il,
                            const std::int32_t* cells, bool has_sel) {
    const int slot = DflyTapSlot(il);
    if (slot < 0 || state.dfly_taps.empty()) return;
    state.dfly_tap_rows = 1;
    state.dfly_tap_base = 0;
    state.dfly_tap_row = 0;
    state.dfly_tap_has_sel[static_cast<std::size_t>(slot) *
                               kHy4DflyTapRows] = has_sel ? 1 : 0;
    if (has_sel) {
      Check(hipMemcpyAsync(
                state.dfly_taps[slot], cells,
                static_cast<std::size_t>(state.dfly_tap_stride) *
                    sizeof(std::int32_t),
                hipMemcpyDeviceToDevice, nullptr),
            "dfly tap store");
    }
  }

  // Store one row of a layer's cell list at an explicit per-session row.
  // Batched speculative verify passes use this to leave the taps for every
  // proposed row; the runner later selects the accepted frontier row.
  void CaptureDflySelectionRow(State& state, std::uint32_t il,
                               const std::int32_t* cells, bool has_sel,
                               std::uint32_t row) {
    const int slot = DflyTapSlot(il);
    if (slot < 0 || state.dfly_taps.empty() ||
        row >= kHy4DflyTapRows) {
      return;
    }
    state.dfly_tap_has_sel[static_cast<std::size_t>(slot) *
                               kHy4DflyTapRows + row] =
        has_sel ? 1 : 0;
    if (has_sel) {
      Check(hipMemcpyAsync(
                state.dfly_taps[slot] +
                    static_cast<std::size_t>(row) * state.dfly_tap_stride,
                cells,
                static_cast<std::size_t>(state.dfly_tap_stride) *
                    sizeof(std::int32_t),
                hipMemcpyDeviceToDevice, nullptr),
            "dfly row tap store");
    }
  }

  void CaptureDflySelectionRun(State& state, std::uint32_t il,
                               const std::int32_t* cells,
                               std::uint32_t cell_stride,
                               std::uint32_t first_row,
                               std::uint32_t count) {
    const int slot = DflyTapSlot(il);
    if (slot < 0 || state.dfly_taps.empty() || count == 0 ||
        first_row >= kHy4DflyTapRows) {
      return;
    }
    const std::uint32_t n = std::min(count, kHy4DflyTapRows - first_row);
    for (std::uint32_t i = 0; i < n; ++i) {
      state.dfly_tap_has_sel[static_cast<std::size_t>(slot) *
                                 kHy4DflyTapRows +
                             first_row + i] = 1;
    }
    if (!NoStep9() && !NoStep9Idx() && cell_stride == state.dfly_tap_stride) {
      Check(hipMemcpyAsync(
                state.dfly_taps[slot] +
                    static_cast<std::size_t>(first_row) *
                        state.dfly_tap_stride,
                cells,
                static_cast<std::size_t>(n) * state.dfly_tap_stride *
                    sizeof(std::int32_t),
                hipMemcpyDeviceToDevice, nullptr),
            "dfly run tap store");
    } else {
      for (std::uint32_t i = 0; i < n; ++i) {
        Check(hipMemcpyAsync(
                  state.dfly_taps[slot] +
                      static_cast<std::size_t>(first_row + i) *
                          state.dfly_tap_stride,
                  cells + static_cast<std::size_t>(i) * cell_stride,
                  static_cast<std::size_t>(state.dfly_tap_stride) *
                      sizeof(std::int32_t),
                  hipMemcpyDeviceToDevice, nullptr),
              "dfly row tap store");
      }
    }
  }

  // Store up to 16 rows of a layer's cell lists from a prefill/verify pass.
  // `indexed_by_t` says whether the pass wrote rows at their absolute chunk
  // index (the sparse batch path) or compactly after `fast`.
  void CaptureDflyBatchSelections(State& state, std::uint32_t il,
                                  std::uint32_t T, std::uint32_t fast,
                                  const std::int32_t* cells,
                                  std::uint32_t cell_stride,
                                  bool indexed_by_t) {
    const int slot = DflyTapSlot(il);
    if (slot < 0 || state.dfly_taps.empty() || cells == nullptr ||
        fast >= T) {
      return;
    }
    const std::uint32_t rows = std::min<std::uint32_t>(T, kHy4DflyTapRows);
    const std::uint32_t first = T - rows;
    for (std::uint32_t t = first; t < T; ++t) {
      const std::uint32_t local = t - first;
      const bool has_sel = t >= fast;
      state.dfly_tap_has_sel[static_cast<std::size_t>(slot) *
                                 kHy4DflyTapRows + local] =
          has_sel ? 1 : 0;
      if (!has_sel) continue;
      const int32_t* src =
          cells + static_cast<std::size_t>(indexed_by_t ? t : (t - fast)) *
                      cell_stride;
      Check(hipMemcpyAsync(
                state.dfly_taps[slot] +
                    static_cast<std::size_t>(local) * state.dfly_tap_stride,
                src,
                static_cast<std::size_t>(state.dfly_tap_stride) *
                    sizeof(std::int32_t),
                hipMemcpyDeviceToDevice, nullptr),
            "dfly batch tap store");
    }
    state.dfly_tap_base = first;
    state.dfly_tap_rows = rows;
    state.dfly_tap_row = rows - 1;
  }

  void AllocateState(State& state) {
    const std::uint32_t idx_width = config_.indexer_head_dim;
    const std::uint32_t kpool =
        std::max<std::uint32_t>(1, config_.indexer_kpool);
    state.token_scratch.assign(context_, 0);
    state.kv_cache.assign(run_layers_, nullptr);
    std::vector<std::uint32_t> full_layers, indexer_layers;
    for (std::uint32_t il = 0; il < run_layers_; ++il) {
      // A sliding-window layer keeps a ring in device memory: everything
      // in it is written within one pass and one window.
      if (layers_[il].is_swa) {
        auto b = std::make_unique<GpuBuffer>(static_cast<std::size_t>(SwaRows()) *
                                             config_.kv_row_width *
                                             sizeof(__half));
        state.kv_cache[il] = b->ptr;
        buffers_.push_back(std::move(b));
      } else {
        full_layers.push_back(il);
      }
      if (layers_[il].owns_indexer) indexer_layers.push_back(il);
    }
    // The rows that grow with the context, the full-attention layers' K/V
    // and the indexer pools, sit in two regions: one segment per layer, its
    // rows from the front. Where the device maps pages on demand they take
    // memory as the session writes them, charged to the session's account;
    // elsewhere each region is allocated whole and zeroed, as these buffers
    // always were. HY4_NO_DEMAND_STATE keeps the whole allocation.
    if (DemandMapped())
      state.account =
          std::make_shared<gufo::mem::StateAccount>(kStateMarginTokens);
    std::string error;
    if (!full_layers.empty()) {
      state.kv_region = gufo::mem::Region::Create(
          {.row_bytes = KvRowBytes(),
           .rows = context_,
           .segments = full_layers.size()},
          &error, state.account);
      if (!state.kv_region)
        throw std::runtime_error("session K/V region: " + error);
      const std::size_t stride =
          static_cast<std::size_t>(context_) * KvRowBytes();
      auto* base = static_cast<std::byte*>(state.kv_region->data());
      for (std::size_t s = 0; s < full_layers.size(); ++s)
        state.kv_cache[full_layers[s]] = base + s * stride;
    }
    if (!indexer_layers.empty()) {
      state.pool_region = gufo::mem::Region::Create(
          {.row_bytes = IndexerRowBytes(),
           .rows = MaxIndexerPools(),
           .segments = indexer_layers.size()},
          &error, state.account, kpool);
      if (!state.pool_region)
        throw std::runtime_error("session indexer region: " + error);
      state.pool_f16_region = gufo::mem::Region::Create(
          {.row_bytes = static_cast<std::size_t>(idx_width) * sizeof(__half),
           .rows = MaxIndexerPools(),
           .segments = indexer_layers.size()},
          &error, state.account, kpool);
      if (!state.pool_f16_region)
        throw std::runtime_error("session indexer f16 region: " + error);
    }
    state.dfly_taps.assign(dfly_layers_.size(), nullptr);
    state.dfly_tap_has_sel.assign(
        dfly_layers_.size() * kHy4DflyTapRows, 0);
    state.spec_h = NewDevice<float>(config_.hidden_size);
    state.spec_valid = false;
    state.dfly_tap_stride = IndexerCellCapacity();
    if (dfly_loaded_) {
      for (auto& tap : state.dfly_taps) {
        tap = NewDevice<std::int32_t>(
            static_cast<std::size_t>(kHy4DflyTapRows) *
            state.dfly_tap_stride);
      }
    }
    state.indexers.resize(run_layers_);
    const std::size_t pool_stride =
        static_cast<std::size_t>(MaxIndexerPools()) * IndexerRowBytes();
    const std::size_t pool_f16_stride =
        static_cast<std::size_t>(MaxIndexerPools()) * idx_width *
        sizeof(__half);
    for (std::size_t s = 0; s < indexer_layers.size(); ++s) {
      IndexerState& st = state.indexers[indexer_layers[s]];
      st.pool = static_cast<float*>(static_cast<void*>(
                    static_cast<std::byte*>(state.pool_region->data()) +
                    s * pool_stride));
      st.pool_f16 = static_cast<__half*>(static_cast<void*>(
          static_cast<std::byte*>(state.pool_f16_region->data()) +
          s * pool_f16_stride));
    }
    for (std::uint32_t il = 0; il < run_layers_; ++il) {
      if (!layers_[il].owns_indexer) continue;
      IndexerState& st = state.indexers[il];
      const std::size_t iv_rows = IndexerRingRows();
      st.iv = NewDevice<float>(iv_rows * idx_width);
      st.ig = NewDevice<float>(iv_rows * idx_width);
      st.pool_norm = NewDevice<float>(MaxIndexerPools());
      st.pool_f16_synced = 0;
      Check(hipMemset(st.iv, 0, iv_rows * idx_width * sizeof(float)),
            "memset indexer iv");
      Check(hipMemset(st.ig, 0, iv_rows * idx_width * sizeof(float)),
            "memset indexer ig");
      Check(hipMemset(st.pool_norm, 0,
                      static_cast<std::size_t>(MaxIndexerPools()) *
                          sizeof(float)),
            "memset indexer pool norm");
    }
  }

  // Backs the rows of a session's regions through token `end` (exclusive),
  // the margin past them included, before a pass writes or restores them.
  // Nothing is done once they are backed. Throws when the session's budget
  // cannot pay for a page.
  void EnsureState(const State& state, std::uint32_t end) {
    const std::uint32_t kpool =
        std::max<std::uint32_t>(1, config_.indexer_kpool);
    std::string error;
    if (state.kv_region &&
        !state.kv_region->Ensure(static_cast<std::size_t>(end) +
                                 kStateMarginTokens, &error))
      throw std::runtime_error("session K/V pages: " + error);
    if (state.pool_region &&
        !state.pool_region->Ensure(
            (static_cast<std::size_t>(end) + kStateMarginTokens + kpool - 1) /
                kpool,
            &error))
      throw std::runtime_error("session indexer pages: " + error);
    if (state.pool_f16_region &&
        !state.pool_f16_region->Ensure(
            (static_cast<std::size_t>(end) + kStateMarginTokens + kpool - 1) /
                kpool,
            &error))
      throw std::runtime_error("session indexer f16 pages: " + error);
  }

  // llama.cpp's MMVQ path (one wave per output row, activation quantized per
  // call) measured 20-60% faster than the MMQ 16-row tile for every Q8_0
  // projection in this model, so it is the default for single-token decode.
  void QuantizeX(const float* x, std::uint32_t cols) {
    const std::size_t bytes = qfn_mmq_q8_1_bytes(1, static_cast<int>(cols));
    if (bytes > x_q8_cap_) {
      if (x_q8_ != nullptr) Check(hipFree(x_q8_), "free q8 scratch");
      Check(hipMalloc(&x_q8_, bytes), "alloc q8 scratch");
      x_q8_cap_ = bytes;
    }
    if (qfn_mmq_quantize_q8_1(x, x_q8_, 1, static_cast<int>(cols), nullptr) != 0) {
      throw std::runtime_error("q8 activation quantize");
    }
  }

  // HY4_NAN_CHECK: per-layer finiteness probes.  They only read the last
  // token's row, so they are cheap and do not serialize the layer loop until
  // the single host copy at the end of the chunk. HY4_NAN_CHECK=all probes
  // every row of the batch instead: the rows a pass reads before writing.
  // That was seen to slow the GPU enough to hide the fault the probes are
  // after; HY4_NAN_FOCUS=n probes every row of the first n layers only and
  // keeps, per probe, the first bad element.
  void NanProbe(std::uint32_t slot, const float* x, std::uint32_t n) {
    if (!layer_probes_) return;
    CheckKernel(hy4_check_finite(x, n, nan_flags_ + slot), "nan probe");
    if (FocusSlot(slot) != nullptr) {
      CheckKernel(hy4_check_finite_note(x, n, 0, FocusSlot(slot), 0,
                                        focus_maxabs_),
                  "nan probe focus");
    }
  }

  void NanProbeHalf(std::uint32_t slot, const void* x, std::uint32_t n) {
    if (!layer_probes_) return;
    CheckKernel(hy4_check_finite_half(x, n, nan_flags_ + slot), "nan probe");
    if (FocusSlot(slot) != nullptr) {
      CheckKernel(hy4_check_finite_note(x, n, 1, FocusSlot(slot), 0,
                                        focus_maxabs_),
                  "nan probe focus");
    }
  }

  // The probe's three focus words, or null when its layer is not focused or
  // HY4_NAN_FOCUS_MASK leaves that probe on the last row.
  std::uint32_t* FocusSlot(std::uint32_t slot) {
    const std::uint32_t layer = slot / kNanProbes;
    if (focus_ == nullptr || layer >= focus_index_.size() ||
        focus_index_[layer] < 0 ||
        ((focus_mask_ >> (slot % kNanProbes)) & 1u) == 0) {
      return nullptr;
    }
    return focus_ + (static_cast<std::size_t>(focus_index_[layer]) * kNanProbes +
                     slot % kNanProbes) * 3;
  }

  // The rows of a batch that probe `probe` of layer `il` reads.
  std::uint32_t NanProbeRows(std::uint32_t count, std::uint32_t il,
                             std::uint32_t probe) const {
    static const bool all = [] {
      const char* mode = std::getenv("HY4_NAN_CHECK");
      return mode != nullptr && std::strcmp(mode, "all") == 0;
    }();
    return all || (il < focus_index_.size() && focus_index_[il] >= 0 &&
                   ((focus_mask_ >> probe) & 1u) != 0)
               ? count
               : 1;
  }

  void DenseMatvec(const DeviceTensor& w, const float* x, float* out,
                   std::uint32_t rows, std::uint32_t cols) {
    if (w.type == GgmlType::kQ8_0) {
      if (std::getenv("HY4_SIMPLE_Q8") != nullptr || rows <= 16) {
        CheckKernel(hy4_q8_matvec(w.data, x, out, rows, cols), "q8 matvec");
      } else if (std::getenv("HY4_Q8_MMQ") == nullptr) {
        QuantizeX(x, cols);
        if (qfn_mmq_q8_0_dense_vec_preq(w.data, nullptr, x_q8_, out,
                                        static_cast<int>(rows), 1,
                                        static_cast<int>(cols), nullptr) != 0) {
          throw std::runtime_error("q8 dense matvec (mmvq)");
        }
      } else if (qfn_mmq_q8_0_dense(w.data, x, out, static_cast<int>(rows), 1,
                                    static_cast<int>(cols), nullptr) != 0) {
        throw std::runtime_error("q8 dense matvec");
      }
    } else if (hy4_dense_matvec_coalesced(w.data, TypeCode(w.type), x, out,
                                          rows, cols) != 0) {
      // Wide BF16/F16/F32 projection: one block per row reads coalesced.
    } else {
      CheckKernel(hy4_dense_matvec(w.data, TypeCode(w.type), x, out, rows, cols),
                  "dense matvec");
    }
  }

  void RunIndexer(const DeviceLayer& l, std::uint32_t il,
                  std::uint32_t pos) {
    IndexerState& st = current_->indexers[il];
    const std::uint32_t hidden = config_.hidden_size;
    const std::uint32_t width = config_.indexer_head_dim;
    const std::uint32_t heads = config_.indexer_heads;
    const std::uint32_t kpool = config_.indexer_kpool;
    const std::uint32_t rot = config_.rotary_dim;
    const float theta = config_.RopeThetaFor(il);

    DenseMatvec(l.indexer_attn_k, norm_, idx_ik_, width, hidden);
    if (!NoStep9() && !NoStep9Idx() && width == 128u &&
        l.indexer_kpool_value.type == GgmlType::kQ8_0 &&
        l.indexer_kpool_gate.type == GgmlType::kQ8_0) {
      CheckKernel(hy4_indexer_kv_fused_q8(
                      idx_ik_, l.indexer_k_norm.as<float>(),
                      l.indexer_kpool_value.data, l.indexer_kpool_gate.data,
                      idx_iv_, idx_ig_, nullptr, nullptr, 1u, width,
                      config_.rms_eps),
                  "indexer kv fused q8");
    } else {
      CheckKernel(hy4_rms_norm(idx_ik_, l.indexer_k_norm.as<float>(), idx_ik_, 1,
                               width, config_.rms_eps),
                  "indexer k norm");
      DenseMatvec(l.indexer_kpool_value, idx_ik_, idx_iv_, width, width);
      DenseMatvec(l.indexer_kpool_gate, idx_ik_, idx_ig_, width, width);
    }
    Check(hipMemcpy(st.iv + RingRow(pos) * width, idx_iv_,
                    width * sizeof(float), hipMemcpyDeviceToDevice),
          "indexer iv store");
    Check(hipMemcpy(st.ig + RingRow(pos) * width, idx_ig_,
                    width * sizeof(float), hipMemcpyDeviceToDevice),
          "indexer ig store");

    DenseMatvec(l.indexer_attn_q_b, qr_norm_, idx_iq_, heads * width,
                config_.q_lora_rank);
    RopeTailTokens(*current_, idx_iq_, 1, heads, width, rot, pos, theta,
                   "indexer q rope");
    DenseMatvec(l.indexer_proj, norm_, idx_weights_, heads, hidden);

    const std::uint32_t group_start = pos - (pos % kpool);
    if ((pos % kpool) == kpool - 1) {
      const std::uint32_t pool_row = st.pool_count;
      IndexerPoolOne(*current_, st.iv + RingRow(group_start) * width,
                     st.ig + RingRow(group_start) * width,
                     l.indexer_kpool_ape.as<float>(),
                     l.indexer_kpool_norm.as<float>(),
                     st.pool + static_cast<std::size_t>(pool_row) * width,
                     group_start, kpool, width, rot, theta, config_.rms_eps,
                     "indexer pool");
      ++st.pool_count;
    }

    const std::uint32_t n_pool = st.pool_count;
    const std::uint32_t max_pools = std::max<std::uint32_t>(
        1, config_.indexer_top_k / kpool -
               (config_.indexer_select_tail ? 1U : 0U));
    const std::uint32_t n_top = std::min(n_pool, max_pools);
    const std::uint32_t max_cells =
        max_pools * kpool + kpool;
    if (n_top > 0) {
      CheckKernel(hy4_indexer_scores(
                      idx_iq_, idx_weights_, st.pool, n_pool, heads, width,
                      1.0F / std::sqrt(static_cast<float>(width * heads)),
                      idx_scores_),
                  "indexer scores");
      CheckKernel(hy4_indexer_topk(idx_scores_, idx_used_, idx_selected_,
                                   n_pool, n_top),
                  "indexer topk");
    }
    CheckKernel(hy4_indexer_cells(idx_selected_, n_top, kpool, group_start, pos,
                                  idx_cells_, max_cells),
                "indexer cells");
    CheckKernel(hy4_mla_attention_cells_f16_buf(
                    q_abs_, current_->kv_cache[il], l.attn_sinks.as<float>(), 1,
                    max_cells, idx_cells_, l.heads, config_.kv_row_width,
                    config_.kv_lora_rank,
                    1.0F / std::sqrt(static_cast<float>(config_.key_length_mla)),
                    attn_heads_, scores_),
                "indexed mla attention");
    CaptureDflySelection(*current_, il, idx_cells_, true);
  }

  const DeviceTensor& RouterFor(const DeviceLayer& l,
                                 std::uint32_t tokens) const {
    if (tokens >= 64 && !l.router_f32.empty() &&
        (std::getenv("HY4_F32_ROUTER") != nullptr ||
         Hy4FileExists("/tmp/hy4-f32-router"))) {
      return l.router_f32;
    }
    return l.router;
  }

  // A prefill block's normalized activation in the W8A8 route's tiled Q8
  // form, made once for the projections that all read the same rows. Each
  // projection quantized its input itself, so the FFN block's input went
  // through the pass four times and the attention block's three to five;
  // the pass and its input are the same ones, only launched earlier.
  // /tmp/hy4-no-q8-hoist restores a quantization per projection. nullptr
  // when the projections would not take the W8A8 route.
  const void* QuantizeOnce(const float* x, void** buffer, std::size_t* capacity,
                           std::uint32_t tokens, std::uint32_t cols) {
    if (q8_hoist_off_ || !w8a8_enabled_ || tokens < 64) {
      return nullptr;
    }
    const std::size_t bytes = qrocm::Q8TiledBytes(tokens, cols);
    if (bytes > *capacity) {
      if (*buffer != nullptr) {
        Check(hipFree(*buffer), "free tiled q8");
      }
      Check(hipMalloc(buffer, bytes), "alloc tiled q8");
      *capacity = bytes;
    }
    qrocm::QuantizeQ8Tiled(x, *buffer, tokens, cols, nullptr);
    return *buffer;
  }

  void* EnsureFp16Buf(void** buffer, std::size_t* capacity,
                      std::size_t elements) {
    const std::size_t bytes = elements * sizeof(__half);
    if (bytes > *capacity) {
      if (*buffer != nullptr) {
        Check(hipFree(*buffer), "free hoisted f16");
      }
      Check(hipMalloc(buffer, bytes), "alloc hoisted f16");
      *capacity = bytes;
    }
    return *buffer;
  }

  PinnedEngramSlot& AcquirePinnedEngramSlot(std::uint32_t gen,
                                            std::size_t slot_idx,
                                            std::size_t n_rows,
                                            std::size_t n_valid) {
    auto& vec = eng_pinned_[gen & 1u];
    if (slot_idx >= vec.size()) vec.resize(slot_idx + 1u);
    PinnedEngramSlot& s = vec[slot_idx];
    if (s.ev != nullptr) {
      Check(hipEventSynchronize(s.ev), "sync engram pinned slot");
    } else {
      Check(hipEventCreateWithFlags(&s.ev, hipEventDisableTiming),
            "create engram pinned event");
    }
    if (n_rows > s.rows_cap) {
      if (s.rows != nullptr) Check(hipHostFree(s.rows), "free engram pin rows");
      Check(hipHostMalloc(&s.rows, n_rows * sizeof(float)),
            "alloc engram pin rows");
      s.rows_cap = n_rows;
    }
    if (n_valid > s.valid_cap) {
      if (s.valid != nullptr)
        Check(hipHostFree(s.valid), "free engram pin valid");
      Check(hipHostMalloc(&s.valid, n_valid * sizeof(float)),
            "alloc engram pin valid");
      s.valid_cap = n_valid;
    }
    return s;
  }

  void UploadEngramPrefetch(const EngramPrefetch& pf) {
    if (pf.pinned_rows != nullptr && pf.pinned_valid != nullptr) {
      Check(hipMemcpyAsync(b_engram_rows_, pf.pinned_rows,
                           pf.rows_count * sizeof(float),
                           hipMemcpyHostToDevice, nullptr),
            "engram pinned rows async");
      Check(hipMemcpyAsync(b_engram_valid_, pf.pinned_valid,
                           pf.valid_count * sizeof(float),
                           hipMemcpyHostToDevice, nullptr),
            "engram pinned valid async");
      if (pf.upload_ev != nullptr) {
        Check(hipEventRecord(pf.upload_ev, nullptr), "engram upload event");
      }
    } else {
      Check(hipMemcpy(b_engram_rows_, pf.rows.data(),
                      pf.rows.size() * sizeof(float), hipMemcpyHostToDevice),
            "engram rows");
      Check(hipMemcpy(b_engram_valid_, pf.valid.data(),
                      pf.valid.size() * sizeof(float), hipMemcpyHostToDevice),
            "engram valid");
    }
  }

  const void* ConvertFp16Once(const float* x, void** buffer,
                                std::size_t* capacity, std::uint32_t tokens,
                                std::uint32_t cols) {
    if (!up16_enabled_ || tokens < 9 || cols % 256 != 0) {
      return nullptr;
    }
    const std::size_t bytes =
        static_cast<std::size_t>(tokens) * cols * sizeof(__half);
    if (bytes > *capacity) {
      if (*buffer != nullptr) {
        Check(hipFree(*buffer), "free hoisted f16");
      }
      Check(hipMalloc(buffer, bytes), "alloc hoisted f16");
      *capacity = bytes;
    }
    gufo::hip::LaunchFloatToFp16(
        x, *buffer, static_cast<std::size_t>(tokens) * cols, nullptr);
    return *buffer;
  }

  void EnsureExpertMid(std::size_t elems) {
    if (elems <= b_expert_mid_cap_) return;
    if (b_expert_mid_ != nullptr) {
      Check(hipFree(b_expert_mid_), "free expert mid");
    }
    Check(hipMalloc(&b_expert_mid_, elems * sizeof(float)), "alloc expert mid");
    b_expert_mid_cap_ = elems;
  }

  void EnsureExpertGateUp(std::size_t elems) {
    if (elems <= b_expert_gate_up_cap_) return;
    if (b_expert_gate_ != nullptr) {
      Check(hipFree(b_expert_gate_), "free expert gate");
    }
    if (b_expert_up_ != nullptr) {
      Check(hipFree(b_expert_up_), "free expert up");
    }
    Check(hipMalloc(&b_expert_gate_, elems * sizeof(float)),
          "alloc expert gate");
    Check(hipMalloc(&b_expert_up_, elems * sizeof(float)), "alloc expert up");
    b_expert_gate_up_cap_ = elems;
  }

  DeviceTensor MaybeMirrorF32AsQ8(DeviceTensor w, std::uint32_t rows,
                                  std::uint32_t tokens, std::uint32_t cols) {
    if (w.type == GgmlType::kF32 && rows >= 64 && rows <= 16384 &&
        tokens >= 64 && cols <= 16384 && cols % 32 == 0) {
      void* mirror = nullptr;
      auto it = f32_q8_cache_.find(w.data);
      if (it == f32_q8_cache_.end()) {
        const std::size_t bytes =
            static_cast<std::size_t>(rows) * cols / 32 * 34;
        Check(hipMalloc(&mirror, bytes), "f32 mirror alloc");
        CheckKernel(hy4_f32_to_q8_0(static_cast<const float*>(w.data), mirror,
                                    static_cast<std::uint64_t>(rows) * cols,
                                    nullptr),
                    "f32 mirror quantize");
        f32_q8_cache_.emplace(w.data, mirror);
      } else {
        mirror = it->second;
      }
      w.data = mirror;
      w.type = GgmlType::kQ8_0;
    }
    return w;
  }

  // `x_q8t`: `x` already in the W8A8 route's tiled Q8 form (QuantizeOnce),
  // `x_f16`: `x` already converted to IEEE FP16 (ConvertFp16Once), for the
  // projections that read the same normalized activation.
  void DenseMatmulN(const DeviceTensor& w_in, const float* x, float* out,
                    std::uint32_t rows, std::uint32_t tokens,
                    std::uint32_t cols, const void* x_q8t = nullptr,
                    const void* x_f16 = nullptr) {
    // F32 projections that only rank or mix values (the MoE router) do not
    // need the three-pass f32 emulation.  Mirror them once as Q8_0 blocks and
    // let the W8A8 path run, which is several times faster at these shapes.
    DeviceTensor w = MaybeMirrorF32AsQ8(w_in, rows, tokens, cols);
    if (std::getenv("HY4_TRACE_MM") != nullptr) {
      std::fprintf(stderr, "[mm] rows=%u tokens=%u cols=%u type=%s\n", rows,
                   tokens, cols,
                   std::string(gufo::core::ToString(w.type)).c_str());
    }
    // 1-16 token decode/verify projections: one lane decodes each weight
    // once and contracts it with every token's FP32 activation.  The MMQ
    // dense path used above is tuned for wider prefill tiles.
    const bool use_gemv_dense =
        x != nullptr && tokens > 0 &&
        (tokens <= 8 ||
         (tokens <= 16 && rows <= 256 && !NoStep9() && !NoStep9Idx())) &&
        !(rows >= 32768 && tokens >= 4) &&
        std::getenv("HY4_NO_GEMV_DENSE") == nullptr &&
        !Hy4FileExists("/tmp/hy4-no-gemv-dense");
    if (use_gemv_dense &&
        (w.type == GgmlType::kQ8_0 || w.type == GgmlType::kQ4_K ||
         w.type == GgmlType::kQ6_K) &&
        hy4_gemv(static_cast<int>(w.type), w.data, x, out, rows, cols, tokens,
                 gemv_scratch_, nullptr) == 0) {
      return;
    }
    const bool trace_mm2 = Hy4FileExists("/tmp/hy4-trace-mm2");
    const bool small_f16 = Hy4FileExists("/tmp/hy4-f16-dense-small");
    const std::uint32_t mid_min_rows =
        Hy4FileExists("/tmp/hy4-no-f16-small")
            ? 1536u
            : (step5b_idx_prep_opt_ ? 128u : 512u);
    const bool f16_mid_batch =
        tokens >= 9 && tokens <= 128 && rows >= mid_min_rows &&
        !Hy4FileExists("/tmp/hy4-no-f16-dense-mid");
    const bool use_f16_dense =
        (f16_mid_batch ||
         ((tokens >= 64 || (small_f16 && tokens >= 2)) &&
          (std::getenv("HY4_F16_DENSE") != nullptr ||
           Hy4FileExists("/tmp/hy4-f16-dense") || small_f16))) &&
        std::getenv("HY4_NO_F16_DENSE") == nullptr;
    const auto mm2_start = std::chrono::steady_clock::now();
    if (use_f16_dense &&
        (w.type == GgmlType::kQ8_0 || w.type == GgmlType::kQ4_K ||
         w.type == GgmlType::kQ6_K) &&
        rows % 16 == 0 && cols % 256 == 0) {
      const void* x_in = x_f16 != nullptr ? x_f16 : static_cast<const void*>(x);
      const std::uint32_t io_mode = x_f16 != nullptr ? 1u : 0u;
      if (hy4_f16_dense(static_cast<int>(w.type), w.data, x_in, out, rows,
                        tokens, cols, 1, io_mode, nullptr) == 0) {
        if (trace_mm2) {
          Check(hipStreamSynchronize(nullptr), "mm2 trace sync");
          std::fprintf(stderr,
                       "[mm2] rows=%u tokens=%u cols=%u type=%d f16=1 ms=%.3f\n",
                       rows, tokens, cols, static_cast<int>(w.type),
                       std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - mm2_start)
                           .count());
        }
        return;
      }
    }
    const bool use_up16 =
        (tokens >= 9 || (x == nullptr && x_f16 != nullptr && tokens >= 1)) &&
        cols % 256 == 0 &&
        (w.type == GgmlType::kQ8_0 || w.type == GgmlType::kQ4_K ||
         w.type == GgmlType::kQ6_K) &&
        (x == nullptr || (std::getenv("HY4_NO_UP16_DENSE") == nullptr &&
                          !Hy4FileExists("/tmp/hy4-no-up16-dense")));
    if (use_up16) {
      const void* xf = x_f16;
      if (xf == nullptr) {
        const std::size_t bytes =
            static_cast<std::size_t>(tokens) * cols * sizeof(__half);
        if (bytes > dense_x_f16_cap_) {
          if (dense_x_f16_ != nullptr) {
            Check(hipFree(dense_x_f16_), "free dense f16");
          }
          Check(hipMalloc(&dense_x_f16_, bytes), "alloc dense f16");
          dense_x_f16_cap_ = bytes;
        }
        gufo::hip::LaunchFloatToFp16(
            x, dense_x_f16_, static_cast<std::size_t>(tokens) * cols, nullptr);
        xf = dense_x_f16_;
      }
      gufo::hip::LaunchBatchedQuantGEMMFp16(w.type, w.data, xf, out, tokens,
                                            rows, cols, nullptr);
      return;
    }
    if (trace_mm2) {
      std::fprintf(stderr,
                   "[mm2] rows=%u tokens=%u cols=%u type=%d f16=0\n", rows,
                   tokens, cols, static_cast<int>(w.type));
    }
    if (w.type == GgmlType::kQ8_0) {
      if (w8a8_enabled_ && tokens >= 64 && rows <= 16384 &&
          cols <= 16384) {
        const void* x_tiled = x_q8t;
        if (x_tiled == nullptr) {
          const std::size_t bytes = qrocm::Q8TiledBytes(tokens, cols);
          if (bytes > dense_x_q8t_cap_) {
            if (dense_x_q8t_ != nullptr) {
              Check(hipFree(dense_x_q8t_), "free tiled q8");
            }
            Check(hipMalloc(&dense_x_q8t_, bytes), "alloc tiled q8");
            dense_x_q8t_cap_ = bytes;
          }
          qrocm::QuantizeQ8Tiled(x, dense_x_q8t_, tokens, cols, nullptr);
          x_tiled = dense_x_q8t_;
        }
        if (qrocm::W8A8Gemm(w.data, x_tiled, out, tokens, rows, cols,
                            nullptr)) {
          return;
        }
      }
      if (qfn_mmq_q8_0_dense(w.data, x, out, static_cast<int>(rows),
                             static_cast<int>(tokens), static_cast<int>(cols),
                             nullptr) != 0) {
        throw std::runtime_error("q8 dense matmul");
      }
    } else if (w.type == GgmlType::kF32 && tokens >= 64 && rows <= 1024 &&
               hy4_attn_gemm_f32(x, static_cast<const float*>(w.data), out, tokens,
                                 rows, cols, rows >= 8,
                                 nullptr) != 0) {
      // Wide F32 projections (hc mixes, router) as one tiled GEMM.
    } else if (w.type == GgmlType::kF32 && step5b_f32_proj_fast_ &&
               tokens < 64 && rows <= 64 &&
               hy4_dense_matmul_f32_small(static_cast<const float*>(w.data), x,
                                          out, rows, tokens, cols) != 0) {
      // Small-row F32 projections (indexer.proj, hc mixes, small routers).
    } else if (hy4_dense_matmul_coalesced(w.data, TypeCode(w.type), x, out,
                                          rows, tokens, cols) != 0) {
      // Warp-per-row tiled kernel: reads each weight once for all T tokens.
    } else if (hy4_dense_matmul(w.data, TypeCode(w.type), x, out, rows, tokens,
                                cols) == 0) {
      std::fprintf(stderr,
                   "[hy4] dense matmul failed type=%s rows=%u tokens=%u cols=%u\n",
                   std::string(gufo::core::ToString(w.type)).c_str(), rows,
                   tokens, cols);
      throw std::runtime_error("dense matmul");
    }
  }

  const DeviceTensor& TargetHead() const {
    if (!draft_head_.empty() &&
        (std::getenv("HY4_Q8_OUTPUT_HEAD") != nullptr ||
         Hy4FileExists("/tmp/hy4-q8-output-head"))) {
      return draft_head_;
    }
    return output_;
  }

  void EnsureHeadTpScratch(std::uint32_t rows) {
    if (rows <= head_tp_cap_) return;
    if (head_argmax_idx_ != nullptr) {
      Check(hipFree(head_argmax_idx_), "free head argmax idx");
    }
    if (head_argmax_val_ != nullptr) {
      Check(hipFree(head_argmax_val_), "free head argmax val");
    }
    if (head_tp_buf_ != nullptr) {
      Check(hipFree(head_tp_buf_), "free head tp buf");
    }
    const std::size_t alloc_rows =
        std::max<std::uint32_t>(rows, kMaxBatchVerifyRows);
    Check(hipMalloc(&head_argmax_idx_, alloc_rows * sizeof(std::int32_t)),
          "alloc head argmax idx");
    Check(hipMalloc(&head_argmax_val_, alloc_rows * sizeof(float)),
          "alloc head argmax val");
    Check(hipMalloc(&head_tp_buf_, 8 * alloc_rows * sizeof(float)),
          "alloc head tp buf");
    head_tp_cap_ = static_cast<std::uint32_t>(alloc_rows);
  }

  void EnsureTreeScratch() {
    if (tree_meta_dev_ != nullptr) return;
    std::uint32_t n_idx = 0u;
    for (std::uint32_t il = 0u; il < run_layers_; ++il) {
      if (layers_[il].owns_indexer) ++n_idx;
    }
    tree_idx_layers_ = n_idx;
    const std::uint32_t idx_w = std::max<std::uint32_t>(1u, config_.indexer_head_dim);
    if (n_idx > 0u) {
      const std::size_t elems =
          static_cast<std::size_t>(n_idx) * kMaxTreeNodes * idx_w;
      tree_idx_iv_ = NewDevice<float>(elems);
      tree_idx_ig_ = NewDevice<float>(elems);
    }
    tree_meta_dev_ = NewDevice<Hy4IdxTreeMeta>(1);
    tree_q_pos_dev_ = NewDevice<std::int32_t>(kMaxTreeNodes);
    tree_anc_dev_ = NewDevice<std::uint64_t>(kMaxTreeNodes);
    tree_top2_idx1_ = NewDevice<std::int32_t>(kMaxTreeNodes);
    tree_top2_idx2_ = NewDevice<std::int32_t>(kMaxTreeNodes);
    tree_top2_val1_ = NewDevice<float>(kMaxTreeNodes);
    tree_top2_val2_ = NewDevice<float>(kMaxTreeNodes);
    Check(hipHostMalloc(&dfly_tree_pinned_,
                        (8u * kMaxTreeFrontier + kMaxTreeFrontier + 32u) *
                            sizeof(float)),
          "alloc dfly tree pinned");
    Check(hipHostMalloc(&dfly_prev_pinned_,
                        kMaxTreeFrontier * sizeof(std::int32_t)),
          "alloc dfly prev pinned");
  }

  void EnsureBatchDflyPinned() {
    if (dfly_batch_pinned_ != nullptr) return;
    Check(hipHostMalloc(&dfly_batch_pinned_, 128u * sizeof(float)),
          "alloc dfly batch pinned");
  }

  void EnsureDflyH2dScratch() {
    if (dfly_h2d_pinned_ == nullptr) {
      Check(hipHostMalloc(&dfly_h2d_pinned_, sizeof(DflyH2dPinned)),
            "alloc dfly h2d pinned");
    }
    if (dfly_spec_h_ptrs_dev_ == nullptr) {
      Check(hipMalloc(&dfly_spec_h_ptrs_dev_,
                      kDflyMaxSessions * sizeof(const float*)),
            "alloc dfly spec_h ptrs dev");
    }
    if (dfly_h2d_ev_ == nullptr) {
      Check(hipEventCreateWithFlags(&dfly_h2d_ev_, hipEventDisableTiming),
            "create dfly h2d ev");
    } else {
      Check(hipEventSynchronize(dfly_h2d_ev_), "sync dfly h2d ev");
    }
  }

  static bool Top2HostBetter(float av, std::int32_t ai, float bv,
                             std::int32_t bi) {
    if (bi < 0) return ai >= 0;
    if (ai < 0) return false;
    return av > bv || (av == bv && ai < bi);
  }

  static void Top2HostMerge(float& v1, std::int32_t& i1, float& v2,
                            std::int32_t& i2, float cv, std::int32_t ci) {
    if (ci < 0 || ci == i1) return;
    if (Top2HostBetter(cv, ci, v1, i1)) {
      v2 = v1;
      i2 = i1;
      v1 = cv;
      i1 = ci;
    } else if (ci != i2 && Top2HostBetter(cv, ci, v2, i2)) {
      v2 = cv;
      i2 = ci;
    }
  }

  void HeadTop2Rows(const DeviceTensor& head, const float* x,
                    float* logits_buf, std::uint32_t head_rows,
                    std::uint32_t rows, std::uint32_t hidden,
                    std::int32_t* out_idx1_host, float* out_val1_host,
                    std::int32_t* out_idx2_host, float* out_val2_host,
                    bool allow_tp_shard) {
    const bool tp_shard = allow_tp_shard && comm_ &&
                          comm_->world_size() == 2 && (head_rows % 2 == 0) &&
                          !Hy4FileExists("/tmp/hy4-no-tp-head");
    if (tp_shard) {
      EnsureHeadTpScratch(rows);
      const std::uint32_t local_rows = head_rows / 2u;
      const std::size_t row_bytes = RowBytes(head.type, hidden);
      DeviceTensor local = head;
      local.data = static_cast<char*>(head.data) +
                   static_cast<std::size_t>(rank_) * local_rows * row_bytes;
      local.rows = local_rows;
      if (hy4_head_top2(static_cast<int>(local.type), local.data, x, local_rows,
                        rows, hidden, nullptr, nullptr, nullptr, nullptr,
                        head_tp_buf_, rank_, nullptr) != 0) {
        throw std::runtime_error("hy4_head_top2 tp failed");
      }
      AllReduce(head_tp_buf_, 8u * rows, kArLogits);
      std::vector<float> tp(8u * rows, 0.0f);
      Check(hipMemcpy(tp.data(), head_tp_buf_, tp.size() * sizeof(float),
                      hipMemcpyDeviceToHost),
            "head top2 tp host");
      auto dec = [](float f, std::int32_t off) -> std::int32_t {
        return f >= 0.0f ? static_cast<std::int32_t>(f + 0.5f) + off : -1;
      };
      for (std::uint32_t t = 0u; t < rows; ++t) {
        float v1 = -std::numeric_limits<float>::infinity();
        float v2 = -std::numeric_limits<float>::infinity();
        std::int32_t i1 = -1;
        std::int32_t i2 = -1;
        Top2HostMerge(v1, i1, v2, i2, tp[0u * rows + t],
                      dec(tp[1u * rows + t], 0));
        Top2HostMerge(v1, i1, v2, i2, tp[2u * rows + t],
                      dec(tp[3u * rows + t], 0));
        Top2HostMerge(v1, i1, v2, i2, tp[4u * rows + t],
                      dec(tp[5u * rows + t], static_cast<std::int32_t>(local_rows)));
        Top2HostMerge(v1, i1, v2, i2, tp[6u * rows + t],
                      dec(tp[7u * rows + t], static_cast<std::int32_t>(local_rows)));
        out_idx1_host[t] = i1;
        out_val1_host[t] = v1;
        out_idx2_host[t] = i2;
        out_val2_host[t] = v2;
      }
      return;
    }
    EnsureTreeScratch();
    if (hy4_head_top2(static_cast<int>(head.type), head.data, x, head_rows,
                      rows, hidden, tree_top2_idx1_, tree_top2_val1_,
                      tree_top2_idx2_, tree_top2_val2_, nullptr, 0u,
                      nullptr) == 0) {
      Check(hipMemcpy(out_idx1_host, tree_top2_idx1_,
                      rows * sizeof(std::int32_t), hipMemcpyDeviceToHost),
            "top2 idx1");
      Check(hipMemcpy(out_val1_host, tree_top2_val1_, rows * sizeof(float),
                      hipMemcpyDeviceToHost),
            "top2 val1");
      Check(hipMemcpy(out_idx2_host, tree_top2_idx2_,
                      rows * sizeof(std::int32_t), hipMemcpyDeviceToHost),
            "top2 idx2");
      Check(hipMemcpy(out_val2_host, tree_top2_val2_, rows * sizeof(float),
                      hipMemcpyDeviceToHost),
            "top2 val2");
      return;
    }
    DenseMatmulN(head, x, logits_buf, head_rows, rows, hidden);
    std::vector<float> host_logits(static_cast<std::size_t>(rows) * head_rows);
    Check(hipMemcpy(host_logits.data(), logits_buf,
                    host_logits.size() * sizeof(float), hipMemcpyDeviceToHost),
          "top2 logits fallback");
    for (std::uint32_t t = 0u; t < rows; ++t) {
      float v1 = -std::numeric_limits<float>::infinity();
      float v2 = -std::numeric_limits<float>::infinity();
      std::int32_t i1 = -1;
      std::int32_t i2 = -1;
      const float* row = host_logits.data() + static_cast<std::size_t>(t) * head_rows;
      for (std::uint32_t r = 0u; r < head_rows; ++r) {
        Top2HostMerge(v1, i1, v2, i2, row[r], static_cast<std::int32_t>(r));
      }
      out_idx1_host[t] = i1;
      out_val1_host[t] = v1;
      out_idx2_host[t] = i2;
      out_val2_host[t] = v2;
    }
  }

  void HeadArgmaxRows(const DeviceTensor& head, const float* x,
                      float* logits_buf, std::uint32_t head_rows,
                      std::uint32_t rows, std::uint32_t hidden,
                      std::int32_t* out_idx_dev, bool allow_tp_shard) {
    const bool step6_head =
        allow_tp_shard && !NoStep6() &&
        std::getenv("HY4_NO_HEAD_ARGMAX_WMMA") == nullptr &&
        !Hy4FileExists("/tmp/hy4-no-head-argmax-wmma") &&
        !Hy4FileExists("/tmp/hy4-dfly-dump") && rows >= 1u &&
        rows <= kMaxBatchVerifyRows &&
        !(rows == 1u && Hy4FileExists("/tmp/hy4-no-head-argmax-t1"));
    const bool tp_shard = allow_tp_shard && comm_ &&
                          comm_->world_size() == 2 && (head_rows % 2 == 0) &&
                          !Hy4FileExists("/tmp/hy4-no-tp-head");
    if (tp_shard) {
      EnsureHeadTpScratch(rows);
      const std::uint32_t local_rows = head_rows / 2;
      const std::size_t row_bytes = RowBytes(head.type, hidden);
      DeviceTensor local = head;
      local.data = static_cast<char*>(head.data) +
                   static_cast<std::size_t>(rank_) * local_rows * row_bytes;
      local.rows = local_rows;
      if (step6_head &&
          hy4_head_argmax(static_cast<int>(local.type), local.data, x,
                          local_rows, rows, hidden, nullptr, head_tp_buf_,
                          rank_, nullptr) == 0) {
        AllReduce(head_tp_buf_, 4 * rows, kArLogits);
        CheckKernel(hy4_argmax_pick_tp2(head_tp_buf_, rows, local_rows,
                                        out_idx_dev),
                    "tp head argmax pick");
        return;
      }
      DenseMatmulN(local, x, logits_buf, local_rows, rows, hidden);
      CheckKernel(hy4_argmax_rows_val(logits_buf, rows, local_rows,
                                      head_argmax_idx_, head_argmax_val_),
                  "tp head argmax val");
      CheckKernel(hy4_argmax_stage_tp2(head_argmax_idx_, head_argmax_val_,
                                       head_tp_buf_, rows, rank_),
                  "tp head argmax stage");
      AllReduce(head_tp_buf_, 4 * rows, kArLogits);
      CheckKernel(hy4_argmax_pick_tp2(head_tp_buf_, rows, local_rows,
                                      out_idx_dev),
                  "tp head argmax pick");
      return;
    }
    if (step6_head &&
        hy4_head_argmax(static_cast<int>(head.type), head.data, x, head_rows,
                        rows, hidden, out_idx_dev, nullptr, 0u, nullptr) == 0) {
      return;
    }
    DenseMatmulN(head, x, logits_buf, head_rows, rows, hidden);
    CheckKernel(hy4_argmax_rows(logits_buf, rows, head_rows, out_idx_dev),
                "head argmax");
  }

  void OutputHead(const float* state) {
    const DeviceTensor& head = TargetHead();
    const std::uint32_t hc = config_.hc_mult;
    const std::uint32_t hidden = config_.hidden_size;
    CheckKernel(hy4_rms_norm(state, nullptr, flat_norm_, 1, hc * hidden,
                             config_.rms_eps),
                "hc head norm");
    DenseMatvec(output_hc_fn_, flat_norm_, hc_mixes_, hc, hc * hidden);
    CheckKernel(hy4_hc_head_gate(hc_mixes_, output_hc_scale_value_,
                                 output_hc_base_.as<float>(), hc,
                                 config_.hc_eps, hc_pre_),
                "hc head gate");
    CheckKernel(hy4_hc_reduce(state, hc_pre_, hc, hidden, final_),
                "hc head reduce");
    CheckKernel(hy4_rms_norm(final_, output_norm_.as<float>(), final_norm_, 1,
                             hidden, config_.rms_eps),
                "output norm");
    if (layer_probes_) {
      const std::uint32_t probe = static_cast<std::uint32_t>(run_layers_) * kNanProbes;
      CheckKernel(hy4_check_finite(final_norm_, hidden, nan_flags_ + probe),
                  "nan probe final norm");
      std::uint32_t bad = 0;
      Check(hipMemcpy(&bad, nan_flags_ + probe, sizeof(bad),
                      hipMemcpyDeviceToHost),
            "nan final norm copy");
      if (bad != 0) {
        std::fprintf(stderr, "[nan] final norm non-finite\n");
        ReportArProbes("decode");
        bad = 0;
        Check(hipMemcpy(nan_flags_ + probe, &bad, sizeof(bad),
                        hipMemcpyHostToDevice),
              "nan probe reset");
      }
    }
    const std::uint32_t world =
        comm_ && comm_->world_size() > 1 ? comm_->world_size() : 1;
    if (world > 1 && config_.vocab_size % world == 0) {
      // The output head is the largest single weight read per decode token.
      // Split its rows across TP ranks, then exchange the two partial vocab
      // halves. Each rank still ends with the complete logits vector, but
      // reads half the 120k x 3072 table.
      const std::uint32_t local_rows = config_.vocab_size / world;
      const std::size_t row_bytes = RowBytes(head.type, hidden);
      Check(hipMemsetAsync(logits_, 0,
                           static_cast<std::size_t>(config_.vocab_size) *
                               sizeof(float),
                           nullptr),
            "output logits clear");
      DeviceTensor local = head;
      local.data = static_cast<char*>(head.data) +
                   static_cast<std::size_t>(rank_) * local_rows * row_bytes;
      local.rows = local_rows;
      DenseMatvec(
          local, final_norm_,
          logits_ + static_cast<std::size_t>(rank_) * local_rows, local_rows,
          hidden);
      AllReduce(logits_, config_.vocab_size, kArLogits);
    } else if (head.type == GgmlType::kQ8_0) {
      DenseMatvec(head, final_norm_, logits_, config_.vocab_size, hidden);
    } else {
      if (hy4_dense_matvec_coalesced(head.data, TypeCode(head.type),
                                     final_norm_, logits_,
                                     config_.vocab_size, hidden) == 0) {
        CheckKernel(hy4_dense_matvec(head.data, TypeCode(head.type),
                                     final_norm_, logits_,
                                     config_.vocab_size, hidden),
                    "output matvec");
      }
    }
    if (layer_probes_) {
      const std::uint32_t probe =
          static_cast<std::uint32_t>(run_layers_) * kNanProbes + 1;
      CheckKernel(hy4_check_finite(logits_, config_.vocab_size,
                                   nan_flags_ + probe),
                  "nan probe logits");
      std::uint32_t bad = 0;
      Check(hipMemcpy(&bad, nan_flags_ + probe, sizeof(bad),
                      hipMemcpyDeviceToHost),
            "nan logits copy");
      if (bad != 0) {
        std::fprintf(stderr, "[nan] output logits non-finite\n");
        ReportArProbes("decode");
        bad = 0;
        Check(hipMemcpy(nan_flags_ + probe, &bad, sizeof(bad),
                        hipMemcpyHostToDevice),
              "nan probe reset");
      }
    }
    Check(hipDeviceSynchronize(), "sync logits");
    DebugStream("after-output-head");
  }

  // Same draft step but with the trunk state supplied by the caller, so the
  // MTP block can be checked against llama.cpp's graph on identical inputs.
  int MtpPredictFrom(const float* h_host, int token, std::uint32_t pos) {
    if (self_h_ == nullptr) {
      self_h_ = NewDevice<float>(config_.hidden_size);
    }
    Check(hipMemcpy(self_h_, h_host,
                    static_cast<std::size_t>(config_.hidden_size) * sizeof(float),
                    hipMemcpyHostToDevice),
          "mtp h upload");
    return MtpPredictNextImpl(token, pos, self_h_);
  }

  // One MTP draft step. `final_` holds the trunk hidden state of the last
  // consumed token; `token` is the token at `pos`. Predicts the token after it.
  int MtpPredictNext(int token, std::uint32_t pos) {
    return MtpPredictNextImpl(token, pos, final_norm_);
  }

  int MtpPredictNextImpl(int token, std::uint32_t pos, const float* h_state,
                         bool want_host_logits = true) {
    if (layers_.size() <= config_.num_layers || mtp_e_ == nullptr) return -1;
    const DeviceLayer& d = layers_[config_.num_layers];
    const std::uint32_t hidden = config_.hidden_size;
    CheckKernel(hy4_embedding(token_embd_.data, TypeCode(token_embd_.type),
                              token, config_.vocab_size, hidden, 1, mtp_e_),
                "mtp embed");
    CheckKernel(hy4_rms_norm(mtp_e_, d.nextn_enorm.as<float>(), mtp_en_, 1,
                             hidden, config_.rms_eps),
                "mtp enorm");
    // llama.cpp's graph_mtp feeds hnorm the state *after* output_norm
    // (t_h_nextn), not the raw hc-reduced hidden.
    CheckKernel(hy4_rms_norm(h_state, d.nextn_hnorm.as<float>(), mtp_hn_, 1,
                             hidden, config_.rms_eps),
                "mtp hnorm");
    const bool hidden_first = std::getenv("HY4_MTP_HF") != nullptr;
    const float* first = hidden_first ? mtp_hn_ : mtp_en_;
    const float* second = hidden_first ? mtp_en_ : mtp_hn_;
    Check(hipMemcpyAsync(mtp_cat_, first,
                         static_cast<std::size_t>(hidden) * sizeof(float),
                         hipMemcpyDeviceToDevice, nullptr),
          "mtp cat first");
    Check(hipMemcpyAsync(mtp_cat_ + hidden, second,
                         static_cast<std::size_t>(hidden) * sizeof(float),
                         hipMemcpyDeviceToDevice, nullptr),
          "mtp cat second");
    if (std::getenv("HY4_MTP_NOEHP") != nullptr) {
      Check(hipMemcpyAsync(cur_, mtp_hn_,
                           static_cast<std::size_t>(hidden) * sizeof(float),
                           hipMemcpyDeviceToDevice, nullptr),
            "mtp skip eh");
    } else {
      DenseMatvec(d.nextn_eh_proj, mtp_cat_, cur_, hidden, 2 * hidden);
    }
    CheckKernel(hy4_rms_norm(cur_, d.attn_norm.as<float>(), norm_, 1, hidden,
                             config_.rms_eps),
                "mtp attn norm");
    if (std::getenv("HY4_MTP_NOATTN") == nullptr) {
      Attention(d, config_.num_layers, pos, draft_kv_);
      CheckKernel(hy4_add_rows(cur_, attn_out_, hidden), "mtp attn residual");
    }
    if (std::getenv("HY4_MTP_DEBUG") != nullptr) {
      auto rms = [&](const float* p, std::uint32_t n) {
        std::vector<float> h(n);
        Check(hipMemcpy(h.data(), p, n * sizeof(float), hipMemcpyDeviceToHost),
              "mtp dbg");
        double sq = 0;
        for (float v : h) sq += static_cast<double>(v) * v;
        return std::sqrt(sq / n);
      };
      std::fprintf(stderr,
                   "[mtp] rms cur=%.3f attn_out=%.3f ffn_out=%s\n",
                   rms(cur_, hidden), rms(attn_out_, hidden), "-");
    }
    CheckKernel(hy4_rms_norm(cur_, d.ffn_norm.as<float>(), norm_, 1, hidden,
                             config_.rms_eps),
                "mtp ffn norm");
    if (std::getenv("HY4_MTP_NOFFN") == nullptr) {
      if (d.dense_ffn) {
        DenseFfn(d, config_.num_layers);
      } else if (d.gate_exps.type == GgmlType::kBF16) {
        MoeBf16(d, config_.num_layers);
      } else {
        MoE(d, config_.num_layers);
      }
      CheckKernel(hy4_rms_norm(ffn_out_, d.ffn_post_norm.as<float>(), ffn_out_,
                               1, hidden, config_.rms_eps),
                  "mtp ffn post norm");
      CheckKernel(hy4_add_rows(cur_, ffn_out_, hidden), "mtp ffn residual");
    }
    if (std::getenv("HY4_MTP_DEBUG") != nullptr) {
      std::vector<float> h(hidden);
      Check(hipMemcpy(h.data(), cur_, hidden * sizeof(float),
                      hipMemcpyDeviceToHost),
            "mtp dbg2");
      double sq = 0;
      for (float v : h) sq += static_cast<double>(v) * v;
      std::fprintf(stderr, "[mtp] rms cur_after_ffn=%.3f\n",
                   std::sqrt(sq / hidden));
    }
    CheckKernel(hy4_rms_norm(cur_, d.nextn_shared_head_norm.as<float>(),
                             final_norm_, 1, hidden, config_.rms_eps),
                "mtp head norm");
    if (std::getenv("HY4_MTP_DEBUG") != nullptr) {
      std::vector<float> hn(hidden);
      Check(hipMemcpy(hn.data(), final_norm_, hidden * sizeof(float),
                      hipMemcpyDeviceToHost),
            "mtp head hidden");
      double sq = 0;
      for (float v : hn) sq += static_cast<double>(v) * v;
      std::fprintf(stderr, "[mtp] head hidden rms=%.4f\n",
                   std::sqrt(sq / hidden));
    }
    const DeviceTensor& draft_head =
        draft_head_.empty() ? output_ : draft_head_;
    DenseMatvec(draft_head, final_norm_, logits_, config_.vocab_size, hidden);
    const bool copy_logits =
        want_host_logits || std::getenv("HY4_MTP_DEBUG") != nullptr;
    std::vector<float> host;
    std::size_t best = 0;
    if (copy_logits) {
      host.resize(config_.vocab_size);
      Check(hipMemcpy(host.data(), logits_,
                      host.size() * sizeof(float), hipMemcpyDeviceToHost),
            "mtp logits");
      mtp_logits_ = host;
      for (std::size_t i = 1; i < host.size(); ++i) {
        if (host[i] > host[best]) best = i;
      }
    } else {
      if (step_argmax_ == nullptr) {
        step_argmax_ = NewDevice<std::int32_t>(1);
      }
      CheckKernel(hy4_argmax_rows(logits_, 1, config_.vocab_size,
                                  step_argmax_),
                  "mtp argmax");
      std::int32_t best32 = 0;
      Check(hipMemcpy(&best32, step_argmax_, sizeof(best32),
                      hipMemcpyDeviceToHost),
            "mtp argmax host");
      best = static_cast<std::size_t>(best32);
    }
    if (std::getenv("HY4_MTP_DEBUG") != nullptr) {
      double sum = 0.0, sq = 0.0;
      for (float v : host) {
        sum += v;
        sq += static_cast<double>(v) * v;
      }
      std::fprintf(stderr,
                   "[mtp] pos=%u token=%d top=%zu %.3f mean=%.3f rms=%.3f\n",
                   pos, token, best, host[best], sum / host.size(),
                   std::sqrt(sq / host.size()));
    }
    return static_cast<int>(best);
  }

  // DFly2 block draft: one 8-slot pass over 5 MLA layers, attending to the
  // target's dense KV rows at five sparse layers.  Only positions that fit in
  // kDflyMaxKeys take this path; longer contexts keep the single-layer MTP.
  // One MoE drafter layer over `n` rows: sigmoid router with the bias used for
  // selection only, renormalized weights times the training scale, three
  // experts through the fused gate/up rows, a shared SwiGLU expert, and the
  // sandwich norm the published DFly2-B6 applies to the sum.
  void DflyMoeRows(const DflyLayer& l, const float* x, float* out,
                   std::uint32_t n) {
    constexpr std::uint32_t hidden = 3072;
    const std::uint32_t latent = l.moe_latent;
    const std::uint32_t ff = l.moe_ff;
    const std::uint32_t experts = l.moe_experts;
    const std::uint32_t used = l.moe_used;
    if (n == 0 || n > kDflyBatchRows || experts == 0 || used == 0) return;
    DenseMatmulN(l.moe_router, x, dfly_moe_logits_, experts, n, hidden);
    std::vector<float> logits(static_cast<std::size_t>(n) * experts);
    Check(hipMemcpy(logits.data(), dfly_moe_logits_,
                    logits.size() * sizeof(float), hipMemcpyDeviceToHost),
          "dfly moe router");
    std::vector<float> bias(experts);
    Check(hipMemcpy(bias.data(), l.moe_bias.as<float>(),
                    experts * sizeof(float), hipMemcpyDeviceToHost),
          "dfly moe bias");
    std::vector<std::int32_t> sel(static_cast<std::size_t>(n) * used);
    std::vector<float> wts(static_cast<std::size_t>(n) * used);
    std::vector<float> prob(experts);
    std::vector<float> choice(experts);
    for (std::uint32_t r = 0; r < n; ++r) {
      const float* row = logits.data() + static_cast<std::size_t>(r) * experts;
      for (std::uint32_t e = 0; e < experts; ++e) {
        prob[e] = 1.0F / (1.0F + std::exp(-row[e]));
        choice[e] = prob[e] + bias[e];
      }
      float sum = 0.0F;
      for (std::uint32_t u = 0; u < used; ++u) {
        std::uint32_t best = 0;
        for (std::uint32_t e = 1; e < experts; ++e)
          if (choice[e] > choice[best]) best = e;
        sel[static_cast<std::size_t>(r) * used + u] =
            static_cast<std::int32_t>(best);
        wts[static_cast<std::size_t>(r) * used + u] = prob[best];
        sum += prob[best];
        choice[best] = -std::numeric_limits<float>::infinity();
      }
      const float denom = std::max(sum, 6.103515625e-5F);
      for (std::uint32_t u = 0; u < used; ++u)
        wts[static_cast<std::size_t>(r) * used + u] =
            wts[static_cast<std::size_t>(r) * used + u] / denom * l.moe_scale;
    }
    Check(hipMemcpy(dfly_moe_wts_, wts.data(), wts.size() * sizeof(float),
                    hipMemcpyHostToDevice),
          "dfly moe weights");
    DenseMatmulN(l.moe_routed_down, x, dfly_moe_routed_, latent, n, hidden);
    const auto* gate_up = static_cast<const DflyQ8Block*>(l.moe_gate_up.data);
    const auto* down = static_cast<const DflyQ8Block*>(l.moe_down.data);
    const std::size_t gate_blocks = std::size_t(2 * ff) * latent / 32;
    const std::size_t up_offset = std::size_t(ff) * latent / 32;
    const std::size_t down_blocks = std::size_t(latent) * ff / 32;
    // The fused tensor stores two halves along its output rows; which half is
    // the gate is a property of the checkpoint's export. /tmp/hy4-dfly-moe-up-first
    // reads the up half first, for checkpoints exported the other way round.
    const DflyQ8Block* first = gate_up;
    const DflyQ8Block* second = gate_up + up_offset;
    if (Hy4FileExists("/tmp/hy4-dfly-moe-up-first")) std::swap(first, second);
    // Gather the routed rows and run every assignment in one launch: the
    // per-assignment launches cost more than the math here.
    const std::uint32_t assignments = n * used;
    std::vector<std::uint32_t> src_rows(assignments);
    std::vector<std::int32_t> expert_idx(assignments);
    for (std::uint32_t a = 0; a < assignments; ++a) {
      src_rows[a] = a / used;
      expert_idx[a] = sel[a];
      Check(hipMemcpyAsync(dfly_moe_gather_ + static_cast<std::size_t>(a) * latent,
                           dfly_moe_routed_ +
                               static_cast<std::size_t>(src_rows[a]) * latent,
                           static_cast<std::size_t>(latent) * sizeof(float),
                           hipMemcpyDeviceToDevice, nullptr),
            "dfly moe gather");
    }
    Check(hipMemcpy(dfly_moe_src_, src_rows.data(),
                    assignments * sizeof(std::uint32_t), hipMemcpyHostToDevice),
          "dfly moe src");
    Check(hipMemcpy(dfly_moe_expert_, expert_idx.data(),
                    assignments * sizeof(std::int32_t), hipMemcpyHostToDevice),
          "dfly moe expert");
    if (hy4_moe_grouped_q8_gemv(first, dfly_moe_gather_, dfly_moe_src_,
                                dfly_moe_expert_, dfly_moe_gate2_,
                                assignments, ff, latent, gate_blocks) == 0 ||
        hy4_moe_grouped_q8_gemv(second, dfly_moe_gather_, dfly_moe_src_,
                                dfly_moe_expert_, dfly_moe_up2_, assignments,
                                ff, latent, gate_blocks) == 0)
      throw std::runtime_error("dfly moe gate/up failed");
    CheckKernel(hy4_swiglu_clamp(dfly_moe_gate2_, dfly_moe_up2_,
                                 dfly_moe_mid_,
                                 static_cast<std::uint64_t>(assignments) * ff,
                                 std::numeric_limits<float>::infinity()),
                "dfly moe swiglu");
    CheckKernel(hy4_swiglu_clamp(dfly_moe_gate_, dfly_moe_up_, dfly_moe_mid_,
                                 static_cast<std::uint64_t>(n) * used * ff,
                                 std::numeric_limits<float>::infinity()),
                "dfly moe swiglu");
    if (hy4_moe_grouped_q8_gemv(down, dfly_moe_mid_, dfly_moe_src_,
                                dfly_moe_expert_, dfly_moe_down_, assignments,
                                latent, ff, down_blocks) == 0)
      throw std::runtime_error("dfly moe down failed");
    CheckKernel(hy4_moe_weighted_sum(dfly_moe_down_, dfly_moe_wts_,
                                     dfly_moe_sum_, n, used, latent),
                "dfly moe weighted sum");
    DenseMatmulN(l.moe_routed_up, dfly_moe_sum_, dfly_moe_routed_up_, hidden, n,
                 latent);
    DenseMatmulN(l.moe_shared_gate, x, dfly_moe_shared_gate_, ff, n, hidden);
    DenseMatmulN(l.moe_shared_up, x, dfly_moe_shared_up_, ff, n, hidden);
    CheckKernel(hy4_swiglu_clamp(
                    dfly_moe_shared_gate_, dfly_moe_shared_up_,
                    dfly_moe_shared_mid_, static_cast<std::uint64_t>(n) * ff,
                    std::numeric_limits<float>::infinity()),
                "dfly moe shared swiglu");
    DenseMatmulN(l.moe_shared_down, dfly_moe_shared_mid_,
                 dfly_moe_shared_out_, hidden, n, ff);
    CheckKernel(hy4_add_rows(dfly_moe_routed_up_, dfly_moe_shared_out_,
                             static_cast<std::uint64_t>(n) * hidden),
                "dfly moe shared add");
    CheckKernel(hy4_rms_norm(dfly_moe_routed_up_,
                             l.moe_combine_norm.as<float>(), out, n, hidden,
                             config_.rms_eps),
                "dfly moe combine norm");
  }

  // The attentive correction's read of the context for one slot: an MLA
  // attention queried from [norm(h); norm(e_prev)] against the context rows
  // the draft layer gathered, projected back and added to the hidden.
  void DflyCorrRow(const DflyLayer& l, const float* inputs,
                   const float* block_inputs, std::uint32_t pos,
                   std::uint32_t pos0, std::uint32_t block_slots,
                   std::uint32_t n_sel, float base, float* delta) {
    constexpr std::uint32_t hidden = 3072, heads = 32, nope = 192, rot = 64,
                           kv_lora = 512, latent = 576, q_lora = 1024;
    if (n_sel == 0) return;
    const float scale = 1.0F / std::sqrt(static_cast<float>(256));
    const bool cpu_block = Hy4FileExists("/tmp/hy4-dfly-cpu-block");
    DenseMatmulN(dfly_corr_q_in_, inputs, dfly_qr_, q_lora, 1, 2 * hidden);
    CheckKernel(hy4_rms_norm(dfly_qr_, dfly_corr_q_norm_.as<float>(), dfly_qr_,
                             1, q_lora, config_.rms_eps),
                "dfly corr q norm");
    DenseMatmulN(dfly_corr_q_b_, dfly_qr_, dfly_q_, heads * 256, 1, q_lora);
    CheckKernel(hy4_rope_tail_tokens(dfly_q_, 1, heads, 256, rot, pos, base),
                "dfly corr q rope");
    CheckKernel(hy4_split_q(dfly_q_, dfly_q_nope_, dfly_q_pe_, 1, heads, 256,
                            nope, rot),
                "dfly corr split q");
    CheckKernel(hy4_absorb_q(dfly_q_nope_, dfly_q_pe_, dfly_corr_wk_b_.data, 1,
                             heads, nope, kv_lora, rot, dfly_qfull_),
                "dfly corr absorb q");
    CheckKernel(hy4_mla_attention_cells_f16_buf(
                    dfly_qfull_, dfly_keys_, l.sinks.as<float>(), 1, n_sel,
                    dfly_cells_, heads, latent, kv_lora, scale, dfly_att_,
                    dfly_scores_),
                "dfly corr attn");
    {
      std::FILE* f = std::fopen("/tmp/hy4-dfly-dump", "r");
      if (f != nullptr) {
        std::fclose(f);
        DumpBuffer("/tmp/dfly.att_ctx", dfly_att_,
                   static_cast<std::size_t>(heads) * kv_lora);
      }
    }
    if (block_slots > 0 && !cpu_block) {
      // All-GPU block read: kv_in/rms/rope for every slot's own [h;e] row,
      // then one launch computes the sink+rel-bias softmax and the tanh gate
      // and adds the gated block value to the context read in dfly_att_.
      for (std::uint32_t j = 0; j < block_slots; ++j) {
        float* key = dfly_corr_blk_ + static_cast<std::size_t>(j) * latent;
        DenseMatmulN(dfly_corr_kv_in_,
                     block_inputs + static_cast<std::size_t>(j) * 2 * hidden,
                     key, latent, 1, 2 * hidden);
        CheckKernel(hy4_rms_norm(key, dfly_corr_kv_norm_.as<float>(), key, 1,
                                 kv_lora, config_.rms_eps),
                    "dfly corr block kv norm");
        CheckKernel(hy4_rope_tail_tokens(key, 1, 1, latent, rot, pos0 + j,
                                         base),
                    "dfly corr block rope");
      }
      if (hy4_dfly_corr_block(
              dfly_qfull_, dfly_corr_blk_, dfly_att_,
              static_cast<const float*>(dfly_corr_block_sink_.data),
              static_cast<const float*>(dfly_corr_block_rel_bias_.data),
              static_cast<const float*>(dfly_corr_block_gate_.data),
              static_cast<const float*>(dfly_corr_block_gate_bias_.data),
              inputs, block_slots, heads, latent, kv_lora, 2 * hidden,
              scale) == 0) {
        throw std::runtime_error("dfly corr block kernel failed");
      }
    } else if (block_slots > 0) {
      // Gated block read: the slot's own block keys, projected through kv_in
      // from each slot's [h;e], rope'd at its slot position, with their own
      // softmax (sink + relative bias) and a per-head tanh gate.
      std::vector<float> key(static_cast<std::size_t>(block_slots) * latent);
      std::vector<float> qabs(static_cast<std::size_t>(heads) * latent);
      for (std::uint32_t j = 0; j < block_slots; ++j) {
        DenseMatmulN(dfly_corr_kv_in_,
                     block_inputs + static_cast<std::size_t>(j) * 2 * hidden,
                     dfly_corr_blk_, latent, 1, 2 * hidden);
        CheckKernel(hy4_rms_norm(dfly_corr_blk_,
                                 dfly_corr_kv_norm_.as<float>(),
                                 dfly_corr_blk_, 1, kv_lora, config_.rms_eps),
                    "dfly corr block kv norm");
        CheckKernel(hy4_rope_tail_tokens(dfly_corr_blk_, 1, 1, latent, rot,
                                         pos0 + j, base),
                    "dfly corr block rope");
        Check(hipMemcpy(key.data() + static_cast<std::size_t>(j) * latent,
                        dfly_corr_blk_,
                        static_cast<std::size_t>(latent) * sizeof(float),
                        hipMemcpyDeviceToHost),
              "dfly corr block key");
      }
      Check(hipMemcpy(qabs.data(), dfly_qfull_,
                      qabs.size() * sizeof(float), hipMemcpyDeviceToHost),
            "dfly corr block q");
      std::vector<float> sink(heads), gate_bias(heads * 16), rel(heads * 16),
          gate_w(static_cast<std::size_t>(heads) * 2 * hidden);
      Check(hipMemcpy(sink.data(), dfly_corr_block_sink_.data,
                      heads * sizeof(float), hipMemcpyDeviceToHost),
            "dfly corr block sink");
      Check(hipMemcpy(gate_bias.data(), dfly_corr_block_gate_bias_.data,
                      gate_bias.size() * sizeof(float), hipMemcpyDeviceToHost),
            "dfly corr block gate bias");
      Check(hipMemcpy(rel.data(), dfly_corr_block_rel_bias_.data,
                      rel.size() * sizeof(float), hipMemcpyDeviceToHost),
            "dfly corr block rel bias");
      Check(hipMemcpy(gate_w.data(), dfly_corr_block_gate_.data,
                      gate_w.size() * sizeof(float), hipMemcpyDeviceToHost),
            "dfly corr block gate");
      std::vector<float> gate(2 * hidden);
      Check(hipMemcpy(gate.data(), inputs, gate.size() * sizeof(float),
                      hipMemcpyDeviceToHost),
            "dfly corr block inputs");
      std::vector<float> blk(static_cast<std::size_t>(heads) * kv_lora, 0.0F);
      std::vector<float> score(16);
      for (std::uint32_t h = 0; h < heads; ++h) {
        // The sink is a logit of its own; the scores carry the attention's
        // scaling, as the reference's block read computes them.
        const float best = sink[h];
        for (std::uint32_t j = 0; j < block_slots; ++j) {
          const float* k = key.data() + static_cast<std::size_t>(j) * latent;
          const float* qh = qabs.data() + static_cast<std::size_t>(h) * latent;
          float dot = 0.0F;
          for (std::uint32_t d = 0; d < latent; ++d) dot += qh[d] * k[d];
          // Slot distance k - j, as the reference's relative table.
          score[j] = dot * scale + rel[h * 16 + (block_slots - 1 - j)];
        }
        float mx = best;
        for (std::uint32_t j = 0; j < block_slots; ++j)
          mx = std::max(mx, score[j]);
        float sum = std::exp(best - mx);
        for (std::uint32_t j = 0; j < block_slots; ++j) {
          score[j] = std::exp(score[j] - mx);
          sum += score[j];
        }
        for (std::uint32_t j = 0; j < block_slots; ++j) {
          const float w = score[j] / sum;
          const float* k = key.data() + static_cast<std::size_t>(j) * latent;
          for (std::uint32_t d = 0; d < kv_lora; ++d)
            blk[static_cast<std::size_t>(h) * kv_lora + d] += w * k[d];
        }
        float a = 0.0F;
        for (std::uint32_t d = 0; d < gate.size(); ++d)
          a += gate_w[static_cast<std::size_t>(h) * gate.size() + d] * gate[d];
        const float g = std::tanh(a + gate_bias[h * 16 + (block_slots - 1)]);
        for (std::uint32_t d = 0; d < kv_lora; ++d)
          blk[static_cast<std::size_t>(h) * kv_lora + d] *= g;
      }
      Check(hipMemcpy(dfly_corr_block_out_, blk.data(),
                      blk.size() * sizeof(float), hipMemcpyHostToDevice),
            "dfly corr block out");
      CheckKernel(hy4_add_rows(dfly_att_, dfly_corr_block_out_,
                               static_cast<std::uint64_t>(heads) * kv_lora),
                  "dfly corr block add");
    }
    {
      std::FILE* f = std::fopen("/tmp/hy4-dfly-dump", "r");
      if (f != nullptr) {
        std::fclose(f);
        DumpBuffer("/tmp/dfly.att_all", dfly_att_,
                   static_cast<std::size_t>(heads) * kv_lora);
      }
    }
    CheckKernel(hy4_apply_wv(dfly_att_, dfly_corr_wv_b_.data, 1, heads,
                             kv_lora, 256, dfly_attv_),
                "dfly corr wv");
    {
      std::FILE* f = std::fopen("/tmp/hy4-dfly-dump", "r");
      if (f != nullptr) {
        std::fclose(f);
        DumpBuffer("/tmp/dfly.attv", dfly_attv_,
                   static_cast<std::size_t>(heads) * 256);
      }
    }
    DenseMatmulN(dfly_corr_o_, dfly_attv_, dfly_y_, hidden, 1, heads * 256);
    if (std::FILE* f = std::fopen("/tmp/hy4-dfly-dump", "r")) {
      std::fclose(f);
      DumpBuffer("/tmp/dfly.corr_ctx", dfly_y_, hidden);
    }
    CheckKernel(hy4_add_rows(delta, dfly_y_, hidden), "dfly corr add");
  }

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
                     std::uint32_t corr_kv_layer, float base) {
    const std::uint32_t na = static_cast<std::uint32_t>(active.size());
    if (na == 0 || slot == 0) return;
    constexpr std::uint32_t hidden = 3072, heads = 32, nope = 192, rot = 64,
                           kv_lora = 512, latent = 576, q_lora = 1024;
    const float scale = 1.0F / std::sqrt(static_cast<float>(256));
    DenseMatmulN(dfly_corr_q_in_, cat_batch, dfly_qr_, q_lora, na,
                 2 * hidden);
    CheckKernel(hy4_rms_norm(dfly_qr_, dfly_corr_q_norm_.as<float>(),
                             dfly_qr_, na, q_lora, config_.rms_eps),
                "dfly batch corr q norm");
    DenseMatmulN(dfly_corr_q_b_, dfly_qr_, dfly_q_, heads * 256, na, q_lora);
    for (std::uint32_t j = 0; j < na; ++j) {
      CheckKernel(hy4_rope_tail_tokens(
                      dfly_q_ + static_cast<std::size_t>(j) * heads * 256, 1,
                      heads, 256, rot, sel_pos[active[j]] + slot, base),
                  "dfly batch corr q rope");
    }
    CheckKernel(hy4_split_q(dfly_q_, dfly_q_nope_, dfly_q_pe_, na, heads, 256,
                            nope, rot),
                "dfly batch corr split q");
    CheckKernel(hy4_absorb_q(dfly_q_nope_, dfly_q_pe_, dfly_corr_wk_b_.data,
                             na, heads, nope, kv_lora, rot, dfly_qfull_),
                "dfly batch corr absorb q");

    for (std::uint32_t j = 0; j < na; ++j) {
      const std::uint32_t s = active[j];
      const std::uint32_t n_sel = sel_n[s];
      float* att = dfly_att_ + static_cast<std::size_t>(j) * heads * kv_lora;
      if (n_sel == 0) {
        Check(hipMemsetAsync(att, 0, heads * kv_lora * sizeof(float)),
              "dfly batch corr att clear");
        continue;
      }
      const std::int32_t* sel = sel_ptr[s];
      CheckKernel(hy4_dfly_cells(sel, n_sel, 1, dfly_cells_, n_sel + 1),
                  "dfly batch corr cells");
      if (sel != nullptr) {
        CheckKernel(hy4_dfly_gather_half(
                        states[s]->kv_cache[corr_kv_layer], sel, n_sel, latent,
                        context_, dfly_keys_),
                    "dfly batch corr keys");
      } else {
        Check(hipMemcpy(dfly_keys_, states[s]->kv_cache[corr_kv_layer],
                        static_cast<std::size_t>(n_sel) * latent *
                            sizeof(__half),
                        hipMemcpyDeviceToDevice),
              "dfly batch corr keys");
      }
      CheckKernel(hy4_mla_attention_cells_f16_buf(
                      dfly_qfull_ + static_cast<std::size_t>(j) * heads *
                                        latent,
                      dfly_keys_, l.sinks.as<float>(), 1, n_sel, dfly_cells_,
                      heads, latent, kv_lora, scale, att, dfly_scores_),
                  "dfly batch corr context");
    }

    // Block keys: one projection over all sessions and their prefix rows.
    for (std::uint32_t j = 0; j < na; ++j) {
      const std::uint32_t s = active[j];
      Check(hipMemcpyAsync(
                dfly_corr_block_in_batch_ +
                    static_cast<std::size_t>(j) * slot * 2 * hidden,
                block_in + static_cast<std::size_t>(s) * dfly_block_ * 2 *
                                hidden,
                static_cast<std::size_t>(slot) * 2 * hidden * sizeof(float),
                hipMemcpyDeviceToDevice, nullptr),
            "dfly batch corr block rows");
    }
    DenseMatmulN(dfly_corr_kv_in_, dfly_corr_block_in_batch_,
                 dfly_corr_keys_batch_, latent, na * slot, 2 * hidden);
    CheckKernel(hy4_rms_norm_strided(
                    dfly_corr_keys_batch_,
                    dfly_corr_kv_norm_.as<float>(), dfly_corr_keys_batch_,
                    na * slot, kv_lora, latent, config_.rms_eps),
                "dfly batch corr block kv norm");
    for (std::uint32_t j = 0; j < na; ++j) {
      const std::uint32_t s = active[j];
      CheckKernel(hy4_rope_tail_tokens(
                      dfly_corr_keys_batch_ +
                          static_cast<std::size_t>(j) * slot * latent,
                      slot, 1, latent, rot, sel_pos[s], base),
                  "dfly batch corr block rope");
    }
    for (std::uint32_t j = 0; j < na; ++j) {
      if (hy4_dfly_corr_block(
              dfly_qfull_ + static_cast<std::size_t>(j) * heads * latent,
              dfly_corr_keys_batch_ +
                  static_cast<std::size_t>(j) * slot * latent,
              dfly_att_ + static_cast<std::size_t>(j) * heads * kv_lora,
              static_cast<const float*>(dfly_corr_block_sink_.data),
              static_cast<const float*>(dfly_corr_block_rel_bias_.data),
              static_cast<const float*>(dfly_corr_block_gate_.data),
              static_cast<const float*>(dfly_corr_block_gate_bias_.data),
              cat_batch + static_cast<std::size_t>(j) * 2 * hidden, slot,
              heads, latent, kv_lora, 2 * hidden, scale) == 0) {
        throw std::runtime_error("dfly batch corr block failed");
      }
    }
    CheckKernel(hy4_apply_wv(dfly_att_, l.wv_b.data, na, heads, kv_lora, 256,
                             dfly_attv_),
                "dfly batch corr wv");
    DenseMatmulN(l.o, dfly_attv_, dfly_y_, hidden, na, heads * 256);
    CheckKernel(hy4_add_rows(hk_batch, dfly_y_,
                             static_cast<std::uint64_t>(na) * hidden),
                "dfly batch corr add");
  }

  static constexpr std::uint32_t kMaxTreeNodes = 16;
  static constexpr std::uint32_t kMaxTreeFrontier = 4;

  struct DraftTree {
    std::vector<int> tokens;
    std::vector<std::int32_t> parents;
    std::vector<std::uint32_t> depths;
    std::vector<std::uint64_t> anc_packed;
    std::uint32_t max_depth{0};
    bool has_branch{false};
  };

  static void RebuildDraftTreeMeta(DraftTree* tree) {
    const std::uint32_t m = static_cast<std::uint32_t>(tree->tokens.size());
    tree->depths.assign(m, 0u);
    tree->anc_packed.assign(m, 0ull);
    tree->max_depth = 0u;
    tree->has_branch = false;
    if (m == 0u) return;
    for (std::uint32_t u = 1u; u < m; ++u) {
      const std::uint32_t p = static_cast<std::uint32_t>(tree->parents[u]);
      const std::uint32_t d = tree->depths[p] + 1u;
      tree->depths[u] = d;
      tree->anc_packed[u] =
          tree->anc_packed[p] | (static_cast<std::uint64_t>(u) << (4u * d));
      if (d > tree->max_depth) tree->max_depth = d;
      if (p != u - 1u) tree->has_branch = true;
    }
  }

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
                        bool allow_dump, DflySingleCtx* ctx) {
    if (!dfly_loaded_ || count == 0) return false;
    const std::uint32_t max_sel = config_.indexer_top_k;
    if (max_sel == 0 || max_sel + dfly_block_ > kDflyMaxKeys + dfly_block_) {
      return false;
    }
    ctx->timing = std::getenv("HY4_DFLY_TIMING") != nullptr ||
                  Hy4FileExists("/tmp/hy4-dfly-timing");
    ctx->t0 = std::chrono::steady_clock::now();
    const std::uint32_t a = static_cast<std::uint32_t>(state.tokens.size());
    const std::uint32_t hidden = config_.hidden_size;
    const std::uint32_t heads = 32;
    const std::uint32_t kv_lora = 512;
    const std::uint32_t head_v = 256;
    const std::uint32_t nope = 192;
    const std::uint32_t rot = 64;
    const std::uint32_t latent = 576;
    const std::uint32_t q_lora = 1024;
    const std::uint32_t inter = 9216;
    const float base = config_.RopeThetaFor(0);  // dense layers share base
    count = std::min<std::uint32_t>(count, dfly_block_ - 1);
    ctx->count = count;
    const bool no_step15 = NoStep15();
    const bool no_step15_dfly = NoStep15Dfly();
    const bool dfly_dump = allow_dump && Hy4FileExists("/tmp/hy4-dfly-dump");
    const bool step6_dfly =
        !NoStep6() && !dfly_dump &&
        std::getenv("HY4_NO_DFLY_FAST") == nullptr &&
        !Hy4FileExists("/tmp/hy4-no-dfly-fast") && dfly_block_ == 8u &&
        dfly_q_abs_f16_ != nullptr && dfly_block_kv_f16_ != nullptr &&
        dfly_rope_pos_ != nullptr;
    ctx->step6_dfly = step6_dfly;
    const bool step15_dfly_h2d =
        !no_step15 && !no_step15_dfly && !allow_dump &&
        dfly_block_ <= kDflyBatchRows && (hidden % 4u) == 0u &&
        hidden <= 4096u;
    const int32_t mask_token = 120009;
    if (step15_dfly_h2d) {
      EnsureDflyH2dScratch();
      dfly_h2d_pinned_->tokens[0] = anchor;
      for (std::uint32_t b = 1u; b < dfly_block_; ++b) {
        dfly_h2d_pinned_->tokens[b] = mask_token;
      }
      Check(hipMemcpyAsync(dfly_tokens_, dfly_h2d_pinned_->tokens,
                           dfly_block_ * sizeof(std::int32_t),
                           hipMemcpyHostToDevice, nullptr),
            "dfly tokens async");
      if (step6_dfly) {
        const std::uint32_t rope_a0 = state.TextRopePos(a);
        for (std::uint32_t b = 0u; b < 8u; ++b) {
          dfly_h2d_pinned_->rope_pos[b] = rope_a0 + b;
        }
        Check(hipMemcpyAsync(dfly_rope_pos_, dfly_h2d_pinned_->rope_pos,
                             8u * sizeof(std::uint32_t),
                             hipMemcpyHostToDevice, nullptr),
              "dfly rope pos async");
      }
      Check(hipEventRecord(dfly_h2d_ev_, nullptr), "record dfly h2d ev");
      CheckKernel(hy4_embedding_batch(
                      token_embd_.data, TypeCode(token_embd_.type),
                      dfly_tokens_, dfly_block_, config_.vocab_size, hidden, 1,
                      dfly_x_),
                  "dfly embed");
      CheckKernel(hy4_dfly_fuse_prep_batch(
                      dfly_x_, nullptr, state.spec_h,
                      dfly_fuse_enorm_.as<float>(),
                      dfly_fuse_hnorm_.as<float>(), dfly_cat_, 1u, dfly_block_,
                      hidden, config_.rms_eps, nullptr),
                  "dfly fuse prep step15");
      DenseMatmulN(dfly_fuse_eh_, dfly_cat_, dfly_f_, hidden, 1, 2 * hidden);
      CheckKernel(hy4_dfly_fuse_gate_batch(
                      dfly_x_, dfly_f_, dfly_fuse_gate_.as<float>(), 1u,
                      dfly_block_, hidden, nullptr),
                  "dfly fuse gate step15");
    } else {
      std::vector<std::int32_t> tokens(dfly_block_, mask_token);
      tokens[0] = anchor;
      Check(hipMemcpy(dfly_tokens_, tokens.data(),
                      tokens.size() * sizeof(std::int32_t),
                      hipMemcpyHostToDevice),
            "dfly tokens");
      CheckKernel(hy4_embedding_batch(
                      token_embd_.data, TypeCode(token_embd_.type),
                      dfly_tokens_, dfly_block_, config_.vocab_size, hidden, 1,
                      dfly_x_),
                  "dfly embed");
      CheckKernel(hy4_rms_norm(dfly_x_, dfly_fuse_enorm_.as<float>(),
                               dfly_cat_, 1, hidden, config_.rms_eps),
                  "dfly fuse enorm");
      CheckKernel(hy4_rms_norm(state.spec_h, dfly_fuse_hnorm_.as<float>(),
                               dfly_cat_ + hidden, 1, hidden, config_.rms_eps),
                  "dfly fuse hnorm");
      DenseMatmulN(dfly_fuse_eh_, dfly_cat_, dfly_f_, hidden, 1, 2 * hidden);
      CheckKernel(hy4_mul_add(dfly_x_, dfly_f_, dfly_fuse_gate_.as<float>(),
                              hidden, hidden),
                  "dfly fuse gate");
      if (step6_dfly) {
        const std::uint32_t rope_a0 = state.TextRopePos(a);
        std::uint32_t rope_host[8];
        for (std::uint32_t b = 0; b < 8u; ++b) rope_host[b] = rope_a0 + b;
        Check(hipMemcpy(dfly_rope_pos_, rope_host, sizeof(rope_host),
                        hipMemcpyHostToDevice),
              "dfly rope pos");
      }
    }
    ctx->t1 = std::chrono::steady_clock::now();
    if (allow_dump) {
      std::FILE* flag = std::fopen("/tmp/hy4-dfly-dump", "r");
      if (flag != nullptr) {
        std::fclose(flag);
        // The target's embedding row for the anchor (the drafter shares the
        // target's embedding and head, so the reference cannot recompute it).
        DumpBuffer("/tmp/dfly.embed_anchor", dfly_x_, hidden);
        DumpBuffer("/tmp/dfly.fuse", dfly_f_, hidden);
      }
    }
    const float scale = 1.0F / std::sqrt(static_cast<float>(256));
    const auto& target_layers = dfly_taps_;
    const bool dfly_gemv = std::getenv("HY4_NO_GEMV_DENSE") == nullptr &&
                           !Hy4FileExists("/tmp/hy4-no-gemv-dense");
    ctx->dfly_gemv = dfly_gemv;
    const DflyLayer* corr_layer = nullptr;
    std::uint32_t corr_sel = 0;
    std::uint32_t corr_pos = 0;
    std::uint32_t dump_n_sel = 0;
    std::uint32_t dump_pos = 0;
    bool dfly_xn_ready = false;
    bool dfly_xn_f16_ready = false;
    bool dfly_final_ready = false;
    const bool step13_dfly_norm =
        !NoStep13() && !NoStep13Dfly() && !allow_dump && (hidden % 4u) == 0u &&
        hidden <= 4096u;
    const bool step15_dfly_wmma =
        !no_step15 && !no_step15_dfly && step13_dfly_norm && up16_enabled_ &&
        dfly_block_ >= 16u && (hidden % 256u) == 0u && (q_lora % 256u) == 0u &&
        std::getenv("HY4_NO_F16_DENSE") == nullptr &&
        !Hy4FileExists("/tmp/hy4-no-f16-dense-mid");
    for (std::uint32_t li = 0; li < DflyLayerCount(); ++li) {
      const DflyLayer& l = dfly_layers_[li];
      const std::uint32_t tl = target_layers[li];
      const int tap_slot = DflyTapSlot(tl);
      const bool has_sel =
          tap_slot >= 0 && !state.dfly_tap_has_sel.empty() &&
          state.dfly_tap_row < state.dfly_tap_rows &&
          state.dfly_tap_has_sel[static_cast<std::size_t>(tap_slot) *
                                     kHy4DflyTapRows +
                                 state.dfly_tap_row] != 0;
      const std::uint32_t n_sel =
          has_sel ? max_sel : std::min<std::uint32_t>(a, max_sel);
      const std::int32_t* sel =
          has_sel ? state.dfly_taps[tap_slot] +
                        static_cast<std::size_t>(state.dfly_tap_row) *
                            state.dfly_tap_stride
                  : nullptr;
      corr_layer = &l;
      corr_pos = state.TextRopePos(a);
      corr_sel = n_sel;
      dump_n_sel = n_sel;
      dump_pos = corr_pos;
      if (step6_dfly && !l.moe && l.q_b.type == GgmlType::kQ8_0 &&
          l.wk_b.type == GgmlType::kQ8_0 && l.wv_b.type == GgmlType::kQ8_0 &&
          l.gate.type == GgmlType::kQ8_0 && l.o.type == GgmlType::kQ8_0 &&
          l.ffn_gate.type == GgmlType::kQ8_0 &&
          l.ffn_up.type == GgmlType::kQ8_0 &&
          l.ffn_down.type == GgmlType::kQ8_0) {
        const bool tp_dfly =
            std::getenv("HY4_NO_TP_DFLY") == nullptr &&
            !Hy4FileExists("/tmp/hy4-no-tp-dfly") && comm_ &&
            comm_->world_size() == 2 && !l.o_tp.empty() &&
            !l.ffn_down_tp.empty();
        const std::uint32_t cur_heads = tp_dfly ? (heads / 2u) : heads;
        const std::uint32_t head_begin = tp_dfly ? (rank_ * cur_heads) : 0u;
        const std::uint32_t cur_inter = tp_dfly ? (dfly_inter_ / 2u) : dfly_inter_;
        const std::uint32_t inter_begin = tp_dfly ? (rank_ * cur_inter) : 0u;

        DeviceTensor q_b_cur = l.q_b;
        q_b_cur.rows = cur_heads * 256u;
        q_b_cur.data = static_cast<char*>(l.q_b.data) +
                       static_cast<std::size_t>(head_begin) * 256u *
                           RowBytes(l.q_b.type, q_lora);
        const void* wk_b_ptr = static_cast<const char*>(l.wk_b.data) +
                               static_cast<std::size_t>(head_begin) * kv_lora *
                                   RowBytes(l.wk_b.type, nope);
        const void* wv_b_ptr = static_cast<const char*>(l.wv_b.data) +
                               static_cast<std::size_t>(head_begin) * head_v *
                                   RowBytes(l.wv_b.type, kv_lora);
        const float* sinks_ptr = l.sinks.as<float>() + head_begin;
        DeviceTensor gate_cur = l.gate;
        gate_cur.rows = cur_heads * head_v;
        gate_cur.data = static_cast<char*>(l.gate.data) +
                        static_cast<std::size_t>(head_begin) * head_v *
                            RowBytes(l.gate.type, hidden);
        const DeviceTensor& o_cur = tp_dfly ? l.o_tp : l.o;
        DeviceTensor ffn_gate_cur = l.ffn_gate;
        ffn_gate_cur.rows = cur_inter;
        ffn_gate_cur.data = static_cast<char*>(l.ffn_gate.data) +
                            static_cast<std::size_t>(inter_begin) *
                                RowBytes(l.ffn_gate.type, hidden);
        DeviceTensor ffn_up_cur = l.ffn_up;
        ffn_up_cur.rows = cur_inter;
        ffn_up_cur.data = static_cast<char*>(l.ffn_up.data) +
                          static_cast<std::size_t>(inter_begin) *
                              RowBytes(l.ffn_up.type, hidden);
        const DeviceTensor& ffn_down_cur = tp_dfly ? l.ffn_down_tp : l.ffn_down;

        const void* dfly_xn_f16 = nullptr;
        if (step15_dfly_wmma) {
          if (dfly_xn_ready && dfly_xn_f16_ready) {
            dfly_xn_f16 = b_norm_f16_;
            dfly_xn_ready = false;
            dfly_xn_f16_ready = false;
          } else {
            dfly_xn_f16 = EnsureFp16Buf(&b_norm_f16_, &b_norm_f16_cap_,
                                        static_cast<std::size_t>(dfly_block_) *
                                            hidden);
            if (dfly_xn_ready) {
              gufo::hip::LaunchFloatToFp16(
                  dfly_xn_, b_norm_f16_,
                  static_cast<std::size_t>(dfly_block_) * hidden, nullptr);
              dfly_xn_ready = false;
            } else {
              CheckKernel(hy4_rms_norm_f16(dfly_x_, l.attn_norm.as<float>(),
                                           dfly_xn_, b_norm_f16_, dfly_block_,
                                           hidden, config_.rms_eps),
                          "dfly attn norm f16 step15");
            }
            dfly_xn_f16_ready = false;
          }
        } else if (!dfly_xn_ready) {
          CheckKernel(hy4_rms_norm(dfly_x_, l.attn_norm.as<float>(), dfly_xn_,
                                   dfly_block_, hidden, config_.rms_eps),
                      "dfly attn norm");
        } else {
          dfly_xn_ready = false;
        }
        const bool dfly_qk_wmma =
            step15_dfly_wmma && dfly_xn_f16 != nullptr &&
            l.q_a.type == GgmlType::kQ8_0 && l.kv_a.type == GgmlType::kQ8_0 &&
            hy4_f16_dense_pair(static_cast<int>(l.q_a.type), l.q_a.data,
                               dfly_qr_, q_lora, l.kv_a.data, dfly_kva_, latent,
                               dfly_xn_f16, dfly_block_, hidden, 1u,
                               nullptr) == 0;
        const bool dfly_qk_fused =
            !dfly_qk_wmma && dfly_gemv && l.q_a.type == GgmlType::kQ8_0 &&
            l.kv_a.type == GgmlType::kQ8_0 &&
            hy4_gemv_pair(static_cast<int>(l.q_a.type), l.q_a.data, dfly_qr_,
                          q_lora, l.kv_a.data, dfly_kva_, latent, dfly_xn_,
                          hidden, dfly_block_, gemv_scratch_, nullptr) == 0;
        if (!dfly_qk_wmma && !dfly_qk_fused) {
          DenseMatmulN(l.q_a, dfly_xn_, dfly_qr_, q_lora, dfly_block_, hidden);
          DenseMatmulN(l.kv_a, dfly_xn_, dfly_kva_, latent, dfly_block_, hidden);
        }
        if (step15_dfly_wmma) {
          void* qr_f16 = EnsureFp16Buf(
              &b_qr_norm_f16_, &b_qr_norm_f16_cap_,
              static_cast<std::size_t>(dfly_block_) * q_lora);
          CheckKernel(hy4_rms_norm_f16(dfly_qr_, l.q_a_norm.as<float>(),
                                       dfly_qr_, qr_f16, dfly_block_, q_lora,
                                       config_.rms_eps),
                      "dfly q norm f16 step15");
          if (hy4_f16_dense(static_cast<int>(q_b_cur.type), q_b_cur.data,
                            qr_f16, dfly_q_, cur_heads * 256u, dfly_block_,
                            q_lora, 1u, 1u, nullptr) != 0) {
            DenseMatmulN(q_b_cur, dfly_qr_, dfly_q_, cur_heads * 256u,
                         dfly_block_, q_lora);
          }
        } else {
          CheckKernel(hy4_rms_norm(dfly_qr_, l.q_a_norm.as<float>(), dfly_qr_,
                                   dfly_block_, q_lora, config_.rms_eps),
                      "dfly q norm");
          DenseMatmulN(q_b_cur, dfly_qr_, dfly_q_, cur_heads * 256u, dfly_block_,
                       q_lora);
        }
        CheckKernel(hy4_dfly_kv_store_f16(
                        dfly_kva_, l.kv_a_norm.as<float>(), dfly_rope_pos_,
                        dfly_block_kv_f16_, dfly_block_, latent, kv_lora, rot,
                        base, config_.rms_eps),
                    "dfly kv store f16");
        if (hy4_f16_absorb_q_packed_f16(
                dfly_q_, wk_b_ptr, dfly_block_, cur_heads, nope, kv_lora, rot,
                dfly_rope_pos_, base, dfly_q_abs_f16_, nullptr) != 0) {
          throw std::runtime_error("dfly f16 absorb q failed");
        }
        Hy4DflyMlaMeta mla_meta{};
        mla_meta.kv_by_session[0] = state.kv_cache[tl];
        mla_meta.sel_by_session[0] = has_sel ? sel : nullptr;
        mla_meta.n_sel[0] = n_sel;
        CheckKernel(hy4_dfly_mla_f16(
                        dfly_q_abs_f16_, dfly_block_kv_f16_, &mla_meta, 1u,
                        dfly_block_, static_cast<std::uint32_t>(context_),
                        sinks_ptr, scale, dfly_att_, cur_heads, latent,
                        kv_lora),
                    "dfly wmma mla");
        bool single_wv_done = false;
        if (step15_dfly_wmma &&
            hy4_f32_to_f16_flat(
                dfly_att_, dfly_q_abs_f16_,
                static_cast<std::uint64_t>(dfly_block_) * cur_heads *
                    kv_lora) != 0) {
          single_wv_done =
              hy4_f16_dense(static_cast<int>(l.wv_b.type), wv_b_ptr,
                            dfly_q_abs_f16_, dfly_attv_, head_v, dfly_block_,
                            kv_lora, cur_heads, 1u, nullptr) == 0;
        }
        if (!single_wv_done) {
          single_wv_done =
              hy4_f16_dense(static_cast<int>(l.wv_b.type), wv_b_ptr, dfly_att_,
                            dfly_attv_, head_v, dfly_block_, kv_lora, cur_heads,
                            0u, nullptr) == 0;
        }
        if (!single_wv_done) {
          CheckKernel(hy4_apply_wv(dfly_att_, wv_b_ptr, dfly_block_, cur_heads,
                                   kv_lora, head_v, dfly_attv_),
                      "dfly apply wv");
        }
        const bool single_fused_go =
            step15_dfly_wmma && dfly_xn_f16 != nullptr &&
            !Hy4FileExists("/tmp/hy4-no-f16-attn-gate") &&
            ((cur_heads * head_v) % 256u) == 0u &&
            hy4_f16_dense_attn_gate(
                static_cast<int>(gate_cur.type), gate_cur.data, dfly_xn_f16,
                dfly_gate_, cur_heads * head_v, dfly_block_, hidden, 1u, 3u,
                dfly_attv_, nullptr) == 0 &&
            hy4_f16_dense(static_cast<int>(o_cur.type), o_cur.data, dfly_gate_,
                          dfly_y_, hidden, dfly_block_, cur_heads * head_v, 1u,
                          1u, nullptr) == 0;
        if (!single_fused_go) {
          if (!(dfly_gemv &&
                hy4_gemv_gate(static_cast<int>(gate_cur.type), gate_cur.data,
                              dfly_xn_, dfly_attv_, cur_heads * head_v, hidden,
                              dfly_block_, gemv_scratch_, nullptr) == 0)) {
            DenseMatmulN(gate_cur, dfly_xn_, dfly_gate_, cur_heads * head_v,
                         dfly_block_, hidden);
            CheckKernel(hy4_sigmoid_mul(dfly_attv_, dfly_gate_,
                                        dfly_block_ * cur_heads * head_v),
                        "dfly attn gate");
          }
          DenseMatmulN(o_cur, dfly_attv_, dfly_y_, hidden, dfly_block_,
                       cur_heads * head_v);
        }
        bool single_ffn_f16_ready = false;
        if (step13_dfly_norm) {
          const void* peer_attn = nullptr;
          int peer_attn_mode = 0;
          if (tp_dfly &&
              !AllReduceDeferAdd(dfly_y_, dfly_block_ * hidden, kArAttnOut,
                                 &peer_attn, &peer_attn_mode)) {
            AllReduce(dfly_y_, dfly_block_ * hidden, kArAttnOut);
          }
          void* ffn_f16_out =
              step15_dfly_wmma
                  ? EnsureFp16Buf(&b_norm_f16_, &b_norm_f16_cap_,
                                  static_cast<std::size_t>(dfly_block_) * hidden)
                  : nullptr;
          CheckKernel(
              hy4_dfly_residual_norm_f16(
                  dfly_x_, dfly_y_, peer_attn, peer_attn_mode,
                  l.post_proj_norm.as<float>(), l.ffn_norm.as<float>(),
                  dfly_xn_, ffn_f16_out, dfly_block_, hidden, config_.rms_eps),
              "dfly attn->ffn step13");
          single_ffn_f16_ready = (ffn_f16_out != nullptr);
        } else {
          if (tp_dfly) {
            AllReduce(dfly_y_, dfly_block_ * hidden, kArAttnOut);
          }
          CheckKernel(hy4_rms_norm(dfly_y_, l.post_proj_norm.as<float>(),
                                   dfly_y_, dfly_block_, hidden,
                                   config_.rms_eps),
                      "dfly post proj norm");
          CheckKernel(hy4_add_rows(dfly_x_, dfly_y_, dfly_block_ * hidden),
                      "dfly attn add");
          CheckKernel(hy4_rms_norm(dfly_x_, l.ffn_norm.as<float>(), dfly_xn_,
                                   dfly_block_, hidden, config_.rms_eps),
                      "dfly ffn norm");
        }
        const bool single_ffn_wmma =
            step15_dfly_wmma && single_ffn_f16_ready && !NoStep9() &&
            !NoStep9Swiglu() && (cur_inter % 256u) == 0u &&
            hy4_f16_dense_swiglu(static_cast<int>(ffn_gate_cur.type),
                                 ffn_gate_cur.data, ffn_up_cur.data,
                                 b_norm_f16_, dfly_ffc_, cur_inter, dfly_block_,
                                 hidden, 3u, 0.0F, nullptr) == 0 &&
            hy4_f16_dense(static_cast<int>(ffn_down_cur.type),
                          ffn_down_cur.data, dfly_ffc_, dfly_y_, hidden,
                          dfly_block_, cur_inter, 1u, 1u, nullptr) == 0;
        if (!single_ffn_wmma) {
          if (!(dfly_gemv &&
                hy4_gemv_swiglu(static_cast<int>(ffn_gate_cur.type),
                                ffn_gate_cur.data, ffn_up_cur.data, dfly_xn_,
                                dfly_ffc_, cur_inter, hidden, 0.0F, dfly_block_,
                                gemv_scratch_, nullptr) == 0)) {
            DenseMatmulN(ffn_gate_cur, dfly_xn_, dfly_ffa_, cur_inter,
                         dfly_block_, hidden);
            DenseMatmulN(ffn_up_cur, dfly_xn_, dfly_ffb_, cur_inter, dfly_block_,
                         hidden);
            CheckKernel(hy4_swiglu_clamp(
                            dfly_ffa_, dfly_ffb_, dfly_ffc_,
                            dfly_block_ * cur_inter,
                            std::numeric_limits<float>::infinity()),
                        "dfly swiglu");
          }
          if (!tp_dfly && dfly_gemv &&
              hy4_gemv_add(static_cast<int>(ffn_down_cur.type), ffn_down_cur.data,
                           dfly_ffc_, dfly_x_, dfly_x_, hidden, cur_inter,
                           dfly_block_, gemv_scratch_, nullptr) == 0) {
            continue;
          }
          DenseMatmulN(ffn_down_cur, dfly_ffc_, dfly_y_, hidden, dfly_block_,
                       cur_inter);
        }
        if (step13_dfly_norm) {
          const void* peer_ffn = nullptr;
          int peer_ffn_mode = 0;
          if (tp_dfly &&
              !AllReduceDeferAdd(dfly_y_, dfly_block_ * hidden, kArAttnOut,
                                 &peer_ffn, &peer_ffn_mode)) {
            AllReduce(dfly_y_, dfly_block_ * hidden, kArAttnOut);
          }
          const bool is_last_dl = (li + 1u == DflyLayerCount());
          const bool next_is_fast =
              !is_last_dl && !dfly_layers_[li + 1u].moe &&
              dfly_layers_[li + 1u].q_b.type == GgmlType::kQ8_0 &&
              dfly_layers_[li + 1u].wk_b.type == GgmlType::kQ8_0 &&
              dfly_layers_[li + 1u].wv_b.type == GgmlType::kQ8_0 &&
              dfly_layers_[li + 1u].gate.type == GgmlType::kQ8_0 &&
              dfly_layers_[li + 1u].o.type == GgmlType::kQ8_0 &&
              dfly_layers_[li + 1u].ffn_gate.type == GgmlType::kQ8_0 &&
              dfly_layers_[li + 1u].ffn_up.type == GgmlType::kQ8_0 &&
              dfly_layers_[li + 1u].ffn_down.type == GgmlType::kQ8_0;
          const float* next_w =
              is_last_dl ? dfly_final_norm_.as<float>()
                         : (next_is_fast
                                ? dfly_layers_[li + 1u].attn_norm.as<float>()
                                : nullptr);
          void* next_f16 =
              (!is_last_dl && next_is_fast && step15_dfly_wmma)
                  ? EnsureFp16Buf(&b_norm_f16_, &b_norm_f16_cap_,
                                  static_cast<std::size_t>(dfly_block_) * hidden)
                  : nullptr;
          CheckKernel(
              hy4_dfly_residual_norm_f16(
                  dfly_x_, dfly_y_, peer_ffn, peer_ffn_mode, nullptr, next_w,
                  next_w != nullptr ? dfly_xn_ : nullptr, next_f16, dfly_block_,
                  hidden, config_.rms_eps),
              "dfly ffn->next step13");
          if (is_last_dl) {
            dfly_final_ready = true;
          } else if (next_is_fast) {
            dfly_xn_ready = true;
            dfly_xn_f16_ready = (next_f16 != nullptr);
          }
          continue;
        }
        if (tp_dfly) {
          AllReduce(dfly_y_, dfly_block_ * hidden, kArAttnOut);
        }
        CheckKernel(hy4_add_rows(dfly_x_, dfly_y_, dfly_block_ * hidden),
                    "dfly ffn add");
        continue;
      }
      CheckKernel(hy4_rms_norm(dfly_x_, l.attn_norm.as<float>(), dfly_xn_,
                               dfly_block_, hidden, config_.rms_eps),
                  "dfly attn norm");
      const bool dfly_qk_fused =
          dfly_gemv && l.q_a.type == GgmlType::kQ8_0 &&
          l.kv_a.type == GgmlType::kQ8_0 &&
          hy4_gemv_pair(static_cast<int>(l.q_a.type), l.q_a.data, dfly_qr_,
                        q_lora, l.kv_a.data, dfly_kva_, latent, dfly_xn_,
                        hidden, dfly_block_, gemv_scratch_, nullptr) == 0;
      if (!dfly_qk_fused) {
        DenseMatmulN(l.q_a, dfly_xn_, dfly_qr_, q_lora, dfly_block_, hidden);
      }
      CheckKernel(hy4_rms_norm(dfly_qr_, l.q_a_norm.as<float>(), dfly_qr_,
                               dfly_block_, q_lora, config_.rms_eps),
                  "dfly q norm");
      DenseMatmulN(l.q_b, dfly_qr_, dfly_q_, heads * 256, dfly_block_, q_lora);
      if (!dfly_qk_fused) {
        DenseMatmulN(l.kv_a, dfly_xn_, dfly_kva_, latent, dfly_block_, hidden);
      }
      CheckKernel(hy4_rms_norm_strided(
                      dfly_kva_, l.kv_a_norm.as<float>(), dfly_kva_,
                      dfly_block_, kv_lora, latent, config_.rms_eps),
                  "dfly kv norm");
      const std::uint32_t rope_a = state.TextRopePos(a);
      CheckKernel(hy4_rope_tail_tokens(dfly_kva_, dfly_block_, 1, latent, rot,
                                       rope_a, base),
                  "dfly kv rope");
      CheckKernel(hy4_rope_tail_tokens(dfly_q_, dfly_block_, heads, 256, rot,
                                       rope_a, base),
                  "dfly q rope");
      CheckKernel(hy4_split_q(dfly_q_, dfly_q_nope_, dfly_q_pe_, dfly_block_,
                              heads, 256, nope, rot),
                  "dfly split q");
      CheckKernel(hy4_absorb_q(dfly_q_nope_, dfly_q_pe_, l.wk_b.data,
                               dfly_block_, heads, nope, kv_lora, rot,
                               dfly_qfull_),
                  "dfly absorb q");
      const std::uint32_t key_stride = n_sel + dfly_block_;
      CheckKernel(hy4_dfly_cells(sel, n_sel, dfly_block_, dfly_cells_,
                                 key_stride),
                  "dfly cells");
      if (n_sel > 0) {
        if (has_sel) {
          CheckKernel(hy4_dfly_gather_half(
                          state.kv_cache[tl], sel, n_sel, latent,
                          static_cast<std::uint32_t>(context_), dfly_keys_),
                      "dfly target keys");
        } else {
          Check(hipMemcpy(dfly_keys_, state.kv_cache[tl],
                          static_cast<std::size_t>(n_sel) * latent *
                              sizeof(__half),
                          hipMemcpyDeviceToDevice),
                "dfly target keys");
        }
      }
      CheckKernel(hy4_f32_to_f16_flat(
                      dfly_kva_,
                      dfly_keys_ + static_cast<std::size_t>(n_sel) * latent,
                      static_cast<std::uint64_t>(dfly_block_) * latent),
                  "dfly block keys");
      // Every slot attends to the same selected + block rows, so one batched
      // attention launch covers all eight queries (and, for eight rows, takes
      // the fused prefill GEMM path instead of eight small passes).
      CheckKernel(hy4_mla_attention_cells_f16_buf(
                      dfly_qfull_, dfly_keys_, l.sinks.as<float>(), dfly_block_,
                      key_stride, dfly_cells_, heads, latent, kv_lora, scale,
                      dfly_att_, dfly_scores_),
                  "dfly attention");
      CheckKernel(hy4_apply_wv(dfly_att_, l.wv_b.data, dfly_block_, heads,
                               kv_lora, head_v, dfly_attv_),
                  "dfly apply wv");
      const bool dfly_gate_fused =
          dfly_gemv && l.gate.type == GgmlType::kQ8_0 &&
          hy4_gemv_gate(static_cast<int>(l.gate.type), l.gate.data, dfly_xn_,
                        dfly_attv_, heads * head_v, hidden, dfly_block_,
                        gemv_scratch_, nullptr) == 0;
      if (!dfly_gate_fused) {
        DenseMatmulN(l.gate, dfly_xn_, dfly_gate_, heads * head_v, dfly_block_,
                     hidden);
        CheckKernel(hy4_sigmoid_mul(dfly_attv_, dfly_gate_,
                                    dfly_block_ * heads * head_v),
                    "dfly attn gate");
      }
      DenseMatmulN(l.o, dfly_attv_, dfly_y_, hidden, dfly_block_,
                   heads * head_v);
      CheckKernel(hy4_rms_norm(dfly_y_, l.post_proj_norm.as<float>(),
                               dfly_y_, dfly_block_, hidden, config_.rms_eps),
                  "dfly post proj norm");
      CheckKernel(hy4_add_rows(dfly_x_, dfly_y_, dfly_block_ * hidden),
                  "dfly attn add");
      CheckKernel(hy4_rms_norm(dfly_x_, l.ffn_norm.as<float>(), dfly_xn_,
                               dfly_block_, hidden, config_.rms_eps),
                  "dfly ffn norm");
      if (l.moe) {
        DflyMoeRows(l, dfly_xn_, dfly_y_, dfly_block_);
      } else {
        if (std::getenv("HY4_NO_GEMV_DENSE") == nullptr &&
            !Hy4FileExists("/tmp/hy4-no-gemv-dense") &&
            l.ffn_gate.type == GgmlType::kQ8_0 &&
            l.ffn_up.type == GgmlType::kQ8_0 &&
            hy4_gemv_swiglu(static_cast<int>(l.ffn_gate.type), l.ffn_gate.data,
                            l.ffn_up.data, dfly_xn_, dfly_ffc_, inter, hidden,
                            0.0F, dfly_block_, gemv_scratch_, nullptr) == 0) {
        } else {
          DenseMatmulN(l.ffn_gate, dfly_xn_, dfly_ffa_, inter, dfly_block_,
                       hidden);
          DenseMatmulN(l.ffn_up, dfly_xn_, dfly_ffb_, inter, dfly_block_,
                       hidden);
          CheckKernel(hy4_swiglu_clamp(
                          dfly_ffa_, dfly_ffb_, dfly_ffc_,
                          dfly_block_ * inter,
                          std::numeric_limits<float>::infinity()),
                      "dfly swiglu");
        }
        DenseMatmulN(l.ffn_down, dfly_ffc_, dfly_y_, hidden, dfly_block_,
                     inter);
      }
      CheckKernel(hy4_add_rows(dfly_x_, dfly_y_, dfly_block_ * hidden),
                  "dfly ffn add");
      if (allow_dump) {
        std::FILE* flag = std::fopen("/tmp/hy4-dfly-dump", "r");
        if (flag != nullptr) {
          std::fclose(flag);
          DumpRaw("/tmp/dfly.layer" + std::to_string(li + 1), dfly_x_,
                  static_cast<std::size_t>(dfly_block_) * hidden *
                      sizeof(float));
        }
      }
    }
    if (!dfly_final_ready) {
      CheckKernel(hy4_rms_norm(dfly_x_, dfly_final_norm_.as<float>(),
                               dfly_xn_, dfly_block_, hidden, config_.rms_eps),
                  "dfly final norm");
    }
    ctx->t2 = std::chrono::steady_clock::now();
    ctx->corr_layer = corr_layer;
    ctx->corr_sel = corr_sel;
    ctx->corr_pos = corr_pos;
    ctx->dump_n_sel = dump_n_sel;
    ctx->dump_pos = dump_pos;
    ctx->corr_dump = false;
    if (allow_dump) {
      if (std::FILE* f = std::fopen("/tmp/hy4-dfly-dump", "r")) {
        std::fclose(f);
        ctx->corr_dump = true;
        const std::uint32_t stride = dump_n_sel + dfly_block_;
        DumpRaw("/tmp/dfly.keys", dfly_keys_,
                static_cast<std::size_t>(stride) * latent * sizeof(__half));
        DumpBuffer("/tmp/dfly.spec_h", state.spec_h, hidden);
        DumpBuffer("/tmp/dfly.x0", dfly_xn_, hidden);
        DumpBuffer("/tmp/dfly.xn", dfly_xn_,
                   static_cast<std::size_t>(dfly_block_) * hidden);
        const std::int32_t meta[6] = {anchor, static_cast<std::int32_t>(dump_pos),
                                      static_cast<std::int32_t>(stride),
                                      static_cast<std::int32_t>(dfly_block_),
                                      static_cast<std::int32_t>(DflyLayerCount()),
                                      static_cast<std::int32_t>(count)};
        if (FILE* g = std::fopen("/tmp/dfly.meta", "wb")) {
          std::fwrite(meta, sizeof(meta), 1, g);
          std::fclose(g);
        }
      }
    }
    return true;
  }

  std::vector<int> DflyDraft(State& state, int anchor, std::uint32_t count,
                             float min_accept) {
    std::vector<int> drafts;
    DflySingleCtx ctx{};
    if (!PrepareDflyBlock(state, anchor, count, true, &ctx)) return drafts;
    const auto dfly_t0 = ctx.t0;
    const auto dfly_t1 = ctx.t1;
    const auto dfly_t2 = ctx.t2;
    count = ctx.count;
    const std::uint32_t hidden = config_.hidden_size;
    const float base = config_.RopeThetaFor(0);
    const DflyLayer* corr_layer = ctx.corr_layer;
    const std::uint32_t corr_sel = ctx.corr_sel;
    const std::uint32_t corr_pos = ctx.corr_pos;
    const bool step6_dfly = ctx.step6_dfly;
    const bool dfly_gemv = ctx.dfly_gemv;
    const bool corr_dump = ctx.corr_dump;
    const bool dfly_timing = ctx.timing;
    DeviceTensor head = DflyHead();
    std::uint32_t head_rows = head.rows;
    if (const char* v = std::getenv("HY4_DFLY_HEAD_ROWS")) {
      head_rows = std::min<std::uint32_t>(
          head_rows, static_cast<std::uint32_t>(std::atoi(v)));
    }
    if (std::FILE* f = std::fopen("/tmp/hy4-dfly-head-rows", "r")) {
      unsigned file_rows = 0;
      if (std::fscanf(f, "%u", &file_rows) == 1 && file_rows != 0) {
        head_rows = std::min<std::uint32_t>(head_rows, file_rows);
      }
      std::fclose(f);
    }
    head.rows = head_rows;
    const bool no_conf =
        min_accept <= 0.0F || Hy4FileExists("/tmp/hy4-dfly-no-conf");
    float* slot_conf = dfly_slot_out_;
    std::int32_t* slot_token =
        reinterpret_cast<std::int32_t*>(dfly_slot_out_ + dfly_block_);
    // Slot k embeds the token slot k - 1 drafted, the anchor for the first,
    // straight from device memory. Its confidence is read back as soon as
    // it lands, and a slot whose confidence ends the chain gets no head
    // pass: the head is the 394 MB of Q8 the slot's time goes to, and with
    // all seven slots run before the cutoff was applied, five of a cycle's
    // seven went unused. /tmp/hy4-dfly-late-cut brings that back.
    const bool early_cut = !no_conf && !Hy4FileExists("/tmp/hy4-dfly-late-cut");
    const bool tp_dfly_head = comm_ && comm_->world_size() == 2 &&
                              (head_rows % 2 == 0) &&
                              !Hy4FileExists("/tmp/hy4-no-tp-head");
    if (dfly_corr_attn_ && corr_layer != nullptr) {
      // Slot 0 of the block is the anchor row (row 0) and the token before
      // it, as the reference's block keys are [h_j; e_{j-1}] for j=0..k-1.
      std::int32_t prev_token =
          state.tokens.empty() ? anchor : state.tokens.back();
      Check(hipMemcpy(dfly_prev_tokens_, &prev_token, sizeof(prev_token),
                      hipMemcpyHostToDevice),
            "dfly block slot0 token");
      CheckKernel(hy4_embedding_batch(
                      token_embd_.data, TypeCode(token_embd_.type),
                      dfly_prev_tokens_, 1, config_.vocab_size, hidden, 1,
                      dfly_y_),
                  "dfly block slot0 embed");
      CheckKernel(hy4_rms_norm(dfly_xn_, dfly_corr_hnorm_.as<float>(),
                               dfly_cat_, 1, hidden, config_.rms_eps),
                  "dfly block slot0 hnorm");
      CheckKernel(hy4_rms_norm(dfly_y_, dfly_corr_enorm_.as<float>(),
                               dfly_cat_ + hidden, 1, hidden,
                               config_.rms_eps),
                  "dfly block slot0 enorm");
      Check(hipMemcpyAsync(dfly_corr_in_, dfly_cat_,
                           static_cast<std::size_t>(2 * hidden) * sizeof(float),
                           hipMemcpyDeviceToDevice, nullptr),
            "dfly block slot0 in");
      if (Hy4FileExists("/tmp/hy4-dfly-dump")) {
        DumpBuffer("/tmp/dfly.cat0", dfly_cat_, 2 * hidden);
      }
    }
    std::uint32_t drafted = 0;
    float accept = 1.0F;
    for (std::uint32_t k = 1; k <= count; ++k) {
      const float* hs = dfly_xn_ + static_cast<std::size_t>(k) * hidden;
      const std::int32_t* previous =
          k == 1 ? dfly_tokens_ : slot_token + (k - 2);
      if (step6_dfly) {
        CheckKernel(hy4_dfly_slot_prep_batch(
                        dfly_xn_, token_embd_.data, TypeCode(token_embd_.type),
                        config_.vocab_size, dfly_corr_hnorm_.as<float>(),
                        dfly_corr_enorm_.as<float>(), previous, nullptr, 1u,
                        dfly_block_, k, hidden, config_.rms_eps, nullptr,
                        dfly_cat_),
                    "dfly slot prep");
      } else {
        CheckKernel(hy4_embedding_batch(
                        token_embd_.data, TypeCode(token_embd_.type),
                        previous, 1, config_.vocab_size, hidden, 1, dfly_y_),
                    "dfly prev embed");
        CheckKernel(hy4_rms_norm(hs, dfly_corr_hnorm_.as<float>(), dfly_cat_,
                                 1, hidden, config_.rms_eps),
                    "dfly corr hnorm");
        CheckKernel(hy4_rms_norm(dfly_y_, dfly_corr_enorm_.as<float>(),
                                 dfly_cat_ + hidden, 1, hidden,
                                 config_.rms_eps),
                    "dfly corr enorm");
      }
      const DeviceTensor& corr_gate = DflyCorrGate();
      const DeviceTensor& corr_up = DflyCorrUp();
      const DeviceTensor& corr_down = DflyCorrDown();
      if (std::getenv("HY4_NO_GEMV_DENSE") == nullptr &&
          !Hy4FileExists("/tmp/hy4-no-gemv-dense") &&
          corr_gate.type == corr_up.type &&
          (corr_gate.type == GgmlType::kQ8_0 ||
           corr_gate.type == GgmlType::kQ4_K) &&
          hy4_gemv_swiglu(static_cast<int>(corr_gate.type), corr_gate.data,
                          corr_up.data, dfly_cat_, dfly_ffc_, hidden,
                          2 * hidden, 0.0F, 1, gemv_scratch_, nullptr) == 0) {
      } else {
        DenseMatmulN(corr_gate, dfly_cat_, dfly_ffa_, hidden, 1, 2 * hidden);
        DenseMatmulN(corr_up, dfly_cat_, dfly_ffb_, hidden, 1, 2 * hidden);
        CheckKernel(hy4_swiglu_clamp(
                        dfly_ffa_, dfly_ffb_, dfly_ffc_, hidden,
                        std::numeric_limits<float>::infinity()),
                    "dfly corr swiglu");
      }
      if (!(step6_dfly && dfly_gemv &&
            (corr_down.type == GgmlType::kQ8_0 ||
             corr_down.type == GgmlType::kQ4_K) &&
            hy4_gemv_add(static_cast<int>(corr_down.type), corr_down.data,
                         dfly_ffc_, hs, dfly_hk_, hidden, hidden, 1u,
                         gemv_scratch_, nullptr) == 0)) {
        DenseMatmulN(corr_down, dfly_ffc_, dfly_hk_, hidden, 1, hidden);
        CheckKernel(hy4_add_rows(dfly_hk_, hs, hidden), "dfly corr add");
      }
      {
        std::FILE* flag = std::fopen("/tmp/hy4-dfly-dump", "r");
        if (flag != nullptr) {
          std::fclose(flag);
          DumpBuffer("/tmp/dfly.prev" + std::to_string(k), dfly_y_, hidden);
          DumpBuffer("/tmp/dfly.cat" + std::to_string(k), dfly_cat_,
                     2 * hidden);
        }
      }
      if (dfly_corr_attn_ && corr_layer != nullptr) {
        Check(hipMemcpyAsync(
                  dfly_corr_in_ + static_cast<std::size_t>(k) * 2 * hidden,
                  dfly_cat_,
                  static_cast<std::size_t>(2 * hidden) * sizeof(float),
                  hipMemcpyDeviceToDevice, nullptr),
              "dfly corr block in");
        DflyCorrRow(*corr_layer, dfly_cat_, dfly_corr_in_, corr_pos + k,
                    corr_pos, k, corr_sel, base, dfly_hk_);
      }
      if (dfly_conf_enabled_)
        DenseMatmulN(dfly_conf_w_, dfly_hk_, slot_conf + (k - 1), 1, 1, hidden);
      if (early_cut && dfly_conf_enabled_) {
        if (tp_dfly_head) {
          if (rank_ != 0) {
            Check(hipMemsetAsync(slot_conf + (k - 1), 0, sizeof(float),
                                 nullptr),
                  "dfly conf clear");
          }
          AllReduce(slot_conf + (k - 1), 1, kArSync);
        }
        float confidence = 0.0F;
        Check(hipMemcpy(&confidence, slot_conf + (k - 1), sizeof(confidence),
                        hipMemcpyDeviceToHost),
              "dfly slot confidence");
        accept *= 1.0F / (1.0F + std::exp(-(confidence + dfly_conf_b_)));
        if (accept < min_accept) break;
      }
      HeadArgmaxRows(head, dfly_hk_, dfly_logits_, head_rows, 1, hidden,
                     slot_token + (k - 1), tp_dfly_head);
      if (corr_dump) {
        DumpBuffer("/tmp/dfly.h" + std::to_string(k), dfly_hk_, hidden);
        DumpBuffer("/tmp/dfly.logits" + std::to_string(k), dfly_logits_,
                   config_.vocab_size);
      }
      ++drafted;
    }
    std::vector<float> slot_host(2 * dfly_block_);
    Check(hipMemcpy(slot_host.data(), dfly_slot_out_,
                    slot_host.size() * sizeof(float), hipMemcpyDeviceToHost),
          "dfly slots");
    const std::int32_t* slot_token_host =
        reinterpret_cast<const std::int32_t*>(slot_host.data() + dfly_block_);
    if (corr_dump && dfly_corr_attn_) {
      DumpBuffer("/tmp/dfly.corr_in", dfly_corr_in_,
                 static_cast<std::size_t>(dfly_block_) * 2 * hidden);
      if (FILE* tf = std::fopen("/tmp/dfly.tokens", "wb")) {
        std::fwrite(slot_host.data() + dfly_block_, sizeof(std::int32_t),
                    dfly_block_, tf);
        std::fclose(tf);
      }
    }
    if (early_cut) {
      for (std::uint32_t k = 0; k < drafted; ++k) {
        drafts.push_back(slot_token_host[k]);
      }
    } else {
      for (std::uint32_t k = 1; k <= count; ++k) {
        if (!no_conf && dfly_conf_enabled_) {
          accept *= 1.0F / (1.0F + std::exp(-(slot_host[k - 1] + dfly_conf_b_)));
          if (accept < min_accept) break;
        }
        drafts.push_back(slot_token_host[k - 1]);
      }
    }
    if (dfly_timing) {
      const auto t3 = std::chrono::steady_clock::now();
      const auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
      };
      std::fprintf(stderr,
                   "[dfly] fuse=%.1f layers=%.1f slots=%.1f total=%.1fms "
                   "drafts=%zu\n",
                   ms(dfly_t0, dfly_t1), ms(dfly_t1, dfly_t2),
                   ms(dfly_t2, t3), ms(dfly_t0, t3), drafts.size());
    }
    return drafts;
  }

  bool DflyDraftTree(State& state, int anchor, std::uint32_t count,
                     float min_accept, DraftTree* tree,
                     bool* out_tp_synced = nullptr,
                     bool allow_pld_bypass = false,
                     bool* out_pld_bypass = nullptr) {
    if (out_tp_synced != nullptr) *out_tp_synced = false;
    if (out_pld_bypass != nullptr) *out_pld_bypass = false;
    tree->tokens = {anchor};
    tree->parents = {-1};
    RebuildDraftTreeMeta(tree);
    if (!dfly_loaded_ || dfly_corr_attn_ || count == 0u) return false;
    DflySingleCtx ctx{};
    if (!PrepareDflyBlock(state, anchor, count, false, &ctx)) return false;
    count = ctx.count;
    if (count == 0u) return false;

    const std::uint32_t hidden = config_.hidden_size;
    DeviceTensor head = DflyHead();
    std::uint32_t head_rows = head.rows;
    if (const char* v = std::getenv("HY4_DFLY_HEAD_ROWS")) {
      head_rows = std::min<std::uint32_t>(
          head_rows, static_cast<std::uint32_t>(std::atoi(v)));
    }
    if (std::FILE* f = std::fopen("/tmp/hy4-dfly-head-rows", "r")) {
      unsigned file_rows = 0;
      if (std::fscanf(f, "%u", &file_rows) == 1 && file_rows != 0) {
        head_rows = std::min<std::uint32_t>(head_rows, file_rows);
      }
      std::fclose(f);
    }
    head.rows = head_rows;
    const bool tp_dfly_head = comm_ && comm_->world_size() == 2 &&
                              (head_rows % 2 == 0) &&
                              !Hy4FileExists("/tmp/hy4-no-tp-head");

    std::uint32_t max_tree_nodes = 12u;
    if (const char* v = std::getenv("HY4_TREE_MAX_NODES")) {
      const int parsed = std::atoi(v);
      if (parsed >= 2) max_tree_nodes = static_cast<std::uint32_t>(parsed);
    }
    if (std::FILE* f = std::fopen("/tmp/hy4-tree-max-nodes", "r")) {
      unsigned v = 0;
      if (std::fscanf(f, "%u", &v) == 1 && v >= 2u) max_tree_nodes = v;
      std::fclose(f);
    }
    max_tree_nodes = std::min<std::uint32_t>(max_tree_nodes, kMaxTreeNodes);

    std::uint32_t max_frontier = 4u;
    if (const char* v = std::getenv("HY4_TREE_MAX_FRONTIER")) {
      const int parsed = std::atoi(v);
      if (parsed >= 1) max_frontier = static_cast<std::uint32_t>(parsed);
    }
    if (std::FILE* f = std::fopen("/tmp/hy4-tree-max-frontier", "r")) {
      unsigned v = 0;
      if (std::fscanf(f, "%u", &v) == 1 && v >= 1u) max_frontier = v;
      std::fclose(f);
    }
    max_frontier = std::min<std::uint32_t>(max_frontier, kMaxTreeFrontier);

    float branch_max_gap = 2.2F;
    if (const char* v = std::getenv("HY4_TREE_BRANCH_GAP")) {
      branch_max_gap = std::strtof(v, nullptr);
    }
    if (std::FILE* f = std::fopen("/tmp/hy4-tree-branch-gap", "r")) {
      float v = 0.0F;
      if (std::fscanf(f, "%f", &v) == 1) branch_max_gap = v;
      std::fclose(f);
    }
    if (branch_max_gap < 0.0F) branch_max_gap = 0.0F;

    float branch_min_accept = 0.28F;
    if (const char* v = std::getenv("HY4_TREE_MIN_ACCEPT")) {
      branch_min_accept = std::strtof(v, nullptr);
    }
    if (std::FILE* f = std::fopen("/tmp/hy4-tree-min-accept", "r")) {
      float v = 0.0F;
      if (std::fscanf(f, "%f", &v) == 1) branch_min_accept = v;
      std::fclose(f);
    }
    branch_min_accept = std::max(0.0F, std::min(1.0F, branch_min_accept));

    bool no_conf =
        min_accept <= 0.0F || Hy4FileExists("/tmp/hy4-dfly-no-conf");

    struct FrontierNode {
      std::uint32_t node_idx;
      int token;
      float path_accept;
    };
    std::vector<FrontierNode> frontier = {{0u, anchor, 1.0F}};
    std::vector<std::int32_t> prev_host(kMaxTreeFrontier);
    std::vector<float> conf_host(8u, 0.0F);
    std::vector<std::int32_t> idx1(kMaxTreeFrontier, -1);
    std::vector<std::int32_t> idx2(kMaxTreeFrontier, -1);
    std::vector<float> val1(kMaxTreeFrontier, 0.0F);
    std::vector<float> val2(kMaxTreeFrontier, 0.0F);

    EnsureTreeScratch();
    const bool step9_dfly_sync =
        !NoStep9() && !NoStep9Dfly() && dfly_tree_pinned_ != nullptr;
    const bool step13_tree_sync = !NoStep13() && !NoStep13Dfly();
    const bool step15_tree_pld =
        !NoStep15() && !NoStep15Pld() && step13_tree_sync &&
        state.vision_prompt == nullptr && !state.HasVisionRope();
    std::uint32_t r0_pld_mode = 0u;
    std::uint32_t r0_pld_len = 0u;
    int r0_pld_toks[7] = {0, 0, 0, 0, 0, 0, 0};
    if (step15_tree_pld && rank_ == 0u && state.pld_cooldown == 0u) {
      SyncNgramIndex(state);
      const std::uint32_t want_k =
          (allow_pld_bypass && state.pld_streak >= 1u)
              ? std::min<std::uint32_t>(7u, std::max<std::uint32_t>(count, 7u))
              : std::min<std::uint32_t>(7u, count);
      std::vector<int> ng_cont;
      std::vector<int> ng_alt;
      std::uint32_t ng_mlen = 0u;
      LookupPromptNgram(state, std::span<const int>(&anchor, 1), want_k,
                        &ng_cont, &ng_mlen, &ng_alt);
      if (!ng_cont.empty()) {
        const bool high_conf =
            allow_pld_bypass && ng_alt.empty() && ng_cont.size() >= 4u &&
            (ng_mlen >= 10u || (ng_mlen >= 7u && state.pld_streak >= 1u));
        if (high_conf) {
          r0_pld_mode = 2u;
        } else if (ng_mlen >= 6u) {
          r0_pld_mode = 1u;
        }
        if (r0_pld_mode != 0u) {
          r0_pld_len = std::min<std::uint32_t>(
              7u, static_cast<std::uint32_t>(ng_cont.size()));
          for (std::uint32_t i = 0u; i < r0_pld_len; ++i) {
            r0_pld_toks[i] = ng_cont[i];
          }
        }
      }
    }
    const float k1_tok_sig = static_cast<float>(anchor);
    bool all_steps_tp = tp_dfly_head && comm_ && comm_->world_size() == 2;
    bool k1_anchor_verified = false;
    std::uint32_t sync_pld_mode = 0u;
    std::uint32_t sync_pld_len = 0u;
    int sync_pld_toks[7] = {0, 0, 0, 0, 0, 0, 0};

    for (std::uint32_t k = 1u; k <= count; ++k) {
      const std::uint32_t na = static_cast<std::uint32_t>(frontier.size());
      if (na == 0u || tree->tokens.size() >= max_tree_nodes) break;
      if (!tp_dfly_head) all_steps_tp = false;
      for (std::uint32_t j = 0u; j < na; ++j) {
        prev_host[j] = frontier[j].token;
        if (dfly_prev_pinned_ != nullptr) {
          dfly_prev_pinned_[j] = frontier[j].token;
        }
      }
      if (dfly_prev_pinned_ != nullptr) {
        Check(hipMemcpyAsync(dfly_prev_tokens_, dfly_prev_pinned_,
                             na * sizeof(std::int32_t), hipMemcpyHostToDevice,
                             nullptr),
              "dfly tree prev tokens");
      } else {
        Check(hipMemcpy(dfly_prev_tokens_, prev_host.data(),
                        na * sizeof(std::int32_t), hipMemcpyHostToDevice),
              "dfly tree prev tokens");
      }
      CheckKernel(hy4_dfly_slot_prep_batch(
                      dfly_xn_, token_embd_.data, TypeCode(token_embd_.type),
                      config_.vocab_size, dfly_corr_hnorm_.as<float>(),
                      dfly_corr_enorm_.as<float>(), dfly_prev_tokens_, nullptr,
                      na, dfly_block_, k, hidden, config_.rms_eps,
                      dfly_hs_batch_, dfly_cat_batch_),
                  "dfly tree slot prep");
      const DeviceTensor& corr_gate = DflyCorrGate();
      const DeviceTensor& corr_up = DflyCorrUp();
      const DeviceTensor& corr_down = DflyCorrDown();
      if (std::getenv("HY4_NO_GEMV_DENSE") == nullptr &&
          !Hy4FileExists("/tmp/hy4-no-gemv-dense") &&
          corr_gate.type == corr_up.type &&
          (corr_gate.type == GgmlType::kQ8_0 ||
           corr_gate.type == GgmlType::kQ4_K) &&
          hy4_gemv_swiglu(static_cast<int>(corr_gate.type), corr_gate.data,
                          corr_up.data, dfly_cat_batch_, dfly_ffc_, hidden,
                          2u * hidden, 0.0F, na, gemv_scratch_, nullptr) == 0) {
      } else {
        DenseMatmulN(corr_gate, dfly_cat_batch_, dfly_ffa_, hidden, na,
                     2u * hidden);
        DenseMatmulN(corr_up, dfly_cat_batch_, dfly_ffb_, hidden, na,
                     2u * hidden);
        CheckKernel(hy4_swiglu_clamp(
                        dfly_ffa_, dfly_ffb_, dfly_ffc_,
                        static_cast<std::uint64_t>(na) * hidden,
                        std::numeric_limits<float>::infinity()),
                    "dfly tree corr swiglu");
      }
      if (!(ctx.step6_dfly && ctx.dfly_gemv &&
            (corr_down.type == GgmlType::kQ8_0 ||
             corr_down.type == GgmlType::kQ4_K) &&
            hy4_gemv_add(static_cast<int>(corr_down.type), corr_down.data,
                         dfly_ffc_, dfly_hs_batch_, dfly_hk_batch_, hidden,
                         hidden, na, gemv_scratch_, nullptr) == 0)) {
        DenseMatmulN(corr_down, dfly_ffc_, dfly_hk_batch_, hidden, na, hidden);
        CheckKernel(hy4_add_rows(dfly_hk_batch_, dfly_hs_batch_,
                                 static_cast<std::uint64_t>(na) * hidden),
                    "dfly tree corr add");
      }
      float max_f_accept = 0.0F;
      for (std::uint32_t j = 0u; j < na; ++j) {
        max_f_accept = std::max(max_f_accept, frontier[j].path_accept);
      }
      struct Survivor {
        std::uint32_t fidx;
        float accept;
      };
      std::vector<Survivor> surv;
      surv.reserve(na);

      const bool fuse_slot =
          step9_dfly_sync && tp_dfly_head && comm_ &&
          comm_->world_size() == 2 && (head_rows % 2 == 0) &&
          !Hy4FileExists("/tmp/hy4-no-tp-head") &&
          (k == 1u || no_conf || !dfly_conf_enabled_ ||
           (!NoStep14() && !NoStep14Head()) ||
           max_f_accept >= min_accept * 1.35F);
      if (fuse_slot) {
        const std::uint32_t k1_extra = step13_tree_sync ? 18u : 7u;
        const std::uint32_t extra =
            (k == 1u) ? k1_extra : ((!no_conf && dfly_conf_enabled_) ? na : 0u);
        EnsureHeadTpScratch(na + 4u);
        const std::uint32_t local_rows = head_rows / 2u;
        const std::size_t row_bytes = RowBytes(head.type, hidden);
        DeviceTensor local = head;
        local.data = static_cast<char*>(head.data) +
                     static_cast<std::size_t>(rank_) * local_rows * row_bytes;
        local.rows = local_rows;
        if (hy4_head_top2(static_cast<int>(local.type), local.data,
                          dfly_hk_batch_, local_rows, na, hidden, nullptr,
                          nullptr, nullptr, nullptr, head_tp_buf_, rank_,
                          nullptr) != 0) {
          throw std::runtime_error("hy4_head_top2 tp failed");
        }
        float* tail = head_tp_buf_ + 8u * na;
        if (k == 1u) {
          if (dfly_conf_enabled_ && rank_ == 0u) {
            DenseMatmulN(dfly_conf_w_, dfly_hk_batch_, tail, 1u, 1u, hidden);
          } else if (rank_ == 0u) {
            Check(hipMemsetAsync(tail, 0, sizeof(float), nullptr),
                  "dfly tree conf0 zero");
          }
          float* ctrl_pin =
              dfly_tree_pinned_ + 8u * kMaxTreeFrontier + kMaxTreeFrontier;
          if (rank_ == 0u) {
            ctrl_pin[0] = min_accept;
            ctrl_pin[1] = no_conf ? 1.0F : 0.0F;
            ctrl_pin[2] = static_cast<float>(max_tree_nodes);
            ctrl_pin[3] = static_cast<float>(max_frontier);
            ctrl_pin[4] = branch_max_gap;
            ctrl_pin[5] = branch_min_accept;
            if (step13_tree_sync) {
              ctrl_pin[6] = k1_tok_sig;
              ctrl_pin[7] = 0.0F;
              ctrl_pin[8] = static_cast<float>(r0_pld_mode);
              ctrl_pin[9] = static_cast<float>(r0_pld_len);
              for (std::uint32_t pi = 0u; pi < 7u; ++pi) {
                ctrl_pin[10u + pi] = static_cast<float>(r0_pld_toks[pi]);
              }
            }
            Check(hipMemcpyAsync(tail + 1, ctrl_pin,
                                 (k1_extra - 1u) * sizeof(float),
                                 hipMemcpyHostToDevice, nullptr),
                  "dfly tree ctrl upload");
          } else if (step13_tree_sync) {
            for (std::uint32_t c = 0u; c < k1_extra; ++c) ctrl_pin[c] = 0.0F;
            ctrl_pin[8] = k1_tok_sig;
            Check(hipMemcpyAsync(tail, ctrl_pin, k1_extra * sizeof(float),
                                 hipMemcpyHostToDevice, nullptr),
                  "dfly tree ctrl r1 upload");
          } else {
            Check(hipMemsetAsync(tail, 0, 7u * sizeof(float), nullptr),
                  "dfly tree ctrl clear");
          }
        } else if (extra > 0u) {
          if (rank_ == 0u) {
            DenseMatmulN(dfly_conf_w_, dfly_hk_batch_, tail, 1u, na, hidden);
          } else {
            Check(hipMemsetAsync(tail, 0, na * sizeof(float), nullptr),
                  "dfly tree conf clear");
          }
        }
        AllReduce(head_tp_buf_, 8u * na + extra, kArLogits);
        Check(hipMemcpy(dfly_tree_pinned_, head_tp_buf_,
                        (8u * na + extra) * sizeof(float),
                        hipMemcpyDeviceToHost),
              "dfly tree fused host");
        const float* tail_host = dfly_tree_pinned_ + 8u * na;
        if (k == 1u) {
          conf_host[0] = tail_host[0];
          min_accept = tail_host[1];
          no_conf = tail_host[2] >= 0.5F;
          max_tree_nodes = std::max<std::uint32_t>(
              2u,
              std::min<std::uint32_t>(
                  kMaxTreeNodes, static_cast<std::uint32_t>(tail_host[3] + 0.5F)));
          max_frontier = std::max<std::uint32_t>(
              1u,
              std::min<std::uint32_t>(
                  kMaxTreeFrontier,
                  static_cast<std::uint32_t>(tail_host[4] + 0.5F)));
          branch_max_gap = std::max(0.0F, tail_host[5]);
          branch_min_accept = std::max(0.0F, std::min(1.0F, tail_host[6]));
          if (step13_tree_sync) {
            const int a0 =
                tail_host[7] >= 0.0F ? static_cast<int>(tail_host[7] + 0.5F) : -1;
            const int a1 =
                tail_host[8] >= 0.0F ? static_cast<int>(tail_host[8] + 0.5F) : -2;
            k1_anchor_verified = (a0 == a1 && a0 >= 0);
            sync_pld_mode = tail_host[9] >= 0.0F
                                ? static_cast<std::uint32_t>(tail_host[9] + 0.5F)
                                : 0u;
            sync_pld_len = std::min<std::uint32_t>(
                7u, tail_host[10] >= 0.0F
                        ? static_cast<std::uint32_t>(tail_host[10] + 0.5F)
                        : 0u);
            for (std::uint32_t pi = 0u; pi < sync_pld_len; ++pi) {
              sync_pld_toks[pi] =
                  tail_host[11u + pi] >= 0.0F
                      ? static_cast<int>(tail_host[11u + pi] + 0.5F)
                      : 0;
            }
            if (k1_anchor_verified && sync_pld_mode == 2u &&
                sync_pld_len >= 4u) {
              tree->tokens = {anchor};
              tree->parents = {-1};
              for (std::uint32_t pi = 0u; pi < sync_pld_len; ++pi) {
                const std::int32_t par =
                    static_cast<std::int32_t>(tree->tokens.size() - 1u);
                tree->tokens.push_back(sync_pld_toks[pi]);
                tree->parents.push_back(par);
              }
              if (out_pld_bypass != nullptr) *out_pld_bypass = true;
              break;
            }
          }
        } else if (extra > 0u) {
          for (std::uint32_t j = 0u; j < na; ++j) conf_host[j] = tail_host[j];
        }
        for (std::uint32_t j = 0u; j < na; ++j) {
          float a = frontier[j].path_accept;
          if (!no_conf && dfly_conf_enabled_) {
            a *= 1.0F / (1.0F + std::exp(-(conf_host[j] + dfly_conf_b_)));
            if (a < min_accept) continue;
          }
          surv.push_back({j, a});
        }
        if (surv.empty()) break;
        auto dec = [](float f, std::int32_t off) -> std::int32_t {
          return f >= 0.0F ? static_cast<std::int32_t>(f + 0.5F) + off : -1;
        };
        const float* tp = dfly_tree_pinned_;
        for (std::uint32_t t = 0u; t < na; ++t) {
          float v1 = -std::numeric_limits<float>::infinity();
          float v2 = -std::numeric_limits<float>::infinity();
          std::int32_t i1 = -1;
          std::int32_t i2 = -1;
          Top2HostMerge(v1, i1, v2, i2, tp[0u * na + t],
                        dec(tp[1u * na + t], 0));
          Top2HostMerge(v1, i1, v2, i2, tp[2u * na + t],
                        dec(tp[3u * na + t], 0));
          Top2HostMerge(v1, i1, v2, i2, tp[4u * na + t],
                        dec(tp[5u * na + t], static_cast<std::int32_t>(local_rows)));
          Top2HostMerge(v1, i1, v2, i2, tp[6u * na + t],
                        dec(tp[7u * na + t], static_cast<std::int32_t>(local_rows)));
          idx1[t] = i1;
          val1[t] = v1;
          idx2[t] = i2;
          val2[t] = v2;
        }
      } else {
        if (k == 1u && tp_dfly_head) {
          if (dfly_conf_enabled_ && rank_ == 0u) {
            DenseMatmulN(dfly_conf_w_, dfly_hk_batch_, dfly_conf_batch_, 1u, 1u,
                         hidden);
          } else if (rank_ == 0u) {
            Check(hipMemsetAsync(dfly_conf_batch_, 0, sizeof(float), nullptr),
                  "dfly tree conf0 zero");
          }
          if (rank_ == 0u) {
            const float ctrl[6] = {
                min_accept,
                no_conf ? 1.0F : 0.0F,
                static_cast<float>(max_tree_nodes),
                static_cast<float>(max_frontier),
                branch_max_gap,
                branch_min_accept};
            Check(hipMemcpy(dfly_conf_batch_ + 1, ctrl, sizeof(ctrl),
                            hipMemcpyHostToDevice),
                  "dfly tree ctrl upload");
          } else {
            Check(hipMemsetAsync(dfly_conf_batch_, 0, 7u * sizeof(float),
                                 nullptr),
                  "dfly tree ctrl clear");
          }
          AllReduce(dfly_conf_batch_, 7u, kArSync);
          Check(hipMemcpy(conf_host.data(), dfly_conf_batch_, 7u * sizeof(float),
                          hipMemcpyDeviceToHost),
                "dfly tree ctrl host");
          min_accept = conf_host[1];
          no_conf = conf_host[2] >= 0.5F;
          max_tree_nodes = std::max<std::uint32_t>(
              2u, std::min<std::uint32_t>(
                      kMaxTreeNodes, static_cast<std::uint32_t>(conf_host[3] + 0.5F)));
          max_frontier = std::max<std::uint32_t>(
              1u, std::min<std::uint32_t>(
                      kMaxTreeFrontier,
                      static_cast<std::uint32_t>(conf_host[4] + 0.5F)));
          branch_max_gap = std::max(0.0F, conf_host[5]);
          branch_min_accept = std::max(0.0F, std::min(1.0F, conf_host[6]));
        } else if (!no_conf && dfly_conf_enabled_) {
          if (!tp_dfly_head || rank_ == 0u) {
            DenseMatmulN(dfly_conf_w_, dfly_hk_batch_, dfly_conf_batch_, 1u, na,
                         hidden);
          } else {
            Check(hipMemsetAsync(dfly_conf_batch_, 0, na * sizeof(float), nullptr),
                  "dfly tree conf clear");
          }
          if (tp_dfly_head) AllReduce(dfly_conf_batch_, na, kArSync);
          Check(hipMemcpy(conf_host.data(), dfly_conf_batch_, na * sizeof(float),
                          hipMemcpyDeviceToHost),
                "dfly tree conf host");
        }

        for (std::uint32_t j = 0u; j < na; ++j) {
          float a = frontier[j].path_accept;
          if (!no_conf && dfly_conf_enabled_) {
            a *= 1.0F / (1.0F + std::exp(-(conf_host[j] + dfly_conf_b_)));
            if (a < min_accept) continue;
          }
          surv.push_back({j, a});
        }
        if (surv.empty()) break;

        HeadTop2Rows(head, dfly_hk_batch_, dfly_logits_batch_, head_rows, na,
                     hidden, idx1.data(), val1.data(), idx2.data(), val2.data(),
                     tp_dfly_head);
      }

      std::sort(surv.begin(), surv.end(), [](const Survivor& a, const Survivor& b) {
        if (a.accept != b.accept) return a.accept > b.accept;
        return a.fidx < b.fidx;
      });
      std::vector<FrontierNode> next_frontier;
      next_frontier.reserve(max_frontier);
      struct SecCand {
        std::uint32_t parent_node;
        int tok2;
        float gap;
        float branch_accept;
        std::uint32_t fidx;
      };
      std::vector<SecCand> secs;
      for (const auto& sv : surv) {
        if (tree->tokens.size() >= max_tree_nodes) break;
        const std::uint32_t j = sv.fidx;
        const std::uint32_t parent = frontier[j].node_idx;
        const int t1 = idx1[j];
        if (t1 < 0) continue;
        const std::uint32_t c1 =
            static_cast<std::uint32_t>(tree->tokens.size());
        tree->tokens.push_back(t1);
        tree->parents.push_back(static_cast<std::int32_t>(parent));
        if (next_frontier.size() < max_frontier) {
          next_frontier.push_back({c1, t1, sv.accept});
        }
        const int t2 = idx2[j];
        const float gap = val1[j] - val2[j];
        if (t2 >= 0 && t2 != t1 && gap <= branch_max_gap &&
            sv.accept >= branch_min_accept) {
          const float w2 = std::exp(-std::max(0.0F, gap));
          secs.push_back({parent, t2, gap, sv.accept * w2, j});
        }
      }
      std::sort(secs.begin(), secs.end(),
                [](const SecCand& a, const SecCand& b) {
                  if (a.gap != b.gap) return a.gap < b.gap;
                  if (a.branch_accept != b.branch_accept) {
                    return a.branch_accept > b.branch_accept;
                  }
                  return a.fidx < b.fidx;
                });
      for (const auto& sc : secs) {
        if (tree->tokens.size() >= max_tree_nodes ||
            next_frontier.size() >= max_frontier) {
          break;
        }
        const std::uint32_t c2 =
            static_cast<std::uint32_t>(tree->tokens.size());
        tree->tokens.push_back(sc.tok2);
        tree->parents.push_back(static_cast<std::int32_t>(sc.parent_node));
        next_frontier.push_back({c2, sc.tok2, sc.branch_accept});
      }
      frontier.swap(next_frontier);
    }
    if (k1_anchor_verified && sync_pld_mode == 1u && sync_pld_len > 0u) {
      const std::uint32_t graft_cap = std::min<std::uint32_t>(8u, max_tree_nodes);
      if (tree->tokens.size() < graft_cap) {
        bool dfly_agrees_root = false;
        for (std::uint32_t u = 1u; u < tree->tokens.size(); ++u) {
          if (tree->parents[u] == 0 && tree->tokens[u] == sync_pld_toks[0]) {
            dfly_agrees_root = true;
            break;
          }
        }
        if (dfly_agrees_root) {
          std::uint32_t cur_p = 0u;
          const std::uint32_t lim = std::min<std::uint32_t>(count, sync_pld_len);
          for (std::uint32_t d = 0u; d < lim; ++d) {
            const int want_tok = sync_pld_toks[d];
            std::int32_t found = -1;
            for (std::uint32_t u = cur_p + 1u; u < tree->tokens.size(); ++u) {
              if (tree->parents[u] == static_cast<std::int32_t>(cur_p) &&
                  tree->tokens[u] == want_tok) {
                found = static_cast<std::int32_t>(u);
                break;
              }
            }
            if (found >= 0) {
              cur_p = static_cast<std::uint32_t>(found);
              continue;
            }
            if (tree->tokens.size() >= graft_cap) break;
            const std::uint32_t nu =
                static_cast<std::uint32_t>(tree->tokens.size());
            tree->tokens.push_back(want_tok);
            tree->parents.push_back(static_cast<std::int32_t>(cur_p));
            cur_p = nu;
          }
        }
      }
    }
    RebuildDraftTreeMeta(tree);
    if (out_tp_synced != nullptr) {
      *out_tp_synced = step13_tree_sync && all_steps_tp && k1_anchor_verified;
    }
    if (ctx.timing) {
      const auto t3 = std::chrono::steady_clock::now();
      const auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
      };
      std::fprintf(stderr,
                   "[dfly-tree] fuse=%.1f layers=%.1f slots=%.1f total=%.1fms "
                   "nodes=%zu depth=%u branch=%d\n",
                   ms(ctx.t0, ctx.t1), ms(ctx.t1, ctx.t2), ms(ctx.t2, t3),
                   ms(ctx.t0, t3), tree->tokens.size(), tree->max_depth,
                   tree->has_branch ? 1 : 0);
    }
    return true;
  }

  bool DflyDraftBatch(std::span<State*> states, std::span<const int> anchors,
                      std::span<const std::uint32_t> counts,
                      std::span<std::vector<int>> drafts, float min_accept,
                      bool* out_tp_synced = nullptr) {
    if (out_tp_synced != nullptr) *out_tp_synced = false;
    const std::uint32_t ns = static_cast<std::uint32_t>(states.size());
    if (!dfly_loaded_ || ns == 0 || ns > kDflyMaxSessions ||
        anchors.size() != ns || counts.size() != ns || drafts.size() != ns) {
      return false;
    }
    for (auto& d : drafts) d.clear();
    const auto why = [&](const char* reason) {
      if (std::FILE* f = std::fopen("/tmp/hy4-dfly-batch-fail", "r")) {
        std::fclose(f);
        std::fprintf(stderr, "[dfly-batch-fail] reason=%s ns=%u\n", reason, ns);
      }
      return false;
    };
    // The caller's width is a policy number (HY4_BATCH_SPEC_K, tuned for the
    // 5-layer block-8 drafter); a drafter with a smaller block is served by
    // fewer drafts rather than by none at all.
    std::vector<std::uint32_t> capped(ns);
    std::uint32_t max_count = 0;
    for (std::uint32_t s = 0; s < ns; ++s) {
      if (states[s]->spec_h == nullptr || !states[s]->spec_valid)
        return why(states[s]->spec_h == nullptr ? "no_spec_h" : "not_valid");
      capped[s] = std::min<std::uint32_t>(counts[s], dfly_block_ - 1);
      max_count = std::max(max_count, capped[s]);
    }
    if (max_count == 0) return true;
    const bool timing = std::getenv("HY4_DFLY_TIMING") != nullptr ||
                        Hy4FileExists("/tmp/hy4-dfly-timing");
    const auto t0 = std::chrono::steady_clock::now();
    constexpr std::uint32_t hidden = 3072, heads = 32, q_lora = 1024,
                           kv_lora = 512, head_v = 256, nope = 192, rot = 64,
                           latent = 576, inter = 9216, mask_token = 120009;
    const float base = config_.RopeThetaFor(0);
    const std::uint32_t N = ns * dfly_block_;
    const float scale = 1.0F / std::sqrt(static_cast<float>(256));

    const bool no_step15 = NoStep15();
    const bool no_step15_dfly = NoStep15Dfly();
    const bool dfly_gemv = std::getenv("HY4_NO_GEMV_DENSE") == nullptr &&
                           !Hy4FileExists("/tmp/hy4-no-gemv-dense");
    const bool step6_dfly =
        !NoStep6() && std::getenv("HY4_NO_DFLY_FAST") == nullptr &&
        !Hy4FileExists("/tmp/hy4-no-dfly-fast") && dfly_block_ == 8u &&
        ns <= 8u && dfly_q_abs_f16_ != nullptr &&
        dfly_block_kv_f16_ != nullptr && dfly_rope_pos_ != nullptr;
    const bool step15_batch_h2d =
        !no_step15 && !no_step15_dfly && ns <= kDflyMaxSessions &&
        N <= kDflyBatchRows && (hidden % 4u) == 0u && hidden <= 4096u;
    if (step15_batch_h2d) {
      EnsureDflyH2dScratch();
      for (std::uint32_t i = 0u; i < N; ++i) {
        dfly_h2d_pinned_->tokens[i] = mask_token;
      }
      for (std::uint32_t s = 0u; s < ns; ++s) {
        dfly_h2d_pinned_->tokens[s * dfly_block_] = anchors[s];
        dfly_h2d_pinned_->spec_h_ptrs[s] = states[s]->spec_h;
      }
      Check(hipMemcpyAsync(dfly_tokens_, dfly_h2d_pinned_->tokens,
                           static_cast<std::size_t>(N) * sizeof(std::int32_t),
                           hipMemcpyHostToDevice, nullptr),
            "dfly batch tokens async");
      Check(hipMemcpyAsync(dfly_spec_h_ptrs_dev_,
                           dfly_h2d_pinned_->spec_h_ptrs,
                           static_cast<std::size_t>(ns) * sizeof(const float*),
                           hipMemcpyHostToDevice, nullptr),
            "dfly batch spec_h ptrs async");
      if (step6_dfly) {
        for (std::uint32_t s = 0u; s < ns; ++s) {
          const std::uint32_t a =
              static_cast<std::uint32_t>(states[s]->tokens.size());
          const std::uint32_t rope_a = states[s]->TextRopePos(a);
          for (std::uint32_t b = 0u; b < dfly_block_; ++b) {
            dfly_h2d_pinned_->rope_pos[s * dfly_block_ + b] = rope_a + b;
          }
        }
        Check(hipMemcpyAsync(
                  dfly_rope_pos_, dfly_h2d_pinned_->rope_pos,
                  static_cast<std::size_t>(N) * sizeof(std::uint32_t),
                  hipMemcpyHostToDevice, nullptr),
              "dfly batch rope pos async");
      }
      Check(hipEventRecord(dfly_h2d_ev_, nullptr), "record dfly batch h2d ev");
      CheckKernel(hy4_embedding_batch(
                      token_embd_.data, TypeCode(token_embd_.type),
                      dfly_tokens_, N, config_.vocab_size, hidden, 1, dfly_x_),
                  "dfly batch embed");
      CheckKernel(hy4_dfly_fuse_prep_batch(
                      dfly_x_, dfly_spec_h_ptrs_dev_, nullptr,
                      dfly_fuse_enorm_.as<float>(),
                      dfly_fuse_hnorm_.as<float>(), dfly_cat_batch_, ns,
                      dfly_block_, hidden, config_.rms_eps, nullptr),
                  "dfly batch fuse prep step15");
      DenseMatmulN(dfly_fuse_eh_, dfly_cat_batch_, dfly_f_batch_, hidden, ns,
                   2 * hidden);
      CheckKernel(hy4_dfly_fuse_gate_batch(
                      dfly_x_, dfly_f_batch_, dfly_fuse_gate_.as<float>(), ns,
                      dfly_block_, hidden, nullptr),
                  "dfly batch fuse gate step15");
    } else {
      std::vector<std::int32_t> tokens(N, mask_token);
      for (std::uint32_t s = 0; s < ns; ++s) {
        tokens[s * dfly_block_] = anchors[s];
      }
      Check(hipMemcpy(dfly_tokens_, tokens.data(),
                      tokens.size() * sizeof(std::int32_t),
                      hipMemcpyHostToDevice),
            "dfly batch tokens");
      CheckKernel(hy4_embedding_batch(
                      token_embd_.data, TypeCode(token_embd_.type),
                      dfly_tokens_, N, config_.vocab_size, hidden, 1, dfly_x_),
                  "dfly batch embed");
      for (std::uint32_t s = 0; s < ns; ++s) {
        CheckKernel(hy4_rms_norm(dfly_x_ + static_cast<std::size_t>(s) *
                                                  dfly_block_ * hidden,
                                 dfly_fuse_enorm_.as<float>(),
                                 dfly_cat_batch_ +
                                     static_cast<std::size_t>(s) * 2 * hidden,
                                 1, hidden, config_.rms_eps),
                    "dfly batch fuse enorm");
        CheckKernel(hy4_rms_norm(
                        states[s]->spec_h, dfly_fuse_hnorm_.as<float>(),
                        dfly_cat_batch_ +
                            static_cast<std::size_t>(s) * 2 * hidden + hidden,
                        1, hidden, config_.rms_eps),
                    "dfly batch fuse hnorm");
      }
      DenseMatmulN(dfly_fuse_eh_, dfly_cat_batch_, dfly_f_batch_, hidden, ns,
                   2 * hidden);
      for (std::uint32_t s = 0; s < ns; ++s) {
        CheckKernel(
            hy4_mul_add(dfly_x_ + static_cast<std::size_t>(s) * dfly_block_ *
                                      hidden,
                        dfly_f_batch_ + static_cast<std::size_t>(s) * hidden,
                        dfly_fuse_gate_.as<float>(), hidden, hidden),
            "dfly batch fuse gate");
      }
      if (step6_dfly) {
        std::uint32_t rope_host[kDflyBatchRows];
        for (std::uint32_t s = 0; s < ns; ++s) {
          const std::uint32_t a =
              static_cast<std::uint32_t>(states[s]->tokens.size());
          const std::uint32_t rope_a = states[s]->TextRopePos(a);
          for (std::uint32_t b = 0; b < dfly_block_; ++b) {
            rope_host[s * dfly_block_ + b] = rope_a + b;
          }
        }
        Check(hipMemcpy(dfly_rope_pos_, rope_host,
                        static_cast<std::size_t>(N) * sizeof(std::uint32_t),
                        hipMemcpyHostToDevice),
              "dfly batch rope pos");
      }
    }
    const auto t1 = std::chrono::steady_clock::now();

    const auto& target_layers = dfly_taps_;
    const std::uint32_t max_sel = config_.indexer_top_k;
    // The attentive correction reads the last draft layer's context, once per
    // session and slot.
    const DflyLayer* corr_layer = nullptr;
    std::vector<const std::int32_t*> corr_sel_ptr(kDflyMaxSessions, nullptr);
    std::vector<std::uint32_t> corr_sel_n(kDflyMaxSessions, 0);
    std::vector<std::uint32_t> corr_sel_pos(kDflyMaxSessions, 0);
    std::uint32_t corr_kv_layer = 0;
    bool dfly_batch_xn_ready = false;
    bool dfly_batch_xn_f16_ready = false;
    bool dfly_batch_final_ready = false;
    const bool step13_batch_norm =
        !NoStep13() && !NoStep13Dfly() && (hidden % 4u) == 0u &&
        hidden <= 4096u;
    for (std::uint32_t li = 0; li < DflyLayerCount(); ++li) {
      const DflyLayer& l = dfly_layers_[li];
      const std::uint32_t tl = target_layers[li];
      const int tap_slot = DflyTapSlot(tl);
      if (step6_dfly && !l.moe && l.q_b.type == GgmlType::kQ8_0 &&
          l.wk_b.type == GgmlType::kQ8_0 && l.wv_b.type == GgmlType::kQ8_0 &&
          l.gate.type == GgmlType::kQ8_0 && l.o.type == GgmlType::kQ8_0 &&
          l.ffn_gate.type == GgmlType::kQ8_0 &&
          l.ffn_up.type == GgmlType::kQ8_0 &&
          l.ffn_down.type == GgmlType::kQ8_0) {
        const bool tp_dfly =
            std::getenv("HY4_NO_TP_DFLY") == nullptr &&
            !Hy4FileExists("/tmp/hy4-no-tp-dfly") && comm_ &&
            comm_->world_size() == 2 && !l.o_tp.empty() &&
            !l.ffn_down_tp.empty();
        const std::uint32_t cur_heads = tp_dfly ? (heads / 2u) : heads;
        const std::uint32_t head_begin = tp_dfly ? (rank_ * cur_heads) : 0u;
        const std::uint32_t cur_inter = tp_dfly ? (dfly_inter_ / 2u) : dfly_inter_;
        const std::uint32_t inter_begin = tp_dfly ? (rank_ * cur_inter) : 0u;

        DeviceTensor q_b_cur = l.q_b;
        q_b_cur.rows = cur_heads * 256u;
        q_b_cur.data = static_cast<char*>(l.q_b.data) +
                       static_cast<std::size_t>(head_begin) * 256u *
                           RowBytes(l.q_b.type, q_lora);
        const void* wk_b_ptr = static_cast<const char*>(l.wk_b.data) +
                               static_cast<std::size_t>(head_begin) * kv_lora *
                                   RowBytes(l.wk_b.type, nope);
        const void* wv_b_ptr = static_cast<const char*>(l.wv_b.data) +
                               static_cast<std::size_t>(head_begin) * head_v *
                                   RowBytes(l.wv_b.type, kv_lora);
        const float* sinks_ptr = l.sinks.as<float>() + head_begin;
        DeviceTensor gate_cur = l.gate;
        gate_cur.rows = cur_heads * head_v;
        gate_cur.data = static_cast<char*>(l.gate.data) +
                        static_cast<std::size_t>(head_begin) * head_v *
                            RowBytes(l.gate.type, hidden);
        const DeviceTensor& o_cur = tp_dfly ? l.o_tp : l.o;
        DeviceTensor ffn_gate_cur = l.ffn_gate;
        ffn_gate_cur.rows = cur_inter;
        ffn_gate_cur.data = static_cast<char*>(l.ffn_gate.data) +
                            static_cast<std::size_t>(inter_begin) *
                                RowBytes(l.ffn_gate.type, hidden);
        DeviceTensor ffn_up_cur = l.ffn_up;
        ffn_up_cur.rows = cur_inter;
        ffn_up_cur.data = static_cast<char*>(l.ffn_up.data) +
                          static_cast<std::size_t>(inter_begin) *
                              RowBytes(l.ffn_up.type, hidden);
        const DeviceTensor& ffn_down_cur = tp_dfly ? l.ffn_down_tp : l.ffn_down;

        const void* dfly_xn_f16 = nullptr;
        if (dfly_batch_xn_ready) {
          dfly_xn_f16 = dfly_batch_xn_f16_ready
                            ? b_norm_f16_
                            : ConvertFp16Once(dfly_xn_, &b_norm_f16_,
                                              &b_norm_f16_cap_, N, hidden);
          dfly_batch_xn_ready = false;
          dfly_batch_xn_f16_ready = false;
        } else if (step13_batch_norm && N >= 9u && up16_enabled_ &&
                   hidden % 256u == 0u) {
          dfly_xn_f16 = EnsureFp16Buf(&b_norm_f16_, &b_norm_f16_cap_,
                                      static_cast<std::size_t>(N) * hidden);
          CheckKernel(hy4_rms_norm_f16(dfly_x_, l.attn_norm.as<float>(),
                                       dfly_xn_, b_norm_f16_, N, hidden,
                                       config_.rms_eps),
                      "dfly batch attn norm f16");
        } else {
          CheckKernel(hy4_rms_norm(dfly_x_, l.attn_norm.as<float>(), dfly_xn_, N,
                                   hidden, config_.rms_eps),
                      "dfly batch attn norm");
          dfly_xn_f16 =
              ConvertFp16Once(dfly_xn_, &b_norm_f16_, &b_norm_f16_cap_, N, hidden);
        }
        const bool qk_gemv =
            N <= 8u && dfly_gemv && l.q_a.type == GgmlType::kQ8_0 &&
            l.kv_a.type == GgmlType::kQ8_0 &&
            hy4_gemv_pair(static_cast<int>(l.q_a.type), l.q_a.data, dfly_qr_,
                          q_lora, l.kv_a.data, dfly_kva_, latent, dfly_xn_,
                          hidden, N, gemv_scratch_, nullptr) == 0;
        const bool qk_f16 =
            !qk_gemv && N >= 9u && N <= 128u && dfly_xn_f16 != nullptr &&
            l.q_a.type == l.kv_a.type &&
            (l.q_a.type == GgmlType::kQ8_0 || l.q_a.type == GgmlType::kQ4_K ||
             l.q_a.type == GgmlType::kQ6_K) &&
            std::getenv("HY4_NO_F16_DENSE") == nullptr &&
            !Hy4FileExists("/tmp/hy4-no-f16-dense-mid") &&
            hy4_f16_dense_pair(static_cast<int>(l.q_a.type), l.q_a.data,
                               dfly_qr_, q_lora, l.kv_a.data, dfly_kva_, latent,
                               dfly_xn_f16, N, hidden, 1u, nullptr) == 0;
        if (!qk_gemv && !qk_f16) {
          DenseMatmulN(l.q_a, dfly_xn_, dfly_qr_, q_lora, N, hidden, nullptr,
                       dfly_xn_f16);
          DenseMatmulN(l.kv_a, dfly_xn_, dfly_kva_, latent, N, hidden, nullptr,
                       dfly_xn_f16);
        }
        const void* qr_f16 = nullptr;
        if (step13_batch_norm && N >= 9u && up16_enabled_ &&
            (q_lora % 256u) == 0u) {
          qr_f16 = EnsureFp16Buf(&b_qr_norm_f16_, &b_qr_norm_f16_cap_,
                                 static_cast<std::size_t>(N) * q_lora);
          CheckKernel(hy4_rms_norm_f16(dfly_qr_, l.q_a_norm.as<float>(),
                                       dfly_qr_, b_qr_norm_f16_, N, q_lora,
                                       config_.rms_eps),
                      "dfly batch q norm f16");
        } else {
          CheckKernel(hy4_rms_norm(dfly_qr_, l.q_a_norm.as<float>(), dfly_qr_, N,
                                   q_lora, config_.rms_eps),
                      "dfly batch q norm");
          qr_f16 = ConvertFp16Once(dfly_qr_, &b_qr_norm_f16_, &b_qr_norm_f16_cap_,
                                   N, q_lora);
        }
        DenseMatmulN(q_b_cur, dfly_qr_, dfly_q_, cur_heads * 256u, N, q_lora,
                     nullptr, qr_f16);
        CheckKernel(hy4_dfly_kv_store_f16(
                        dfly_kva_, l.kv_a_norm.as<float>(), dfly_rope_pos_,
                        dfly_block_kv_f16_, N, latent, kv_lora, rot, base,
                        config_.rms_eps),
                    "dfly batch kv store f16");
        if (hy4_f16_absorb_q_packed_f16(
                dfly_q_, wk_b_ptr, N, cur_heads, nope, kv_lora, rot,
                dfly_rope_pos_, base, dfly_q_abs_f16_, nullptr) != 0) {
          throw std::runtime_error("dfly batch f16 absorb q failed");
        }
        Hy4DflyMlaMeta mla_meta{};
        for (std::uint32_t s = 0; s < ns; ++s) {
          State& state = *states[s];
          const std::uint32_t a =
              static_cast<std::uint32_t>(state.tokens.size());
          const bool has_sel =
              tap_slot >= 0 && !state.dfly_tap_has_sel.empty() &&
              state.dfly_tap_row < state.dfly_tap_rows &&
              state.dfly_tap_has_sel[static_cast<std::size_t>(tap_slot) *
                                         kHy4DflyTapRows +
                                     state.dfly_tap_row] != 0;
          const std::uint32_t n_sel =
              has_sel ? std::min<std::uint32_t>(max_sel, kDflyMaxKeys)
                      : std::min<std::uint32_t>(a, kDflyMaxKeys);
          const std::int32_t* sel =
              has_sel ? state.dfly_taps[tap_slot] +
                            static_cast<std::size_t>(state.dfly_tap_row) *
                                state.dfly_tap_stride
                      : nullptr;
          if (li + 1 == DflyLayerCount()) {
            corr_layer = &l;
            corr_sel_ptr[s] = sel;
            corr_sel_n[s] = n_sel;
            corr_sel_pos[s] = static_cast<std::uint32_t>(state.TextRopePos(a));
            corr_kv_layer = tl;
          }
          mla_meta.kv_by_session[s] = state.kv_cache[tl];
          mla_meta.sel_by_session[s] = has_sel ? sel : nullptr;
          mla_meta.n_sel[s] = n_sel;
        }
        CheckKernel(hy4_dfly_mla_f16(
                        dfly_q_abs_f16_, dfly_block_kv_f16_, &mla_meta, ns,
                        dfly_block_, static_cast<std::uint32_t>(context_),
                        sinks_ptr, scale, dfly_att_, cur_heads, latent,
                        kv_lora),
                    "dfly batch wmma mla");
        bool wv_done = false;
        if (N >= 17u &&
            hy4_f32_to_f16_flat(
                dfly_att_, dfly_q_abs_f16_,
                static_cast<std::uint64_t>(N) * cur_heads * kv_lora) != 0) {
          wv_done = hy4_f16_dense(static_cast<int>(l.wv_b.type), wv_b_ptr,
                                  dfly_q_abs_f16_, dfly_attv_, head_v, N,
                                  kv_lora, cur_heads, 1u, nullptr) == 0;
        }
        if (!wv_done) {
          wv_done = hy4_f16_dense(static_cast<int>(l.wv_b.type), wv_b_ptr,
                                  dfly_att_, dfly_attv_, head_v, N, kv_lora,
                                  cur_heads, 0u, nullptr) == 0;
        }
        if (!wv_done) {
          CheckKernel(hy4_apply_wv(dfly_att_, wv_b_ptr, N, cur_heads, kv_lora,
                                   head_v, dfly_attv_),
                      "dfly batch apply wv");
        }
        const bool fused_go =
            N >= 9u && N <= 127u && dfly_xn_f16 != nullptr &&
            std::getenv("HY4_NO_F16_DENSE") == nullptr &&
            !Hy4FileExists("/tmp/hy4-no-f16-dense-mid") &&
            !Hy4FileExists("/tmp/hy4-no-f16-attn-gate") &&
            hy4_f16_dense_attn_gate(
                static_cast<int>(gate_cur.type), gate_cur.data, dfly_xn_f16,
                dfly_gate_, cur_heads * head_v, N, hidden, 1u, 3u, dfly_attv_,
                nullptr) == 0 &&
            hy4_f16_dense(static_cast<int>(o_cur.type), o_cur.data, dfly_gate_,
                          dfly_y_, hidden, N, cur_heads * head_v, 1u, 1u,
                          nullptr) == 0;
        if (!fused_go) {
          if (!(N <= 8u && dfly_gemv &&
                hy4_gemv_gate(static_cast<int>(gate_cur.type), gate_cur.data,
                              dfly_xn_, dfly_attv_, cur_heads * head_v, hidden,
                              N, gemv_scratch_, nullptr) == 0)) {
            DenseMatmulN(gate_cur, dfly_xn_, dfly_gate_, cur_heads * head_v, N,
                         hidden, nullptr, dfly_xn_f16);
            CheckKernel(hy4_sigmoid_mul(dfly_attv_, dfly_gate_,
                                        static_cast<std::uint64_t>(N) *
                                            cur_heads * head_v),
                        "dfly batch attn gate");
          }
          DenseMatmulN(o_cur, dfly_attv_, dfly_y_, hidden, N,
                       cur_heads * head_v);
        }
        bool batch_ffn_f16_ready = false;
        if (step13_batch_norm) {
          const void* peer_attn = nullptr;
          int peer_attn_mode = 0;
          if (tp_dfly &&
              !AllReduceDeferAdd(dfly_y_, N * hidden, kArAttnOut, &peer_attn,
                                 &peer_attn_mode)) {
            AllReduce(dfly_y_, N * hidden, kArAttnOut);
          }
          void* ffn_f16_out =
              (N >= 9u && up16_enabled_ && hidden % 256u == 0u)
                  ? EnsureFp16Buf(&b_norm_f16_, &b_norm_f16_cap_,
                                  static_cast<std::size_t>(N) * hidden)
                  : nullptr;
          CheckKernel(
              hy4_dfly_residual_norm_f16(
                  dfly_x_, dfly_y_, peer_attn, peer_attn_mode,
                  l.post_proj_norm.as<float>(), l.ffn_norm.as<float>(),
                  dfly_xn_, ffn_f16_out, N, hidden, config_.rms_eps),
              "dfly batch attn->ffn step13");
          batch_ffn_f16_ready = (ffn_f16_out != nullptr);
        } else {
          if (tp_dfly) {
            AllReduce(dfly_y_, N * hidden, kArAttnOut);
          }
          CheckKernel(hy4_rms_norm(dfly_y_, l.post_proj_norm.as<float>(),
                                   dfly_y_, N, hidden, config_.rms_eps),
                      "dfly batch post proj norm");
          CheckKernel(hy4_add_rows(dfly_x_, dfly_y_,
                                   static_cast<std::uint64_t>(N) * hidden),
                      "dfly batch attn add");
          CheckKernel(hy4_rms_norm(dfly_x_, l.ffn_norm.as<float>(), dfly_xn_, N,
                                   hidden, config_.rms_eps),
                      "dfly batch ffn norm");
        }
        if (N <= 8u && dfly_gemv &&
            hy4_gemv_swiglu(static_cast<int>(ffn_gate_cur.type),
                            ffn_gate_cur.data, ffn_up_cur.data, dfly_xn_,
                            dfly_ffc_, cur_inter, hidden, 0.0F, N,
                            gemv_scratch_, nullptr) == 0) {
          DenseMatmulN(ffn_down_cur, dfly_ffc_, dfly_y_, hidden, N, cur_inter);
        } else {
          const void* dfly_ffn_f16 =
              batch_ffn_f16_ready
                  ? b_norm_f16_
                  : ConvertFp16Once(dfly_xn_, &b_norm_f16_, &b_norm_f16_cap_, N,
                                    hidden);
          if (!NoStep9() && !NoStep9Swiglu() && N >= 9u && N <= 48u &&
              dfly_ffn_f16 != nullptr && cur_inter % 256u == 0u &&
              hidden % 256u == 0u &&
              ffn_gate_cur.type == ffn_up_cur.type &&
              (ffn_down_cur.type == GgmlType::kQ8_0 ||
               ffn_down_cur.type == GgmlType::kQ4_K ||
               ffn_down_cur.type == GgmlType::kQ6_K) &&
              std::getenv("HY4_NO_F16_DENSE") == nullptr &&
              !Hy4FileExists("/tmp/hy4-no-f16-dense-mid") &&
              hy4_f16_dense_swiglu(static_cast<int>(ffn_gate_cur.type),
                                   ffn_gate_cur.data, ffn_up_cur.data,
                                   dfly_ffn_f16, dfly_ffc_, cur_inter, N,
                                   hidden, 3u, 0.0F, nullptr) == 0 &&
              hy4_f16_dense(static_cast<int>(ffn_down_cur.type),
                            ffn_down_cur.data, dfly_ffc_, dfly_y_, hidden, N,
                            cur_inter, 1u, 1u, nullptr) == 0) {
          } else {
            if (!(N >= 9u && N <= 128u && dfly_ffn_f16 != nullptr &&
                  std::getenv("HY4_NO_F16_DENSE") == nullptr &&
                  !Hy4FileExists("/tmp/hy4-no-f16-dense-mid") &&
                  hy4_f16_dense_pair(
                      static_cast<int>(ffn_gate_cur.type), ffn_gate_cur.data,
                      dfly_ffa_, cur_inter, ffn_up_cur.data, dfly_ffb_, cur_inter,
                      dfly_ffn_f16, N, hidden, 1u, nullptr) == 0)) {
              DenseMatmulN(ffn_gate_cur, dfly_xn_, dfly_ffa_, cur_inter, N,
                           hidden, nullptr, dfly_ffn_f16);
              DenseMatmulN(ffn_up_cur, dfly_xn_, dfly_ffb_, cur_inter, N, hidden,
                           nullptr, dfly_ffn_f16);
            }
            CheckKernel(hy4_swiglu_clamp(dfly_ffa_, dfly_ffb_, dfly_ffc_,
                                         static_cast<std::uint64_t>(N) * cur_inter,
                                         std::numeric_limits<float>::infinity()),
                        "dfly batch swiglu");
            const void* ffc_f16 = ConvertFp16Once(
                dfly_ffc_, &b_qr_norm_f16_, &b_qr_norm_f16_cap_, N, cur_inter);
            DenseMatmulN(ffn_down_cur, dfly_ffc_, dfly_y_, hidden, N, cur_inter,
                         nullptr, ffc_f16);
          }
        }
        if (step13_batch_norm) {
          const void* peer_ffn = nullptr;
          int peer_ffn_mode = 0;
          if (tp_dfly &&
              !AllReduceDeferAdd(dfly_y_, N * hidden, kArAttnOut, &peer_ffn,
                                 &peer_ffn_mode)) {
            AllReduce(dfly_y_, N * hidden, kArAttnOut);
          }
          const bool is_last_dl = (li + 1u == DflyLayerCount());
          const bool next_is_fast =
              !is_last_dl && !dfly_layers_[li + 1u].moe &&
              dfly_layers_[li + 1u].q_b.type == GgmlType::kQ8_0 &&
              dfly_layers_[li + 1u].wk_b.type == GgmlType::kQ8_0 &&
              dfly_layers_[li + 1u].wv_b.type == GgmlType::kQ8_0 &&
              dfly_layers_[li + 1u].gate.type == GgmlType::kQ8_0 &&
              dfly_layers_[li + 1u].o.type == GgmlType::kQ8_0 &&
              dfly_layers_[li + 1u].ffn_gate.type == GgmlType::kQ8_0 &&
              dfly_layers_[li + 1u].ffn_up.type == GgmlType::kQ8_0 &&
              dfly_layers_[li + 1u].ffn_down.type == GgmlType::kQ8_0;
          const float* next_w =
              is_last_dl ? dfly_final_norm_.as<float>()
                         : (next_is_fast
                                ? dfly_layers_[li + 1u].attn_norm.as<float>()
                                : nullptr);
          void* next_f16 =
              (!is_last_dl && next_is_fast && N >= 9u && up16_enabled_ &&
               hidden % 256u == 0u)
                  ? EnsureFp16Buf(&b_norm_f16_, &b_norm_f16_cap_,
                                  static_cast<std::size_t>(N) * hidden)
                  : nullptr;
          CheckKernel(
              hy4_dfly_residual_norm_f16(
                  dfly_x_, dfly_y_, peer_ffn, peer_ffn_mode, nullptr, next_w,
                  next_w != nullptr ? dfly_xn_ : nullptr, next_f16, N, hidden,
                  config_.rms_eps),
              "dfly batch ffn->next step13");
          if (is_last_dl) {
            dfly_batch_final_ready = true;
          } else if (next_is_fast) {
            dfly_batch_xn_ready = true;
            dfly_batch_xn_f16_ready = (next_f16 != nullptr);
          }
          continue;
        }
        if (tp_dfly) {
          AllReduce(dfly_y_, N * hidden, kArAttnOut);
        }
        CheckKernel(hy4_add_rows(dfly_x_, dfly_y_,
                                 static_cast<std::uint64_t>(N) * hidden),
                    "dfly batch ffn add");
        continue;
      }
      CheckKernel(hy4_rms_norm(dfly_x_, l.attn_norm.as<float>(), dfly_xn_, N,
                               hidden, config_.rms_eps),
                  "dfly batch attn norm");
      const void* dfly_xn_f16 =
          ConvertFp16Once(dfly_xn_, &b_norm_f16_, &b_norm_f16_cap_, N, hidden);
      const bool fused_qkv =
          N >= 9 && N <= 128 && dfly_xn_f16 != nullptr &&
          l.q_a.type == l.kv_a.type &&
          (l.q_a.type == GgmlType::kQ8_0 ||
           l.q_a.type == GgmlType::kQ4_K ||
           l.q_a.type == GgmlType::kQ6_K) &&
          q_lora % 16 == 0 && latent % 16 == 0 && hidden % 256 == 0 &&
          std::getenv("HY4_NO_F16_DENSE") == nullptr &&
          !Hy4FileExists("/tmp/hy4-no-f16-dense-mid") &&
          hy4_f16_dense_pair(static_cast<int>(l.q_a.type), l.q_a.data,
                             dfly_qr_, q_lora, l.kv_a.data, dfly_kva_, latent,
                             dfly_xn_f16, N, hidden, 1u, nullptr) == 0;
      if (!fused_qkv) {
        DenseMatmulN(l.q_a, dfly_xn_, dfly_qr_, q_lora, N, hidden, nullptr,
                     dfly_xn_f16);
      }
      CheckKernel(hy4_rms_norm(dfly_qr_, l.q_a_norm.as<float>(), dfly_qr_, N,
                               q_lora, config_.rms_eps),
                  "dfly batch q norm");
      DenseMatmulN(l.q_b, dfly_qr_, dfly_q_, heads * 256, N, q_lora);
      if (!fused_qkv) {
        DenseMatmulN(l.kv_a, dfly_xn_, dfly_kva_, latent, N, hidden, nullptr,
                     dfly_xn_f16);
      }
      CheckKernel(hy4_rms_norm_strided(dfly_kva_, l.kv_a_norm.as<float>(),
                                       dfly_kva_, N, kv_lora, latent,
                                       config_.rms_eps),
                  "dfly batch kv norm");
      for (std::uint32_t s = 0; s < ns; ++s) {
        const std::uint32_t a =
            static_cast<std::uint32_t>(states[s]->tokens.size());
        const std::uint32_t rope_a = states[s]->TextRopePos(a);
        CheckKernel(hy4_rope_tail_tokens(
                        dfly_kva_ + static_cast<std::size_t>(s) * dfly_block_ *
                                        latent,
                        dfly_block_, 1, latent, rot, rope_a, base),
                    "dfly batch kv rope");
        CheckKernel(hy4_rope_tail_tokens(
                        dfly_q_ + static_cast<std::size_t>(s) * dfly_block_ *
                                      heads * 256,
                        dfly_block_, heads, 256, rot, rope_a, base),
                    "dfly batch q rope");
      }
      CheckKernel(hy4_split_q(dfly_q_, dfly_q_nope_, dfly_q_pe_, N, heads, 256,
                              nope, rot),
                  "dfly batch split q");
      CheckKernel(hy4_absorb_q(dfly_q_nope_, dfly_q_pe_, l.wk_b.data, N, heads,
                               nope, kv_lora, rot, dfly_qfull_),
                  "dfly batch absorb q");

      for (std::uint32_t s = 0; s < ns; ++s) {
        State& state = *states[s];
        const std::uint32_t a =
            static_cast<std::uint32_t>(state.tokens.size());
        const bool has_sel =
            tap_slot >= 0 && !state.dfly_tap_has_sel.empty() &&
            state.dfly_tap_row < state.dfly_tap_rows &&
            state.dfly_tap_has_sel[static_cast<std::size_t>(tap_slot) *
                                       kHy4DflyTapRows +
                                   state.dfly_tap_row] != 0;
        const std::uint32_t n_sel =
            has_sel ? std::min<std::uint32_t>(max_sel, kDflyMaxKeys)
                    : std::min<std::uint32_t>(a, kDflyMaxKeys);
        const std::uint32_t key_stride = n_sel + dfly_block_;
        const std::int32_t* sel =
            has_sel ? state.dfly_taps[tap_slot] +
                          static_cast<std::size_t>(state.dfly_tap_row) *
                              state.dfly_tap_stride
                    : nullptr;
        if (li + 1 == DflyLayerCount()) {
          corr_layer = &l;
          corr_sel_ptr[s] = sel;
          corr_sel_n[s] = n_sel;
          corr_sel_pos[s] = static_cast<std::uint32_t>(state.TextRopePos(a));
          corr_kv_layer = tl;
        }
        CheckKernel(hy4_dfly_cells(sel, n_sel, dfly_block_, dfly_cells_,
                                   key_stride),
                    "dfly batch cells");
        if (n_sel > 0) {
          if (has_sel) {
            CheckKernel(hy4_dfly_gather_half(
                            state.kv_cache[tl], sel, n_sel, latent,
                            static_cast<std::uint32_t>(context_), dfly_keys_),
                        "dfly batch target keys");
          } else {
            Check(hipMemcpy(dfly_keys_, state.kv_cache[tl],
                            static_cast<std::size_t>(n_sel) * latent *
                                sizeof(__half),
                            hipMemcpyDeviceToDevice),
                  "dfly batch target keys");
          }
        }
        CheckKernel(hy4_f32_to_f16_flat(
                        dfly_kva_ + static_cast<std::size_t>(s) * dfly_block_ *
                                        latent,
                        dfly_keys_ + static_cast<std::size_t>(n_sel) * latent,
                        static_cast<std::uint64_t>(dfly_block_) * latent),
                    "dfly batch block keys");
        CheckKernel(
            hy4_mla_attention_cells_f16_buf(
                dfly_qfull_ + static_cast<std::size_t>(s) * dfly_block_ *
                                  heads * latent,
                dfly_keys_, l.sinks.as<float>(), dfly_block_, key_stride,
                dfly_cells_, heads, latent, kv_lora, scale,
                dfly_att_ + static_cast<std::size_t>(s) * dfly_block_ * heads *
                                kv_lora,
                dfly_scores_),
            "dfly batch attention");
      }
      CheckKernel(hy4_apply_wv(dfly_att_, l.wv_b.data, N, heads, kv_lora,
                               head_v, dfly_attv_),
                  "dfly batch apply wv");
      DenseMatmulN(l.gate, dfly_xn_, dfly_gate_, heads * head_v, N, hidden,
                   nullptr, dfly_xn_f16);
      CheckKernel(hy4_sigmoid_mul(dfly_attv_, dfly_gate_,
                                  static_cast<std::uint64_t>(N) * heads *
                                      head_v),
                  "dfly batch attn gate");
      DenseMatmulN(l.o, dfly_attv_, dfly_y_, hidden, N, heads * head_v);
      CheckKernel(hy4_rms_norm(dfly_y_, l.post_proj_norm.as<float>(),
                               dfly_y_, N, hidden, config_.rms_eps),
                  "dfly batch post proj norm");
      CheckKernel(hy4_add_rows(dfly_x_, dfly_y_,
                               static_cast<std::uint64_t>(N) * hidden),
                  "dfly batch attn add");
      CheckKernel(hy4_rms_norm(dfly_x_, l.ffn_norm.as<float>(), dfly_xn_, N,
                               hidden, config_.rms_eps),
                  "dfly batch ffn norm");
      const void* dfly_ffn_f16 =
          ConvertFp16Once(dfly_xn_, &b_norm_f16_, &b_norm_f16_cap_, N, hidden);
      const bool paired_dfly_f16 =
          N >= 9 && N <= 128 && dfly_ffn_f16 != nullptr &&
          l.ffn_gate.type == l.ffn_up.type &&
          (l.ffn_gate.type == GgmlType::kQ8_0 ||
           l.ffn_gate.type == GgmlType::kQ4_K ||
           l.ffn_gate.type == GgmlType::kQ6_K) &&
          inter % 16 == 0 && hidden % 256 == 0 &&
          std::getenv("HY4_NO_F16_DENSE") == nullptr &&
          !Hy4FileExists("/tmp/hy4-no-f16-dense-mid") &&
          hy4_f16_dense_pair(static_cast<int>(l.ffn_gate.type),
                             l.ffn_gate.data, dfly_ffa_, inter, l.ffn_up.data,
                             dfly_ffb_, inter, dfly_ffn_f16, N, hidden, 1u,
                             nullptr) == 0;
      if (l.moe) {
        DflyMoeRows(l, dfly_xn_, dfly_y_, N);
      } else {
        if (!paired_dfly_f16) {
          DenseMatmulN(l.ffn_gate, dfly_xn_, dfly_ffa_, inter, N, hidden,
                       nullptr, dfly_ffn_f16);
          DenseMatmulN(l.ffn_up, dfly_xn_, dfly_ffb_, inter, N, hidden, nullptr,
                       dfly_ffn_f16);
        }
        CheckKernel(hy4_swiglu_clamp(dfly_ffa_, dfly_ffb_, dfly_ffc_,
                                     static_cast<std::uint64_t>(N) * inter,
                                     std::numeric_limits<float>::infinity()),
                    "dfly batch swiglu");
        DenseMatmulN(l.ffn_down, dfly_ffc_, dfly_y_, hidden, N, inter);
      }
      CheckKernel(hy4_add_rows(dfly_x_, dfly_y_,
                               static_cast<std::uint64_t>(N) * hidden),
                  "dfly batch ffn add");
    }
    if (!dfly_batch_final_ready) {
      CheckKernel(hy4_rms_norm(dfly_x_, dfly_final_norm_.as<float>(), dfly_xn_,
                               N, hidden, config_.rms_eps),
                  "dfly batch final norm");
    }
    const auto t2 = std::chrono::steady_clock::now();

    if (dfly_corr_attn_ && corr_layer != nullptr) {
      std::vector<std::int32_t> slot0_tokens(ns, mask_token);
      for (std::uint32_t s = 0; s < ns; ++s) {
        if (!states[s]->tokens.empty()) {
          slot0_tokens[s] = states[s]->tokens.back();
        } else {
          slot0_tokens[s] = anchors[s];
        }
      }
      Check(hipMemcpy(dfly_prev_tokens_, slot0_tokens.data(),
                      slot0_tokens.size() * sizeof(std::int32_t),
                      hipMemcpyHostToDevice),
            "dfly batch block slot0 tokens");
      CheckKernel(hy4_embedding_batch(
                      token_embd_.data, TypeCode(token_embd_.type),
                      dfly_prev_tokens_, ns, config_.vocab_size, hidden, 1,
                      dfly_prev_embed_),
                  "dfly batch block slot0 embed");
      for (std::uint32_t s = 0; s < ns; ++s) {
        CheckKernel(hy4_rms_norm(
                        dfly_xn_ + static_cast<std::size_t>(s) * dfly_block_ *
                                        hidden,
                        dfly_corr_hnorm_.as<float>(),
                        dfly_cat_batch_ +
                            static_cast<std::size_t>(s) * 2 * hidden,
                        1, hidden, config_.rms_eps),
                    "dfly batch block slot0 hnorm");
        CheckKernel(hy4_rms_norm(
                        dfly_prev_embed_ +
                            static_cast<std::size_t>(s) * hidden,
                        dfly_corr_enorm_.as<float>(),
                        dfly_cat_batch_ +
                            static_cast<std::size_t>(s) * 2 * hidden + hidden,
                        1, hidden, config_.rms_eps),
                    "dfly batch block slot0 enorm");
        Check(hipMemcpyAsync(
                  dfly_corr_in_ + static_cast<std::size_t>(s) * dfly_block_ *
                                      2 * hidden,
                  dfly_cat_batch_ + static_cast<std::size_t>(s) * 2 * hidden,
                  static_cast<std::size_t>(2 * hidden) * sizeof(float),
                  hipMemcpyDeviceToDevice, nullptr),
              "dfly batch block slot0 in");
      }
    }

    std::vector<int> prev(ns);
    std::vector<float> accept(ns, 1.0F);
    std::vector<bool> going(ns);
    for (std::uint32_t s = 0; s < ns; ++s) {
      prev[s] = anchors[s];
      going[s] = counts[s] > 0;
    }
    EnsureBatchDflyPinned();
    const bool step13_batch_dfly =
        !NoStep13() && !NoStep13Dfly() && dfly_batch_pinned_ != nullptr &&
        !Hy4FileExists("/tmp/hy4-no-head-argmax-wmma") &&
        std::getenv("HY4_NO_HEAD_ARGMAX_WMMA") == nullptr;
    bool batch_all_tp =
        step13_batch_dfly && comm_ && comm_->world_size() == 2;
    bool batch_k1_verified = false;
    std::vector<std::uint32_t> active;
    std::vector<float> host_conf(kDflyMaxSessions);
    std::vector<std::int32_t> host_best(kDflyMaxSessions);
    std::vector<std::int32_t> prev_tokens(kDflyMaxSessions);
    for (std::uint32_t k = 1; k <= max_count; ++k) {
      active.clear();
      for (std::uint32_t s = 0; s < ns; ++s) {
        if (going[s] && k <= capped[s]) active.push_back(s);
      }
      const std::uint32_t na = static_cast<std::uint32_t>(active.size());
      if (na == 0) break;
      if (step6_dfly) {
        Hy4DflySlotMeta slot_meta{};
        for (std::uint32_t j = 0; j < na; ++j) {
          slot_meta.active[j] = active[j];
          slot_meta.prev_tokens[j] = prev[active[j]];
        }
        CheckKernel(hy4_dfly_slot_prep_batch(
                        dfly_xn_, token_embd_.data, TypeCode(token_embd_.type),
                        config_.vocab_size, dfly_corr_hnorm_.as<float>(),
                        dfly_corr_enorm_.as<float>(), nullptr, &slot_meta, na,
                        dfly_block_, k, hidden, config_.rms_eps, dfly_hs_batch_,
                        dfly_cat_batch_),
                    "dfly batch slot prep");
      } else {
        for (std::uint32_t j = 0; j < na; ++j) {
          const std::uint32_t s = active[j];
          Check(hipMemcpyAsync(
                    dfly_hs_batch_ + static_cast<std::size_t>(j) * hidden,
                    dfly_xn_ + (static_cast<std::size_t>(s) * dfly_block_ + k) *
                                   hidden,
                    static_cast<std::size_t>(hidden) * sizeof(float),
                    hipMemcpyDeviceToDevice, nullptr),
                "dfly batch gather hs");
          prev_tokens[j] = prev[s];
        }
        Check(hipMemcpy(dfly_prev_tokens_, prev_tokens.data(),
                        static_cast<std::size_t>(na) * sizeof(std::int32_t),
                        hipMemcpyHostToDevice),
              "dfly batch prev tokens");
        CheckKernel(hy4_embedding_batch(
                        token_embd_.data, TypeCode(token_embd_.type),
                        dfly_prev_tokens_, na, config_.vocab_size, hidden, 1,
                        dfly_prev_embed_),
                    "dfly batch prev embed");
        for (std::uint32_t j = 0; j < na; ++j) {
          Check(hipMemcpyAsync(
                    dfly_cat_batch_ +
                        static_cast<std::size_t>(j) * 2 * hidden,
                    dfly_hs_batch_ + static_cast<std::size_t>(j) * hidden,
                    static_cast<std::size_t>(hidden) * sizeof(float),
                    hipMemcpyDeviceToDevice, nullptr),
                "dfly batch cat hs");
          Check(hipMemcpyAsync(
                    dfly_cat_batch_ +
                        static_cast<std::size_t>(j) * 2 * hidden + hidden,
                    dfly_prev_embed_ + static_cast<std::size_t>(j) * hidden,
                    static_cast<std::size_t>(hidden) * sizeof(float),
                    hipMemcpyDeviceToDevice, nullptr),
                "dfly batch cat embed");
        }
        CheckKernel(hy4_rms_norm_strided(dfly_cat_batch_,
                                         dfly_corr_hnorm_.as<float>(),
                                         dfly_cat_batch_, na, hidden,
                                         2 * hidden, config_.rms_eps),
                    "dfly batch corr hnorm");
        CheckKernel(hy4_rms_norm_strided(
                        dfly_cat_batch_ + hidden,
                        dfly_corr_enorm_.as<float>(),
                        dfly_cat_batch_ + hidden, na, hidden, 2 * hidden,
                        config_.rms_eps),
                    "dfly batch corr enorm");
      }
      const DeviceTensor& corr_gate = DflyCorrGate();
      const DeviceTensor& corr_up = DflyCorrUp();
      const DeviceTensor& corr_down = DflyCorrDown();
      if (std::getenv("HY4_NO_GEMV_DENSE") == nullptr &&
          !Hy4FileExists("/tmp/hy4-no-gemv-dense") &&
          corr_gate.type == corr_up.type &&
          (corr_gate.type == GgmlType::kQ8_0 ||
           corr_gate.type == GgmlType::kQ4_K) &&
          hy4_gemv_swiglu(static_cast<int>(corr_gate.type), corr_gate.data,
                          corr_up.data, dfly_cat_batch_, dfly_ffc_, hidden,
                          2 * hidden, 0.0F, na, gemv_scratch_, nullptr) == 0) {
      } else {
        DenseMatmulN(corr_gate, dfly_cat_batch_, dfly_ffa_, hidden, na,
                     2 * hidden);
        DenseMatmulN(corr_up, dfly_cat_batch_, dfly_ffb_, hidden, na,
                     2 * hidden);
        CheckKernel(hy4_swiglu_clamp(
                        dfly_ffa_, dfly_ffb_, dfly_ffc_,
                        static_cast<std::uint64_t>(na) * hidden,
                        std::numeric_limits<float>::infinity()),
                    "dfly batch corr swiglu");
      }
      if (!(step6_dfly && dfly_gemv && na <= 8u &&
            (corr_down.type == GgmlType::kQ8_0 ||
             corr_down.type == GgmlType::kQ4_K) &&
            hy4_gemv_add(static_cast<int>(corr_down.type), corr_down.data,
                         dfly_ffc_, dfly_hs_batch_, dfly_hk_batch_, hidden,
                         hidden, na, gemv_scratch_, nullptr) == 0)) {
        DenseMatmulN(corr_down, dfly_ffc_, dfly_hk_batch_, hidden, na, hidden);
        CheckKernel(hy4_add_rows(dfly_hk_batch_, dfly_hs_batch_,
                                 static_cast<std::uint64_t>(na) * hidden),
                    "dfly batch corr add");
      }
      if (dfly_corr_attn_ && corr_layer != nullptr) {
        // Current row k is the next prefix row; rows 0..k-1 are the block
        // keys the batched correction reads.
        for (std::uint32_t j = 0; j < na; ++j) {
          const std::uint32_t s = active[j];
          Check(hipMemcpyAsync(
                    dfly_corr_in_ +
                        (static_cast<std::size_t>(s) * dfly_block_ + k) * 2 *
                            hidden,
                    dfly_cat_batch_ +
                        static_cast<std::size_t>(j) * 2 * hidden,
                    static_cast<std::size_t>(2 * hidden) * sizeof(float),
                    hipMemcpyDeviceToDevice, nullptr),
                "dfly batch corr block in");
        }
        if (Hy4FileExists("/tmp/hy4-dfly-slow-corr")) {
          // Per-session path, kept for a same-boot A/B and for debugging.
          for (std::uint32_t j = 0; j < na; ++j) {
            const std::uint32_t s = active[j];
            const std::int32_t* sel = corr_sel_ptr[s];
            const std::uint32_t n_sel = corr_sel_n[s];
            if (n_sel == 0) continue;
            CheckKernel(hy4_dfly_cells(sel, n_sel, 1, dfly_cells_, n_sel + 1),
                        "dfly batch corr cells");
            if (sel != nullptr) {
              CheckKernel(hy4_dfly_gather_half(
                              states[s]->kv_cache[corr_kv_layer], sel, n_sel,
                              latent, context_, dfly_keys_),
                          "dfly batch corr keys");
            } else {
              Check(hipMemcpy(dfly_keys_, states[s]->kv_cache[corr_kv_layer],
                              static_cast<std::size_t>(n_sel) * latent *
                                  sizeof(__half),
                              hipMemcpyDeviceToDevice),
                    "dfly batch corr keys");
            }
            DflyCorrRow(*corr_layer,
                        dfly_cat_batch_ +
                            static_cast<std::size_t>(j) * 2 * hidden,
                        dfly_corr_in_ + static_cast<std::size_t>(s) *
                                            dfly_block_ * 2 * hidden,
                        corr_sel_pos[s] + k, corr_sel_pos[s], k, n_sel, base,
                        dfly_hk_batch_ + static_cast<std::size_t>(j) * hidden);
          }
        } else {
          DflyCorrBatch(*corr_layer, active, states, k, dfly_cat_batch_,
                        dfly_corr_in_, dfly_hk_batch_, corr_sel_ptr,
                        corr_sel_n, corr_sel_pos, corr_kv_layer, base);
        }
      }
      DeviceTensor head = DflyHead();
      const std::uint32_t head_rows = head.rows;
      const bool tp_dfly_head = comm_ && comm_->world_size() == 2 &&
                                (head_rows % 2 == 0) &&
                                !Hy4FileExists("/tmp/hy4-no-tp-head");
      if (!tp_dfly_head) batch_all_tp = false;
      float max_act_accept = 0.0F;
      for (std::uint32_t j = 0; j < na; ++j) {
        max_act_accept = std::max(max_act_accept, accept[active[j]]);
      }
      const bool fuse_batch_slot =
          step13_batch_dfly && tp_dfly_head && !NoStep6() &&
          !(na == 1u && Hy4FileExists("/tmp/hy4-no-head-argmax-t1")) &&
          (k == 1u || min_accept <= 0.0F || !dfly_conf_enabled_ ||
           (!NoStep14() && !NoStep14Head()) ||
           max_act_accept >= min_accept * 1.35F);
      bool slot_handled = false;
      if (fuse_batch_slot) {
        const std::uint32_t conf_len =
            (dfly_conf_enabled_ && (k == 1u || min_accept > 0.0F)) ? na : 0u;
        const std::uint32_t meta_len = (k == 1u) ? (1u + 4u * ns) : 0u;
        const std::uint32_t total_tp = 4u * na + conf_len + meta_len;
        EnsureHeadTpScratch(std::max<std::uint32_t>(na + 16u, (total_tp + 7u) / 8u));
        const std::uint32_t local_rows = head_rows / 2u;
        const std::size_t row_bytes = RowBytes(head.type, hidden);
        DeviceTensor local = head;
        local.data = static_cast<char*>(head.data) +
                     static_cast<std::size_t>(rank_) * local_rows * row_bytes;
        local.rows = local_rows;
        if (hy4_head_argmax(static_cast<int>(local.type), local.data,
                            dfly_hk_batch_, local_rows, na, hidden, nullptr,
                            head_tp_buf_, rank_, nullptr) == 0) {
          float* conf_dst = head_tp_buf_ + 4u * na;
          if (conf_len > 0u) {
            if (rank_ == 0u) {
              DenseMatmulN(dfly_conf_w_, dfly_hk_batch_, conf_dst, 1u, na,
                           hidden);
            } else {
              Check(hipMemsetAsync(conf_dst, 0, conf_len * sizeof(float),
                                   nullptr),
                    "dfly batch fused conf clear");
            }
          }
          if (k == 1u) {
            float* meta_pin = dfly_batch_pinned_ + 64u;
            for (std::uint32_t m_idx = 0u; m_idx < meta_len; ++m_idx) {
              meta_pin[m_idx] = 0.0F;
            }
            if (rank_ == 0u) {
              meta_pin[0] = min_accept;
              for (std::uint32_t s = 0u; s < ns; ++s) {
                meta_pin[1u + s] = static_cast<float>(anchors[s]);
                meta_pin[1u + ns + s] = static_cast<float>(
                    ((static_cast<std::uint32_t>(states[s]->tokens.size()) &
                      0xFFFFu)
                     << 4) |
                    (capped[s] & 0xFu));
              }
            } else {
              for (std::uint32_t s = 0u; s < ns; ++s) {
                meta_pin[1u + 2u * ns + s] = static_cast<float>(anchors[s]);
                meta_pin[1u + 3u * ns + s] = static_cast<float>(
                    ((static_cast<std::uint32_t>(states[s]->tokens.size()) &
                      0xFFFFu)
                     << 4) |
                    (capped[s] & 0xFu));
              }
            }
            Check(hipMemcpyAsync(conf_dst + conf_len, meta_pin,
                                 meta_len * sizeof(float),
                                 hipMemcpyHostToDevice, nullptr),
                  "dfly batch fused meta upload");
          }
          AllReduce(head_tp_buf_, total_tp, kArLogits);
          Check(hipMemcpy(dfly_batch_pinned_, head_tp_buf_,
                          total_tp * sizeof(float), hipMemcpyDeviceToHost),
                "dfly batch fused host");
          if (k == 1u) {
            const float* mh = dfly_batch_pinned_ + 4u * na + conf_len;
            min_accept = mh[0];
            bool match = true;
            for (std::uint32_t s = 0u; s < ns; ++s) {
              const int a0 = mh[1u + s] >= 0.0F
                                 ? static_cast<int>(mh[1u + s] + 0.5F)
                                 : -1;
              const int a1 = mh[1u + 2u * ns + s] >= 0.0F
                                 ? static_cast<int>(mh[1u + 2u * ns + s] + 0.5F)
                                 : -2;
              const std::uint32_t c0 =
                  static_cast<std::uint32_t>(mh[1u + ns + s] + 0.5F);
              const std::uint32_t c1 =
                  static_cast<std::uint32_t>(mh[1u + 3u * ns + s] + 0.5F);
              if (a0 != a1 || a0 < 0 || c0 != c1) {
                match = false;
                break;
              }
            }
            batch_k1_verified = match;
          }
          if (min_accept > 0.0F && dfly_conf_enabled_) {
            const float* ch = dfly_batch_pinned_ + 4u * na;
            std::uint32_t kept = 0u;
            for (std::uint32_t j = 0u; j < na; ++j) {
              const std::uint32_t s = active[j];
              accept[s] *= 1.0F / (1.0F + std::exp(-(ch[j] + dfly_conf_b_)));
              if (accept[s] < min_accept) {
                going[s] = false;
              } else {
                ++kept;
              }
            }
            if (kept == 0u) break;
          }
          const float* tp = dfly_batch_pinned_;
          for (std::uint32_t j = 0u; j < na; ++j) {
            const float v0 = tp[j];
            const std::int32_t i0 =
                static_cast<std::int32_t>(tp[na + j] + 0.5F);
            const float v1 = tp[2u * na + j];
            const std::int32_t i1 =
                static_cast<std::int32_t>(tp[3u * na + j] + 0.5F) +
                static_cast<std::int32_t>(local_rows);
            host_best[j] = (v1 > v0) ? i1 : i0;
          }
          slot_handled = true;
        } else {
          batch_all_tp = false;
        }
      }
      if (!slot_handled) {
        if (k == 1u) batch_k1_verified = false;
        if (min_accept > 0.0F && dfly_conf_enabled_) {
          DenseMatmulN(dfly_conf_w_, dfly_hk_batch_, dfly_conf_batch_, 1, na,
                       hidden);
          if (tp_dfly_head) {
            if (rank_ != 0) {
              Check(hipMemsetAsync(dfly_conf_batch_, 0,
                                   static_cast<std::size_t>(na) * sizeof(float),
                                   nullptr),
                    "dfly batch conf clear");
            }
            AllReduce(dfly_conf_batch_, na, kArSync);
          }
          Check(hipMemcpy(host_conf.data(), dfly_conf_batch_,
                          static_cast<std::size_t>(na) * sizeof(float),
                          hipMemcpyDeviceToHost),
                "dfly batch confidence");
          std::uint32_t kept = 0;
          for (std::uint32_t j = 0; j < na; ++j) {
            const std::uint32_t s = active[j];
            accept[s] *= 1.0F / (1.0F + std::exp(-(host_conf[j] +
                                                  dfly_conf_b_)));
            if (accept[s] < min_accept) {
              going[s] = false;
            } else {
              ++kept;
            }
          }
          if (kept == 0) break;
        }
        HeadArgmaxRows(head, dfly_hk_batch_, dfly_logits_batch_, head_rows, na,
                       hidden, dfly_argmax_batch_, tp_dfly_head);
        Check(hipMemcpy(host_best.data(), dfly_argmax_batch_,
                        static_cast<std::size_t>(na) * sizeof(std::int32_t),
                        hipMemcpyDeviceToHost),
              "dfly batch best");
      }
      for (std::uint32_t j = 0; j < na; ++j) {
        const std::uint32_t s = active[j];
        if (!going[s]) continue;
        drafts[s].push_back(host_best[j]);
        prev[s] = host_best[j];
      }
    }
    if (out_tp_synced != nullptr) {
      *out_tp_synced = batch_all_tp && batch_k1_verified;
    }
    if (timing) {
      const auto t3 = std::chrono::steady_clock::now();
      const auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
      };
      std::uint32_t produced = 0;
      for (const auto& d : drafts) produced += d.size();
      std::fprintf(stderr,
                   "[dfly-batch] sessions=%u fuse=%.1f layers=%.1f slots=%.1f "
                   "total=%.1fms drafts=%u\n",
                   ns, ms(t0, t1), ms(t1, t2), ms(t2, t3), ms(t0, t3),
                   produced);
    }
    return true;
  }

  // wk_b / wv_b are Q8_0 in the trunk but plain BF16 in the MTP block; the
  // Q8 kernels interpret raw Q8 blocks, so unquantized layers need the dense
  // path per head.
  [[nodiscard]] std::size_t ElemBytes(GgmlType type) const {
    switch (type) {
      case GgmlType::kF32: return 4;
      case GgmlType::kF16:
      case GgmlType::kBF16: return 2;
      default: return 0;
    }
  }

  void AbsorbQ(const DeviceLayer& l, const float* q_nope, const float* q_pe,
               float* out) {
    const std::uint32_t heads = l.heads;
    const std::uint32_t nope = config_.NopeDim();
    const std::uint32_t kv_lora = config_.kv_lora_rank;
    const std::uint32_t rot = config_.rotary_dim;
    const std::uint32_t width = config_.kv_row_width;
    if (l.wk_b.type == GgmlType::kQ8_0) {
      CheckKernel(hy4_absorb_q(q_nope, q_pe, l.wk_b.data, 1, heads, nope,
                               kv_lora, rot, out),
                  "absorb q");
      return;
    }
    const std::size_t elem = ElemBytes(l.wk_b.type);
    if (elem == 0) throw std::runtime_error("unsupported wk_b type");
    const std::size_t per_head =
        static_cast<std::size_t>(kv_lora) * nope * elem;
    const auto* base = static_cast<const char*>(l.wk_b.data);
    for (std::uint32_t h = 0; h < heads; ++h) {
      if (hy4_dense_matvec_coalesced(
              base + static_cast<std::size_t>(h) * per_head,
              TypeCode(l.wk_b.type), q_nope + static_cast<std::size_t>(h) * nope,
              out + static_cast<std::size_t>(h) * width, kv_lora, nope) == 0) {
        throw std::runtime_error("absorb q (dense) failed");
      }
      Check(hipMemcpyAsync(out + static_cast<std::size_t>(h) * width + kv_lora,
                           q_pe + static_cast<std::size_t>(h) * rot,
                           static_cast<std::size_t>(rot) * sizeof(float),
                           hipMemcpyDeviceToDevice, nullptr),
            "absorb q rope copy");
    }
  }

  void ApplyWv(const DeviceLayer& l, const float* attn, float* out) {
    const std::uint32_t heads = l.heads;
    const std::uint32_t kv_lora = config_.kv_lora_rank;
    const std::uint32_t v_head = config_.value_length_mla;
    if (l.wv_b.type == GgmlType::kQ8_0) {
      CheckKernel(hy4_apply_wv(attn, l.wv_b.data, 1, heads, kv_lora, v_head,
                               out),
                  "apply wv");
      return;
    }
    const std::size_t elem = ElemBytes(l.wv_b.type);
    if (elem == 0) throw std::runtime_error("unsupported wv_b type");
    const std::size_t per_head =
        static_cast<std::size_t>(v_head) * kv_lora * elem;
    const auto* base = static_cast<const char*>(l.wv_b.data);
    for (std::uint32_t h = 0; h < heads; ++h) {
      if (hy4_dense_matvec_coalesced(
              base + static_cast<std::size_t>(h) * per_head,
              TypeCode(l.wv_b.type),
              attn + static_cast<std::size_t>(h) * kv_lora,
              out + static_cast<std::size_t>(h) * v_head, v_head, kv_lora) == 0) {
        throw std::runtime_error("apply wv (dense) failed");
      }
    }
  }

  void Attention(const DeviceLayer& l, std::uint32_t il, std::uint32_t pos,
                 void* kv_override = nullptr) {
    void* kv = kv_override != nullptr ? kv_override : current_->kv_cache[il];
    const std::uint32_t hidden = config_.hidden_size;
    const std::uint32_t heads = l.heads;
    const std::uint32_t nope = config_.NopeDim();
    const std::uint32_t rot = config_.rotary_dim;
    const std::uint32_t kv_width = config_.kv_row_width;
    const std::uint32_t v_head = config_.value_length_mla;
    const std::uint32_t q_dim = heads * config_.key_length_mla;
    const std::uint32_t v_dim = heads * v_head;

    DenseMatvec(l.wq_a, norm_, qr_, config_.q_lora_rank, hidden);
    CheckKernel(hy4_rms_norm(qr_, l.q_a_norm.as<float>(), qr_norm_, 1,
                             config_.q_lora_rank, config_.rms_eps),
                "q_a norm");
    DenseMatvec(l.wq_b, qr_norm_, q_, q_dim, config_.q_lora_rank);
    CheckKernel(hy4_split_q(q_, q_nope_, q_pe_, 1, heads,
                            config_.key_length_mla, nope, rot),
                "split q");
    ApplyRopePairs(*current_, q_pe_, 1, heads, rot, pos,
                   config_.RopeThetaFor(il), "q rope");
    AbsorbQ(l, q_nope_, q_pe_, q_abs_);
    DebugHash("q_abs", q_abs_, heads * kv_width);
    DenseMatvec(l.wkv_a_mqa, norm_, kv_, kv_width, hidden);
    const std::uint32_t rows = l.is_swa ? SwaRows() : context_;
    const std::uint32_t cache_row = l.is_swa ? pos % rows : pos;
    StoreKvRingF16(*current_, kv_, l.kv_a_norm.as<float>(), kv, 1, kv_width,
                   config_.kv_lora_rank, rot, pos, cache_row,
                   l.is_swa ? rows : 0, config_.RopeThetaFor(il),
                   config_.rms_eps, "kv store");
    const std::uint32_t n_raw =
        l.is_swa ? std::min<std::uint32_t>(pos + 1, config_.sliding_window)
                 : pos + 1;
    const std::uint32_t start = pos + 1 - n_raw;
    if (l.owns_indexer && std::getenv("HY4_NO_INDEXER") == nullptr) {
      RunIndexer(l, il, pos);
    } else {
      CheckKernel(hy4_mla_attention_ring_f16_buf(
                      q_abs_, kv, l.attn_sinks.as<float>(),
                      1, n_raw, pos, start, heads, kv_width,
                      config_.kv_lora_rank, 0, l.is_swa ? rows : 0,
                      1.0F / std::sqrt(static_cast<float>(config_.key_length_mla)),
                      attn_heads_, scores_),
                  "mla attention");
    }
    DebugHash("attn_heads", attn_heads_, heads * config_.kv_lora_rank);
    ApplyWv(l, attn_heads_, attn_proj_);
    DebugHash("attn_proj", attn_proj_, heads * v_head);
    DenseMatvec(l.attn_gate, norm_, attn_gate_, v_dim, hidden);
    CheckKernel(hy4_sigmoid_mul(attn_proj_, attn_gate_, v_dim), "attn gate");
    DenseMatvec(l.wo, attn_proj_, attn_out_, hidden, v_dim);
    if (tp_attn_ && il < config_.num_layers) AllReduce(attn_out_, hidden, kArAttnRow);
    CheckKernel(hy4_rms_norm(attn_out_, l.attn_post_norm.as<float>(), attn_out_,
                             1, hidden, config_.rms_eps),
                "attn post norm");
    DebugHash("attn_out", attn_out_, hidden);
  }

  void HashEngramTree(const DeviceLayer& l, const DraftTree& tree,
                      std::uint32_t start_pos,
                      std::vector<hy4::EngramHash>* hashes) const {
    const std::uint32_t count = static_cast<std::uint32_t>(tree.tokens.size());
    hashes->resize(count);
    std::vector<std::int32_t> hist_scratch;
    const auto masked_hist = MaskEngramHistory(*current_, &hist_scratch);
    std::vector<std::int32_t> path_toks;
    std::vector<std::int32_t> tok_scratch;
    std::vector<hy4::EngramHash> path_hashes;
    for (std::uint32_t u = 0u; u < count; ++u) {
      const std::uint32_t d_u = tree.depths[u];
      path_toks.resize(d_u + 1u);
      for (std::uint32_t d = 0u; d <= d_u; ++d) {
        const std::uint32_t anc = static_cast<std::uint32_t>(
            (tree.anc_packed[u] >> (4u * d)) & 0xFULL);
        path_toks[d] = static_cast<std::int32_t>(tree.tokens[anc]);
      }
      hasher_->HashBatch(
          static_cast<std::uint32_t>(l.engram_index),
          MaskEngramSlice(*current_, path_toks, start_pos, &tok_scratch),
          masked_hist, start_pos, &path_hashes);
      (*hashes)[u] = std::move(path_hashes[d_u]);
    }
  }

  void AddEngramBatch(const DeviceLayer& l, std::uint32_t il,
                      std::span<const int> tokens, std::uint32_t start_pos,
                      const DraftTree* tree = nullptr) {
    const std::uint32_t hc = config_.hc_mult;
    const std::uint32_t hidden = config_.hidden_size;
    const std::uint32_t count = static_cast<std::uint32_t>(tokens.size());
    const auto gather_t0 = std::chrono::steady_clock::now();
    std::vector<float> rows;
    std::vector<float> valid;
    hy4::EngramGatherStats gather_stats;
    std::vector<hy4::EngramHash> hashes;
    double pf_gather_ms = -1.0;
    std::shared_ptr<EngramPrefetch> used_pf;
    if (il < engram_prefetch_.size() && engram_prefetch_[il] != nullptr) {
      used_pf = engram_prefetch_[il];
      used_pf->ready_future.get();
      hashes = std::move(used_pf->hashes);
      gather_stats = used_pf->stats;
      pf_gather_ms = used_pf->gather_ms;
      engram_prefetch_[il].reset();
    } else {
      if (tree != nullptr) {
        HashEngramTree(l, *tree, start_pos, &hashes);
      } else {
        std::vector<int32_t> token_ids(tokens.begin(), tokens.end());
        std::vector<std::int32_t> tok_scratch;
        std::vector<std::int32_t> hist_scratch;
        const auto masked_toks =
            MaskEngramSlice(*current_, token_ids, start_pos, &tok_scratch);
        const auto masked_hist = MaskEngramHistory(*current_, &hist_scratch);
        hasher_->HashBatch(static_cast<std::uint32_t>(l.engram_index),
                           masked_toks, masked_hist, start_pos, &hashes);
      }
      engram_store_->GatherBatch(hashes, &rows, &gather_stats);
      valid.resize(static_cast<std::size_t>(count) * config_.engram_columns);
      for (std::uint32_t t = 0; t < count; ++t) {
        for (std::uint32_t c = 0; c < config_.engram_columns; ++c) {
          valid[static_cast<std::size_t>(t) * config_.engram_columns + c] =
              hashes[t].valid[c];
        }
      }
    }
    if (std::getenv("HY4_DUMP_ENGRAM") != nullptr) {
      std::fprintf(stderr, "[eng] rank=%u range=[%llu,%llu)", rank_,
                   static_cast<unsigned long long>(plan_.engram.row_begin),
                   static_cast<unsigned long long>(plan_.engram.row_begin +
                                                   plan_.engram.row_count));
      for (std::size_t c = 0; c < hashes[0].ids.size(); ++c)
        std::fprintf(stderr, " %d", hashes[0].ids[c]);
      std::fprintf(stderr, "\n");
    }
    const auto gather_t1 = std::chrono::steady_clock::now();
    if (used_pf != nullptr) {
      UploadEngramPrefetch(*used_pf);
    } else {
      Check(hipMemcpy(b_engram_rows_, rows.data(), rows.size() * sizeof(float),
                      hipMemcpyHostToDevice),
            "engram batch rows");
      Check(hipMemcpy(b_engram_valid_, valid.data(),
                      valid.size() * sizeof(float), hipMemcpyHostToDevice),
            "engram batch valid");
    }
    CheckKernel(hy4_engram_rows_norm_batch(
                    b_engram_rows_, l.engram_lookup_norm.as<float>(),
                    b_engram_valid_, count, config_.engram_columns,
                    config_.engram_head_dim, 1.1920929e-07F),
                "engram batch norm");
    if (layer_probes_) {
      const std::uint32_t rows = NanProbeRows(count, il, 4);
      const std::uint32_t width = config_.engram_columns * config_.engram_head_dim;
      NanProbe(il * kNanProbes + 4,
               b_engram_rows_ + static_cast<std::size_t>(count - rows) * width,
               rows * width);
    }
    const bool slice_engram = SlicedExchangeEligible(count, 1024u);
    if (slice_engram) {
      ProjectEngramSliced(l, il, count);
    } else {
      // engram_kv is Q8_0 in this checkpoint: route it through the quantized
      // MMQ path instead of the scalar dense kernel (which read the same row
      // once per token).
      DenseMatmulN(l.engram_kv, b_engram_rows_, b_engram_kv_, hidden * (hc + 1),
                   count, config_.engram_columns * config_.engram_head_dim);
      if (layer_probes_) {
        // 15: the Engram KV as the projection left it, before its reduce.
        const std::uint32_t probe_rows = NanProbeRows(count, il, 15);
        const std::uint32_t width = hidden * (hc + 1);
        NanProbe(il * kNanProbes + 15,
                 b_engram_kv_ +
                     static_cast<std::size_t>(count - probe_rows) * width,
                 probe_rows * width);
      }
      if (const char* p = std::getenv("HY4_DUMP_ENGRAM")) {
        DumpBuffer((std::string(p) + ".pre").c_str(), b_engram_kv_,
                   count * hidden * (hc + 1));
        DumpBuffer((std::string(p) + ".rows").c_str(), b_engram_rows_,
                   count * config_.engram_columns * config_.engram_head_dim);
        DumpBuffer((std::string(p) + ".valid").c_str(), b_engram_valid_,
                   count * config_.engram_columns);
      }
      if (std::getenv("HY4_SPEC_DEBUG") != nullptr) {
        std::fprintf(stderr, "[eng] batch il=%u n=%u ar=%llu\n", il, count,
                     static_cast<unsigned long long>(ar_count_));
      }
      if (tp_attn_) {
        if (std::getenv("HY4_EXPERT_TIMING") != nullptr) {
          const auto ar0 = std::chrono::steady_clock::now();
          AllReduce(b_engram_kv_, count * hidden * (hc + 1), kArEngram,
                    static_cast<std::int32_t>(il));
          if (hipStreamSynchronize(nullptr) != hipSuccess) {
            throw std::runtime_error("ar timing sync");
          }
          ar_engram_ms_ += std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - ar0)
                               .count();
        } else {
          AllReduce(b_engram_kv_, count * hidden * (hc + 1), kArEngram,
                    static_cast<std::int32_t>(il));
        }
      }
      if (const char* p = std::getenv("HY4_DUMP_ENGRAM")) {
        DumpBuffer((std::string(p) + ".post").c_str(), b_engram_kv_,
                   count * hidden * (hc + 1));
      }
      CheckKernel(hy4_add_bias_batch(b_engram_kv_, l.engram_kv_b.as<float>(),
                                     count, hidden * (hc + 1)),
                  "engram batch bias");
      if (layer_probes_) {
        const std::uint32_t rows = NanProbeRows(count, il, 5);
        const std::uint32_t width = hidden * (hc + 1);
        NanProbe(il * kNanProbes + 5,
                 b_engram_kv_ + static_cast<std::size_t>(count - rows) * width,
                 rows * width);
      }
      CheckKernel(hy4_engram_gate_batch(
                      b_hc_state_, b_engram_kv_, l.engram_gate.as<float>(),
                      l.engram_hc_scale.as<float>(),
                      l.engram_pre_gamma.as<float>(), hc, hidden, count,
                      1.1920929e-07F),
                  "engram batch gate");
    }
    if (layer_probes_) {
      const std::uint32_t rows = NanProbeRows(count, il, 6);
      const std::uint32_t width = hc * hidden;
      NanProbe(il * kNanProbes + 6,
               b_hc_state_ + static_cast<std::size_t>(count - rows) * width,
               rows * width);
      EngramKeepLayer(il, count);
    }
    if (std::getenv("HY4_DETAIL_TIMING") != nullptr ||
        Hy4FileExists("/tmp/hy4-detail-timing")) {
      const auto gather_t2 = std::chrono::steady_clock::now();
      const auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
      };
      const double gather_wait = ms(gather_t0, gather_t1);
      const double io_ms = pf_gather_ms >= 0.0 ? pf_gather_ms : gather_wait;
      std::fprintf(stderr,
                   "[hy4] engram batch: il=%u io=%.1f gather=%.1f total=%.1f "
                   "ms rows=%llu/%llu hits=%llu/%llu reads=%llu bytes=%llu\n",
                   il, io_ms, gather_wait, ms(gather_t0, gather_t2),
                   static_cast<unsigned long long>(gather_stats.unique_rows),
                   static_cast<unsigned long long>(gather_stats.requested_rows),
                   static_cast<unsigned long long>(gather_stats.cache_hits),
                   static_cast<unsigned long long>(gather_stats.unique_rows),
                   static_cast<unsigned long long>(gather_stats.read_ops),
                   static_cast<unsigned long long>(gather_stats.bytes_read));
    }
    (void)il;
  }

  // Each session's contiguous row run of a batch, hashed against that
  // session's own history. Passing the whole run lets HashBatch use earlier
  // rows of the same verify block as prior context instead of treating every
  // row as a one-token pass over the pre-batch history.
  void HashEngramRuns(const DeviceLayer& l, std::span<const int> tokens,
                      const std::vector<std::uint32_t>& tok_state,
                      const std::vector<std::uint32_t>& tok_pos,
                      std::vector<hy4::EngramHash>* hashes) const {
    const std::uint32_t count = static_cast<std::uint32_t>(tokens.size());
    hashes->resize(count);
    std::uint32_t t = 0;
    while (t < count) {
      const std::uint32_t sidx = tok_state[t];
      std::uint32_t end = t + 1;
      while (end < count && tok_state[end] == sidx) ++end;
      State& s = *batch_states_[sidx];
      std::vector<hy4::EngramHash> run_hashes;
      const auto sub = tokens.subspan(t, end - t);
      std::vector<std::int32_t> sub_i32(sub.begin(), sub.end());
      std::vector<std::int32_t> tok_scratch;
      std::vector<std::int32_t> hist_scratch;
      hasher_->HashBatch(
          static_cast<std::uint32_t>(l.engram_index),
          MaskEngramSlice(s, sub_i32, tok_pos[t], &tok_scratch),
          MaskEngramHistory(s, &hist_scratch), tok_pos[t], &run_hashes);
      for (std::uint32_t i = 0; i < end - t; ++i) {
        (*hashes)[t + i] = std::move(run_hashes[i]);
      }
      t = end;
    }
  }

  void ProjectEngramSliced(const DeviceLayer& l, std::uint32_t il,
                           std::uint32_t count) {
    const std::uint32_t hc = config_.hc_mult;
    const std::uint32_t hidden = config_.hidden_size;
    const std::uint32_t out_w = hidden * (hc + 1);
    const std::uint32_t in_w =
        config_.engram_columns * config_.engram_head_dim;
    const std::uint32_t chunk = std::min(ArChunkFloats(), 24u << 20);
    const std::uint32_t slice_rows =
        std::max<std::uint32_t>(128u, (chunk / out_w) & ~63u);
    std::vector<std::uint32_t> sizes, first;
    std::vector<std::uint8_t> halves;
    for (std::uint32_t row = 0; row < count; row += slice_rows) {
      const std::uint32_t n = std::min(slice_rows, count - row);
      sizes.push_back(n);
      first.push_back(row);
      halves.push_back(
          UseArF16(kArEngram,
                   static_cast<std::uint32_t>(std::min<std::size_t>(
                       static_cast<std::size_t>(n) * out_w, std::size_t(1) << 20)))
              ? 1
              : 0);
    }
    ArmArProfile();
    if (!ar_samples_.empty()) DrainArProfile();
    std::vector<Communicator::QueuedPartial> queued(sizes.size());
    std::vector<std::array<hipEvent_t, 4>> profiles(sizes.size());
    for (auto& profile : profiles) profile.fill(nullptr);
    const auto finish_slice = [&](std::uint32_t d) {
      const std::uint32_t d_rows = sizes[d];
      const std::size_t d_off = static_cast<std::size_t>(first[d]) * out_w;
      const std::size_t d_h =
          static_cast<std::size_t>(first[d]) * hc * hidden;
      FinishSliced(queued[d], b_engram_kv_ + d_off, d_rows * out_w,
                   halves[d] != 0, kArEngram, profiles[d].data());
      CheckKernel(hy4_add_bias_batch(b_engram_kv_ + d_off,
                                     l.engram_kv_b.as<float>(), d_rows, out_w),
                  "engram batch bias");
      CheckKernel(hy4_engram_gate_batch(
                      b_hc_state_ + d_h, b_engram_kv_ + d_off,
                      l.engram_gate.as<float>(), l.engram_hc_scale.as<float>(),
                      l.engram_pre_gamma.as<float>(), hc, hidden, d_rows,
                      1.1920929e-07F),
                  "engram batch gate");
    };
    for (std::uint32_t s = 0; s < sizes.size(); ++s) {
      const std::uint32_t s_rows = sizes[s];
      DenseMatmulN(l.engram_kv,
                   b_engram_rows_ + static_cast<std::size_t>(first[s]) * in_w,
                   b_engram_kv_ + static_cast<std::size_t>(first[s]) * out_w,
                   out_w, s_rows, in_w);
      if (s >= 2) finish_slice(s - 2);
      StartSliced(b_engram_kv_ + static_cast<std::size_t>(first[s]) * out_w,
                  s_rows * out_w, &queued[s], halves[s] != 0,
                  profiles[s].data());
    }
    for (std::uint32_t s = sizes.size() > 2 ? sizes.size() - 2 : 0;
         s < sizes.size(); ++s) {
      finish_slice(s);
    }
    (void)il;
  }

  void ApplyEngramPrefetch(const DeviceLayer& l, std::uint32_t il,
                           const EngramPrefetch& pf, std::uint32_t count) {
    const std::uint32_t hc = config_.hc_mult;
    const std::uint32_t hidden = config_.hidden_size;
    UploadEngramPrefetch(pf);
    CheckKernel(hy4_engram_rows_norm_batch(
                    b_engram_rows_, l.engram_lookup_norm.as<float>(),
                    b_engram_valid_, count, config_.engram_columns,
                    config_.engram_head_dim, 1.1920929e-07F),
                "batch engram norm");
    if (SlicedExchangeEligible(count, 1024u)) {
      ProjectEngramSliced(l, il, count);
      return;
    }
    DenseMatmulN(l.engram_kv, b_engram_rows_, b_engram_kv_,
                 hidden * (hc + 1), count,
                 config_.engram_columns * config_.engram_head_dim);
    if (tp_attn_) {
      AllReduce(b_engram_kv_, count * hidden * (hc + 1), kArEngram,
                static_cast<std::int32_t>(il));
    }
    CheckKernel(hy4_add_bias_batch(b_engram_kv_, l.engram_kv_b.as<float>(),
                                   count, hidden * (hc + 1)),
                "batch engram bias");
    CheckKernel(hy4_engram_gate_batch(
                    b_hc_state_, b_engram_kv_, l.engram_gate.as<float>(),
                    l.engram_hc_scale.as<float>(),
                    l.engram_pre_gamma.as<float>(), hc, hidden, count,
                    1.1920929e-07F),
                "batch engram gate");
    (void)il;
  }

  // One projection/gate for a batch of Engram rows already gathered.
  void ApplyEngramRows(const DeviceLayer& l, std::uint32_t il,
                       const std::vector<float>& rows,
                       const std::vector<float>& valid, std::uint32_t count) {
    const std::uint32_t hc = config_.hc_mult;
    const std::uint32_t hidden = config_.hidden_size;
    Check(hipMemcpy(b_engram_rows_, rows.data(), rows.size() * sizeof(float),
                    hipMemcpyHostToDevice),
          "batch engram rows");
    Check(hipMemcpy(b_engram_valid_, valid.data(),
                    valid.size() * sizeof(float), hipMemcpyHostToDevice),
          "batch engram valid");
    CheckKernel(hy4_engram_rows_norm_batch(
                    b_engram_rows_, l.engram_lookup_norm.as<float>(),
                    b_engram_valid_, count, config_.engram_columns,
                    config_.engram_head_dim, 1.1920929e-07F),
                "batch engram norm");
    const bool slice_engram = SlicedExchangeEligible(count, 1024u);
    if (slice_engram) {
      ProjectEngramSliced(l, il, count);
      return;
    }
    DenseMatmulN(l.engram_kv, b_engram_rows_, b_engram_kv_,
                 hidden * (hc + 1), count,
                 config_.engram_columns * config_.engram_head_dim);
    if (tp_attn_) {
      AllReduce(b_engram_kv_, count * hidden * (hc + 1), kArEngram,
                static_cast<std::int32_t>(il));
    }
    CheckKernel(hy4_add_bias_batch(b_engram_kv_, l.engram_kv_b.as<float>(),
                                   count, hidden * (hc + 1)),
                "batch engram bias");
    CheckKernel(hy4_engram_gate_batch(
                    b_hc_state_, b_engram_kv_, l.engram_gate.as<float>(),
                    l.engram_hc_scale.as<float>(),
                    l.engram_pre_gamma.as<float>(), hc, hidden, count,
                    1.1920929e-07F),
                "batch engram gate");
    (void)il;
  }

  // The same for hashes gathered here, on the engine's thread.
  void ApplyEngramHashes(const DeviceLayer& l, std::uint32_t il,
                         const std::vector<hy4::EngramHash>& hashes,
                         std::uint32_t count) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> rows;
    std::vector<float> valid(
        static_cast<std::size_t>(count) * config_.engram_columns);
    hy4::EngramGatherStats gather_stats;
    engram_store_->GatherBatch(hashes, &rows, &gather_stats);
    const auto t1 = std::chrono::steady_clock::now();
    for (std::uint32_t t = 0; t < count; ++t) {
      for (std::uint32_t c = 0; c < config_.engram_columns; ++c) {
        valid[static_cast<std::size_t>(t) * config_.engram_columns + c] =
            hashes[t].valid[c];
      }
    }
    ApplyEngramRows(l, il, rows, valid, count);
    if (std::getenv("HY4_DETAIL_TIMING") != nullptr ||
        Hy4FileExists("/tmp/hy4-detail-timing")) {
      const auto t2 = std::chrono::steady_clock::now();
      const auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
      };
      std::fprintf(stderr,
                   "[hy4] engram batch: il=%u io=%.1f wait=%.1f total=%.1f ms "
                   "rows=%llu/%llu hits=%llu/%llu reads=%llu bytes=%llu\n",
                   il, ms(t0, t1), ms(t0, t1), ms(t0, t2),
                   static_cast<unsigned long long>(gather_stats.unique_rows),
                   static_cast<unsigned long long>(gather_stats.requested_rows),
                   static_cast<unsigned long long>(gather_stats.cache_hits),
                   static_cast<unsigned long long>(gather_stats.unique_rows),
                   static_cast<unsigned long long>(gather_stats.read_ops),
                   static_cast<unsigned long long>(gather_stats.bytes_read));
    }
  }

  void AddEngram(const DeviceLayer& l, std::uint32_t il,
                 int token, std::uint32_t pos) {
    const std::uint32_t hc = config_.hc_mult;
    const std::uint32_t hidden = config_.hidden_size;
    hy4::EngramHash hash;
    const int masked_token =
        (current_->HasVisionRope() && current_->rope.ContainsImageToken(pos))
            ? -1
            : token;
    std::vector<std::int32_t> hist_scratch;
    hasher_->HashToken(static_cast<std::uint32_t>(l.engram_index), masked_token,
                       MaskEngramHistory(*current_, &hist_scratch), pos, &hash);
    const auto gather_start = std::chrono::steady_clock::now();
    std::vector<float> rows;
    engram_store_->GatherBatch(std::span<const hy4::EngramHash>(&hash, 1),
                               &rows);
    const auto gather_end = std::chrono::steady_clock::now();
    Check(hipMemcpy(engram_rows_dev_, rows.data(),
                    rows.size() * sizeof(float), hipMemcpyHostToDevice),
          "engram rows H2D");
    Check(hipMemcpy(engram_valid_dev_, hash.valid.data(),
                    hash.valid.size() * sizeof(float), hipMemcpyHostToDevice),
          "engram valid H2D");
    CheckKernel(hy4_engram_rows_norm(
                    engram_rows_dev_, l.engram_lookup_norm.as<float>(),
                    engram_valid_dev_, config_.engram_columns,
                    config_.engram_head_dim, 1.1920929e-07F),
                "engram rows norm");
    DenseMatvec(l.engram_kv, engram_rows_dev_, engram_kv_dev_,
                hidden * (hc + 1),
                config_.engram_columns * config_.engram_head_dim);
    const auto ar_start = std::chrono::steady_clock::now();
    if (std::getenv("HY4_SPEC_DEBUG") != nullptr) {
      std::fprintf(stderr, "[eng] token il=%u ar=%llu\n", il,
                   static_cast<unsigned long long>(ar_count_));
    }
    AllReduce(engram_kv_dev_, hidden * (hc + 1), kArEngram);
    const auto ar_end = std::chrono::steady_clock::now();
    if (std::getenv("HY4_DETAIL_TIMING") != nullptr) {
      const auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
      };
      std::fprintf(stderr, "[hy4] engram gather %.1f ar %.1f ms\n",
                   ms(gather_start, gather_end), ms(ar_start, ar_end));
    }
    CheckKernel(hy4_add_bias(engram_kv_dev_, l.engram_kv_b.as<float>(),
                             hidden * (hc + 1)),
                "engram kv bias");
    CheckKernel(hy4_engram_gate(hc_state_, engram_kv_dev_,
                                l.engram_gate.as<float>(),
                                l.engram_hc_scale.as<float>(),
                                l.engram_pre_gamma.as<float>(), hc, hidden,
                                1.1920929e-07F),
                "engram gate");
    (void)il;
  }

  // Per-position argmax for a speculative verify batch: run the head once over
  // all T rows (one pass over the vocab weights) and reduce on the host.
  static constexpr std::uint32_t kMaxBatchVerifyRows = 64;

  void ChunkArgmax(std::uint32_t T, std::vector<std::int32_t>* out,
                   bool need_full_logits = false, std::uint32_t first = 0,
                   bool rank0_only_logits = false) {
    if (const bool trace = Hy4FileExists("/tmp/hy4-mixed-debug")) {
      (void)trace;
      std::fprintf(stderr, "[mixed] chunk_argmax T=%u first=%u\n", T, first);
      std::fflush(stderr);
    }
    // A mixed pass ends with the decode rows: only their last `T - first`
    // rows need a token, so the head sees just those. The scratch is sized
    // for a verify block, which bounds the decode rows, not the pass.
    if (first >= T || T - first > kMaxBatchVerifyRows) {
      throw std::runtime_error("verify row count out of range");
    }
    const std::uint32_t rows_out = T - first;
    const bool head_timing = std::getenv("HY4_DETAIL_TIMING") != nullptr ||
                             Hy4FileExists("/tmp/hy4-detail-timing");
    const auto h0 = std::chrono::steady_clock::now();
    const std::uint32_t hc = config_.hc_mult;
    const std::uint32_t hidden = config_.hidden_size;
    float* const first_hc = b_hc_state_ + static_cast<std::size_t>(first) *
                                               hc * hidden;
    if (verify_hc_mixes_ == nullptr) {
      verify_hc_mixes_ = NewDevice<float>(
          static_cast<std::size_t>(kMaxBatchVerifyRows) * 2 * hc);
      verify_hc_pre_ = NewDevice<float>(
          static_cast<std::size_t>(kMaxBatchVerifyRows) * hc);
      verify_final_ = NewDevice<float>(
          static_cast<std::size_t>(kMaxBatchVerifyRows) * hidden);
      verify_rows_ = NewDevice<float>(
          static_cast<std::size_t>(kMaxBatchVerifyRows) * hidden);
      verify_logits_ = NewDevice<float>(
          static_cast<std::size_t>(kMaxBatchVerifyRows) * config_.vocab_size);
      verify_argmax_ = NewDevice<std::int32_t>(kMaxBatchVerifyRows);
      step_argmax_ = NewDevice<std::int32_t>(1);
    }
    CheckKernel(hy4_rms_norm(first_hc, nullptr, b_flat_, rows_out, hc * hidden,
                             config_.rms_eps),
                "verify hc norm");
    DenseMatmulN(output_hc_fn_, b_flat_, verify_hc_mixes_, hc, rows_out,
                 hc * hidden);
    CheckKernel(hy4_hc_head_gate_batch(
                    verify_hc_mixes_, output_hc_scale_value_,
                    output_hc_base_.as<float>(), hc, config_.hc_eps, rows_out,
                    verify_hc_pre_),
                "verify hc gate");
    CheckKernel(hy4_hc_reduce_batch(first_hc, verify_hc_pre_, hc, hidden,
                                    rows_out, verify_final_),
                "verify hc reduce");
    CheckKernel(hy4_rms_norm(verify_final_, output_norm_.as<float>(),
                             verify_rows_, rows_out, hidden, config_.rms_eps),
                "verify output norm");
    const auto h1 = std::chrono::steady_clock::now();
    const DeviceTensor& head = TargetHead();
    const bool skip_rank1_head = need_full_logits && rank0_only_logits &&
                                 comm_ && comm_->world_size() > 1 && rank_ != 0;
    if (skip_rank1_head) {
      out->assign(rows_out, 0);
    } else {
      HeadArgmaxRows(head, verify_rows_, verify_logits_, config_.vocab_size,
                     rows_out, hidden, verify_argmax_, !need_full_logits);
      out->resize(rows_out);
      Check(hipMemcpy(out->data(), verify_argmax_,
                      static_cast<std::size_t>(rows_out) * sizeof(std::int32_t),
                      hipMemcpyDeviceToHost),
            "verify argmax host");
    }
    const auto h2 = std::chrono::steady_clock::now();
    if (Hy4FileExists("/tmp/hy4-mixed-debug")) {
      std::fprintf(stderr, "[mixed] chunk_argmax done rows=%u first=%d\n",
                   rows_out, rows_out > 0 ? out->at(0) : -1);
      std::fflush(stderr);
    }
    if (head_timing) {
      const auto h3 = std::chrono::steady_clock::now();
      const auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
      };
      std::fprintf(stderr,
                   "[verify] rows=%u hc=%.1f head=%.1f argmax=%.1f ms\n",
                   rows_out,
                   ms(h0, h1), ms(h1, h2), ms(h2, h3));
    }
  }

  std::vector<int> DraftNext(State& state, int anchor, std::uint32_t count) {
    if (!dfly_loaded_ || state.spec_h == nullptr || !state.spec_valid ||
        count == 0) {
      return {};
    }
    current_ = &state;
    return DflyDraft(state, anchor, count, 0.0F);
  }

  void SyncBatchSpec(std::span<int> firsts,
                     std::span<std::vector<int>> drafts,
                     std::uint32_t max_drafts) {
    if (firsts.size() != drafts.size() || firsts.empty()) {
      throw std::runtime_error("batch spec sync shape mismatch");
    }
    const std::uint32_t n = static_cast<std::uint32_t>(firsts.size());
    if (max_drafts > kMaxBatchVerifyRows) {
      throw std::runtime_error("batch spec width out of range");
    }
    for (const auto& draft : drafts) {
      if (draft.size() > max_drafts) {
        throw std::runtime_error("batch spec draft width out of range");
      }
    }
    if (!comm_ || comm_->world_size() <= 1) return;
    if (!NoStep6()) {
      const std::size_t stride = static_cast<std::size_t>(max_drafts) + 2;
      const std::size_t total_words = static_cast<std::size_t>(n) * stride;
      if (total_words <= 2 * kMaxBatchVerifyRows) {
        if (batch_draft_ids_ == nullptr) {
          batch_draft_ids_ = NewDevice<float>(2 * kMaxBatchVerifyRows);
        }
        std::vector<float> pkt(total_words, 0.0F);
        if (rank_ == 0) {
          for (std::uint32_t i = 0; i < n; ++i) {
            const std::size_t base = static_cast<std::size_t>(i) * stride;
            const std::uint32_t cnt =
                std::min<std::uint32_t>(static_cast<std::uint32_t>(drafts[i].size()),
                                        max_drafts);
            pkt[base] = static_cast<float>(cnt);
            pkt[base + 1] = static_cast<float>(firsts[i]);
            for (std::uint32_t j = 0; j < cnt; ++j) {
              pkt[base + 2 + j] = static_cast<float>(drafts[i][j]);
            }
          }
        }
        Check(hipMemcpy(batch_draft_ids_, pkt.data(),
                        pkt.size() * sizeof(float), hipMemcpyHostToDevice),
              "batch draft sync upload");
        AllReduce(batch_draft_ids_, static_cast<std::uint32_t>(pkt.size()),
                  kArSync);
        Check(hipMemcpy(pkt.data(), batch_draft_ids_,
                        pkt.size() * sizeof(float), hipMemcpyDeviceToHost),
              "batch draft sync download");
        for (std::uint32_t i = 0; i < n; ++i) {
          const std::size_t base = static_cast<std::size_t>(i) * stride;
          std::uint32_t count = static_cast<std::uint32_t>(pkt[base] + 0.5F);
          if (count > max_drafts) count = max_drafts;
          firsts[i] = static_cast<int>(pkt[base + 1] + 0.5F);
          drafts[i].resize(count, 0);
          for (std::uint32_t j = 0; j < count; ++j) {
            drafts[i][j] = static_cast<int>(pkt[base + 2 + j] + 0.5F);
          }
        }
        return;
      }
    }
    // The confidence head can stop different rows at different slots on the
    // two replicated ranks. Synchronize the per-session counts first, then
    // resize both copies to rank 0's width before broadcasting the ids.
    if (batch_draft_counts_ == nullptr) {
      batch_draft_counts_ = NewDevice<float>(kMaxBatchVerifyRows);
    }
    std::vector<float> host_counts(n, 0.0F);
    if (rank_ == 0) {
      for (std::uint32_t i = 0; i < n; ++i) {
        host_counts[i] = static_cast<float>(drafts[i].size());
      }
    }
    Check(hipMemcpy(batch_draft_counts_, host_counts.data(),
                    host_counts.size() * sizeof(float),
                    hipMemcpyHostToDevice),
          "batch draft counts upload");
    AllReduce(batch_draft_counts_, n, kArSync);
    Check(hipMemcpy(host_counts.data(), batch_draft_counts_,
                    host_counts.size() * sizeof(float),
                    hipMemcpyDeviceToHost),
          "batch draft counts download");
    for (std::uint32_t i = 0; i < n; ++i) {
      std::uint32_t count =
          static_cast<std::uint32_t>(host_counts[i] + 0.5F);
      if (count > max_drafts) count = max_drafts;
      drafts[i].resize(count, 0);
    }
    const std::size_t stride = static_cast<std::size_t>(max_drafts) + 1;
    if (batch_draft_ids_ == nullptr) {
      batch_draft_ids_ = NewDevice<float>(2 * kMaxBatchVerifyRows);
    }
    std::vector<float> ids(static_cast<std::size_t>(n) * stride, 0.0F);
    if (rank_ == 0) {
      for (std::uint32_t i = 0; i < n; ++i) {
        const std::size_t base = static_cast<std::size_t>(i) * stride;
        ids[base] = static_cast<float>(firsts[i]);
        for (std::uint32_t j = 0; j < drafts[i].size(); ++j) {
          ids[base + 1 + j] = static_cast<float>(drafts[i][j]);
        }
      }
    }
    Check(hipMemcpy(batch_draft_ids_, ids.data(),
                    ids.size() * sizeof(float), hipMemcpyHostToDevice),
          "batch draft ids upload");
    AllReduce(batch_draft_ids_, static_cast<std::uint32_t>(ids.size()), kArSync);
    Check(hipMemcpy(ids.data(), batch_draft_ids_,
                    ids.size() * sizeof(float), hipMemcpyDeviceToHost),
          "batch draft ids download");
    for (std::uint32_t i = 0; i < n; ++i) {
      const std::size_t base = static_cast<std::size_t>(i) * stride;
      firsts[i] = static_cast<int>(ids[base] + 0.5F);
      for (std::uint32_t j = 0; j < drafts[i].size(); ++j) {
        drafts[i][j] = static_cast<int>(ids[base + 1 + j] + 0.5F);
      }
    }
  }

  bool SyncRank0Flag(bool local_flag) {
    if (!comm_ || comm_->world_size() <= 1) return local_flag;
    if (draft_count_ == nullptr) draft_count_ = NewDevice<float>(1);
    const float v = (rank_ == 0 && local_flag) ? 1.0F : 0.0F;
    Check(hipMemcpy(draft_count_, &v, sizeof(v), hipMemcpyHostToDevice),
          "rank0 flag sync upload");
    AllReduce(draft_count_, 1, kArSync);
    float synced = 0.0F;
    Check(hipMemcpy(&synced, draft_count_, sizeof(synced),
                    hipMemcpyDeviceToHost),
          "rank0 flag sync download");
    return synced >= 0.5F;
  }

  // Step 24/25: ONE 4-byte AllReduce makes the multi-image DP entry decision
  // deadlock-free even if /tmp/hy4-no-step24-imgdp is set on one rank only.
  bool SyncTp2BoolAnd(bool local_enable) {
    if (!comm_ || comm_->world_size() != 2) return false;
    if (tp_vit_sync_ == nullptr) tp_vit_sync_ = NewDevice<float>(2);
    const float local_val = local_enable ? 1.0F : 0.0F;
    Check(hipMemcpy(tp_vit_sync_, &local_val, sizeof(local_val),
                    hipMemcpyHostToDevice),
          "tp vit bool sync upload");
    AllReduce(tp_vit_sync_, 1, kArSync);
    float synced = 0.0F;
    Check(hipMemcpy(&synced, tp_vit_sync_, sizeof(synced),
                    hipMemcpyDeviceToHost),
          "tp vit bool sync download");
    return synced >= 1.5F;
  }

  // Step 25: ONE 8-byte AllReduce makes the TP2 ViT decision deadlock-free even
  // if a toggle or an LRU eviction happens asymmetrically on one rank. Both
  // ranks agree on whether to use TP2 and, when they do, whether both already
  // hold the embedding (a cache hit skips the collectives entirely).
  void SyncTpVitDecision(bool local_enable, bool local_hit,
                         bool* both_enable, bool* both_hit) {
    if (!comm_ || comm_->world_size() != 2) {
      *both_enable = false;
      *both_hit = false;
      return;
    }
    if (tp_vit_sync_ == nullptr) tp_vit_sync_ = NewDevice<float>(2);
    const float local_vals[2] = {local_enable ? 1.0F : 0.0F,
                                 local_hit ? 1.0F : 0.0F};
    Check(hipMemcpy(tp_vit_sync_, local_vals, sizeof(local_vals),
                    hipMemcpyHostToDevice),
          "tp vit decision sync upload");
    AllReduce(tp_vit_sync_, 2, kArSync);
    float synced[2] = {0.0F, 0.0F};
    Check(hipMemcpy(synced, tp_vit_sync_, sizeof(synced),
                    hipMemcpyDeviceToHost),
          "tp vit decision sync download");
    *both_enable = synced[0] >= 1.5F;
    *both_hit = synced[1] >= 1.5F;
  }

  // One speculative cycle. `token` is the next token to emit. In the steady
  // state it was produced by the previous verify row and `spec_h_` already
  // holds the target hidden state of the token before it. The MTP head drafts
  // from that pair, then a single batched trunk pass verifies the pending token
  // and all drafts together. Keeping the hidden row of the accepted prefix lets
  // the next cycle reuse the same batched forward instead of feeding the pending
  // token separately.
  std::vector<int> SpeculativeDecode(
      State& state, int token, std::uint32_t k, std::uint32_t* accepted_out,
      std::uint32_t* drafted_out, const Hy4Engine::ConstraintPicker* picker,
      bool first_fresh, int* synced_first = nullptr,
      const Hy4Engine::SampleVerifier* verifier = nullptr) {
    current_ = &state;
    if (k > kMaxDraft) throw std::runtime_error("bad draft width");
    const bool use_verifier = verifier != nullptr;
    const bool tp_active = comm_ && comm_->world_size() > 1;
    const bool is_rank0 = !tp_active || rank_ == 0;
    // Cache restore and other out-of-band entry points may not have a saved
    // row. Feed the pending token once in that case; normal decode always has
    // spec_h_ from the previous verify batch or from the final prefill row.
    bool consumed_pending = false;
    if (!state.spec_valid && first_fresh && comm_ && comm_->world_size() > 1) {
      if (draft_count_ == nullptr) draft_count_ = NewDevice<float>(1);
      const float local_tok = rank_ == 0 ? static_cast<float>(token) : 0.0F;
      Check(hipMemcpy(draft_count_, &local_tok, sizeof(local_tok),
                      hipMemcpyHostToDevice),
            "fresh pending sync upload");
      AllReduce(draft_count_, 1, kArSync);
      float synced_tok = 0.0F;
      Check(hipMemcpy(&synced_tok, draft_count_, sizeof(synced_tok),
                      hipMemcpyDeviceToHost),
            "fresh pending sync download");
      token = synced_tok >= 0.0F ? static_cast<int>(synced_tok + 0.5F) : 0;
    }
    if (synced_first != nullptr) *synced_first = token;
    int first = token;
    if (!state.spec_valid) {
      Evaluate(state, token, false);
      consumed_pending = true;
      if (step_argmax_ == nullptr) {
        step_argmax_ = NewDevice<std::int32_t>(1);
      }
      CheckKernel(hy4_argmax_rows(logits_, 1, config_.vocab_size, step_argmax_),
                  "step argmax");
      std::int32_t a32 = 0;
      Check(hipMemcpy(&a32, step_argmax_, sizeof(a32), hipMemcpyDeviceToHost),
            "step argmax host");
      first = static_cast<int>(a32);
    }
    const std::uint32_t base = static_cast<std::uint32_t>(state.tokens.size());
    const auto t_cycle0 = std::chrono::steady_clock::now();
    const auto t_draft0 = std::chrono::steady_clock::now();
    if (k > 7) k = 7;
    constexpr std::size_t kDraftSyncCap = 2u + 2u * kMaxTreeNodes;
    const bool force_tree_verify = Hy4FileExists("/tmp/hy4-force-tree-verify");
    const bool has_grammar = use_verifier && verifier->has_constraint;
    const bool step20_grammar = has_grammar && Step20GrammarEnabled();
    const bool use_tree_spec =
        (k > 1u || (k > 0u && force_tree_verify)) && picker == nullptr &&
        (!use_verifier || Step18TreeEnabled()) &&
        dfly_loaded_ && !dfly_corr_attn_ &&
        !Hy4FileExists("/tmp/hy4-no-dfly") &&
        !Hy4FileExists("/tmp/hy4-no-tree-spec") &&
        std::getenv("HY4_NO_TREE_SPEC") == nullptr &&
        current_->vision_prompt == nullptr && !state.HasVisionRope();
    std::vector<int> drafts;
    std::uint32_t n_draft = 0;
    bool pld_bypass_used = false;
    auto t_draft1 = t_draft0;
    if (k > 0) {
      bool need_sync = true;
      bool grammar_fast_path = false;
      // Step 20 P1.2 zero-DFly2 grammar fast-forward: when steady-state
      // deterministic grammar forces >= min(k, 4) tokens, skip the DFly2
      // neural draft completely on both ranks and verify the forced chain.
      // Sync Rank 0's live toggle decision on TP2 so toggling /tmp mid-flight
      // can never cause a collective size mismatch between ranks.
      if (has_grammar && !first_fresh && !consumed_pending &&
          !force_tree_verify && verifier->draft_forced) {
        std::vector<int> forced = verifier->draft_forced(k);
        if (forced.size() >= std::min<std::uint32_t>(k, 4u)) {
          const bool allow_fast = SyncRank0Flag(step20_grammar);
          if (allow_fast) {
            drafts = std::move(forced);
            n_draft = static_cast<std::uint32_t>(drafts.size());
            t_draft1 = std::chrono::steady_clock::now();
            need_sync = false;
            grammar_fast_path = true;
          }
        }
      }
      if (grammar_fast_path) {
        // Forced grammar chain ready for direct linear verification.
      } else if (use_tree_spec) {
        float min_accept = (!NoStep6() && !NoStep6Policy()) ? 0.34F : 0.20F;
        if (const char* v = std::getenv("HY4_DFLY_MIN_ACCEPT")) {
          min_accept = std::strtof(v, nullptr);
        }
        if (std::FILE* f = std::fopen("/tmp/hy4-dfly-min-accept", "r")) {
          float file_value = 0.0F;
          if (std::fscanf(f, "%f", &file_value) == 1) min_accept = file_value;
          std::fclose(f);
        }
        DraftTree tree;
        bool tree_tp_synced = false;
        const bool can_pld_bypass =
            !NoStep15() && !NoStep15Pld() && !first_fresh &&
            !consumed_pending && state.pld_cooldown == 0u && k >= 4u &&
            (!use_verifier || k >= 7u) && !force_tree_verify;
        DflyDraftTree(state, first, k, min_accept, &tree, &tree_tp_synced,
                      can_pld_bypass, &pld_bypass_used);
        if (has_grammar) {
          if (step20_grammar && verifier->repair_tree && is_rank0 &&
              verifier->repair_tree(tree.tokens, tree.parents, k)) {
            RebuildDraftTreeMeta(&tree);
          }
          // Authoritatively broadcast rank 0's constrained tree on TP2
          // unconditionally so live Step 20 toggles never desync collectives.
          tree_tp_synced = false;
        }
        t_draft1 = std::chrono::steady_clock::now();
        const bool sync_drafts =
            !Hy4FileExists("/tmp/hy4-dfly-no-sync") &&
            !(tree_tp_synced && !NoStep13() && !NoStep13Dfly());
        if (comm_ && comm_->world_size() > 1 && sync_drafts) {
          if (draft_ids_ == nullptr) {
            draft_ids_ = NewDevice<float>(kDraftSyncCap);
          }
          std::vector<float> pkt(kDraftSyncCap, 0.0F);
          if (rank_ == 0) {
            const std::uint32_t cnt_m = std::max<std::uint32_t>(
                1u, std::min<std::uint32_t>(
                        static_cast<std::uint32_t>(tree.tokens.size()),
                        kMaxTreeNodes));
            pkt[0] = static_cast<float>(cnt_m);
            pkt[1] = static_cast<float>(first);
            for (std::uint32_t u = 1u; u < cnt_m; ++u) {
              pkt[2u + (u - 1u)] = static_cast<float>(tree.tokens[u]);
              pkt[2u + kMaxTreeNodes + (u - 1u)] =
                  static_cast<float>(tree.parents[u]);
            }
          }
          Check(hipMemcpy(draft_ids_, pkt.data(), kDraftSyncCap * sizeof(float),
                          hipMemcpyHostToDevice),
                "tree draft sync upload");
          AllReduce(draft_ids_, static_cast<std::uint32_t>(kDraftSyncCap),
                    kArSync);
          Check(hipMemcpy(pkt.data(), draft_ids_, kDraftSyncCap * sizeof(float),
                          hipMemcpyDeviceToHost),
                "tree draft sync download");
          const std::uint32_t cnt_m = std::max<std::uint32_t>(
              1u, std::min<std::uint32_t>(
                      static_cast<std::uint32_t>(pkt[0] + 0.5F),
                      kMaxTreeNodes));
          first = pkt[1] >= 0.0F ? static_cast<int>(pkt[1] + 0.5F) : 0;
          tree.tokens.resize(cnt_m, 0);
          tree.parents.resize(cnt_m, -1);
          tree.tokens[0] = first;
          tree.parents[0] = -1;
          for (std::uint32_t u = 1u; u < cnt_m; ++u) {
            const float tf = pkt[2u + (u - 1u)];
            const float pf = pkt[2u + kMaxTreeNodes + (u - 1u)];
            tree.tokens[u] = tf >= 0.0F ? static_cast<int>(tf + 0.5F) : 0;
            const std::int32_t raw_p =
                pf >= 0.0F ? static_cast<std::int32_t>(pf + 0.5F) : 0;
            tree.parents[u] =
                (raw_p >= 0 && raw_p < static_cast<std::int32_t>(u)) ? raw_p
                                                                     : 0;
          }
          RebuildDraftTreeMeta(&tree);
        }
        need_sync = false;
        if (tree.has_branch || force_tree_verify) {
          const std::uint32_t m =
              static_cast<std::uint32_t>(tree.tokens.size());
          EnsureTreeScratch();
          PrefillChunk(tree.tokens, false, nullptr, false, 0, &tree);
          const auto t_prefill = std::chrono::steady_clock::now();
          std::vector<std::int32_t> argmax;
          ChunkArgmax(m, &argmax, use_verifier, 0, use_verifier);
          std::vector<float> tree_logits;
          if (use_verifier && is_rank0) {
            tree_logits.resize(static_cast<std::size_t>(m) *
                               config_.vocab_size);
            Check(hipMemcpy(tree_logits.data(), verify_logits_,
                            tree_logits.size() * sizeof(float),
                            hipMemcpyDeviceToHost),
                  "tree verify logits host");
          }
          const auto t_verify = std::chrono::steady_clock::now();
          if (std::getenv("HY4_DETAIL_TIMING") != nullptr ||
              Hy4FileExists("/tmp/hy4-detail-timing")) {
            const auto ms = [](auto a, auto b) {
              return std::chrono::duration<double, std::milli>(b - a).count();
            };
            std::fprintf(stderr,
                         "[hy4] spec cycle: draft %.1f verify %.1f "
                         "(layers %.1f head %.1f) ms\n",
                         ms(t_draft0, t_draft1), ms(t_draft1, t_verify),
                         ms(t_draft1, t_prefill), ms(t_prefill, t_verify));
          }
          std::vector<std::uint32_t> path_nodes = {0u};
          std::array<std::int32_t, kMaxTreeNodes> node_to_depth{};
          node_to_depth.fill(-1);
          node_to_depth[0] = 0;
          bool rescued_by_branch = false;
          std::uint32_t cur_u = 0u;
          int corrected = -1;
          if (!use_verifier) {
            while (true) {
              const std::int32_t target_tok = argmax[cur_u];
              std::int32_t first_child = -1;
              std::int32_t matched_child = -1;
              for (std::uint32_t u = cur_u + 1u; u < m; ++u) {
                if (tree.parents[u] != static_cast<std::int32_t>(cur_u))
                  continue;
                if (first_child < 0) first_child = static_cast<std::int32_t>(u);
                if (static_cast<std::int32_t>(tree.tokens[u]) == target_tok) {
                  matched_child = static_cast<std::int32_t>(u);
                  break;
                }
              }
              if (matched_child < 0) break;
              if (matched_child != first_child) rescued_by_branch = true;
              cur_u = static_cast<std::uint32_t>(matched_child);
              node_to_depth[cur_u] =
                  static_cast<std::int32_t>(path_nodes.size());
              path_nodes.push_back(cur_u);
            }
            corrected = static_cast<int>(argmax[path_nodes.back()]);
          } else {
            bool stopped = false;
            if (is_rank0) {
              const std::size_t vocab = config_.vocab_size;
              while (true) {
                const std::span<const float> row_logits(
                    tree_logits.data() + static_cast<std::size_t>(cur_u) * vocab,
                    vocab);
                bool is_stop = false;
                const int target_tok =
                    verifier->sample_row(row_logits, &is_stop);
                if (is_stop) {
                  corrected = target_tok;
                  stopped = true;
                  break;
                }
                const bool can_accept_more = (path_nodes.size() - 1u) < k;
                std::int32_t first_child = -1;
                std::int32_t matched_child = -1;
                if (can_accept_more) {
                  for (std::uint32_t u = cur_u + 1u; u < m; ++u) {
                    if (tree.parents[u] != static_cast<std::int32_t>(cur_u))
                      continue;
                    if (first_child < 0)
                      first_child = static_cast<std::int32_t>(u);
                    if (tree.tokens[u] == target_tok) {
                      matched_child = static_cast<std::int32_t>(u);
                      break;
                    }
                  }
                }
                if (matched_child < 0) {
                  corrected = target_tok;
                  break;
                }
                if (matched_child != first_child) rescued_by_branch = true;
                verifier->accept_token(target_tok);
                cur_u = static_cast<std::uint32_t>(matched_child);
                node_to_depth[cur_u] =
                    static_cast<std::int32_t>(path_nodes.size());
                path_nodes.push_back(cur_u);
              }
            }
            if (tp_active) {
              if (draft_ids_ == nullptr) {
                draft_ids_ = NewDevice<float>(kDraftSyncCap);
              }
              constexpr std::size_t kTreeDecWords = 3u + kMaxDraft;
              std::array<float, kTreeDecWords> pkt{};
              if (rank_ == 0) {
                const std::uint32_t acc =
                    static_cast<std::uint32_t>(path_nodes.size() - 1u);
                pkt[0] = static_cast<float>(acc);
                pkt[1] = static_cast<float>(corrected);
                pkt[2] = stopped ? 1.0F : 0.0F;
                for (std::uint32_t d = 0u; d < acc && d < kMaxDraft; ++d) {
                  pkt[3u + d] = static_cast<float>(path_nodes[1u + d]);
                }
              }
              Check(hipMemcpy(draft_ids_, pkt.data(),
                              kTreeDecWords * sizeof(float),
                              hipMemcpyHostToDevice),
                    "tree verify decision upload");
              AllReduce(draft_ids_, static_cast<std::uint32_t>(kTreeDecWords),
                        kArSync);
              Check(hipMemcpy(pkt.data(), draft_ids_,
                              kTreeDecWords * sizeof(float),
                              hipMemcpyDeviceToHost),
                    "tree verify decision download");
              if (rank_ != 0) {
                const std::uint32_t acc = std::min<std::uint32_t>(
                    k, pkt[0] >= 0.0F
                           ? static_cast<std::uint32_t>(pkt[0] + 0.5F)
                           : 0u);
                corrected =
                    pkt[1] >= -0.5F ? static_cast<int>(pkt[1] + 0.5F) : -1;
                path_nodes.resize(1u);
                node_to_depth.fill(-1);
                node_to_depth[0] = 0;
                for (std::uint32_t d = 0u; d < acc; ++d) {
                  const std::uint32_t u = std::min<std::uint32_t>(
                      m - 1u,
                      pkt[3u + d] >= 0.0F
                          ? static_cast<std::uint32_t>(pkt[3u + d] + 0.5F)
                          : 0u);
                  node_to_depth[u] =
                      static_cast<std::int32_t>(path_nodes.size());
                  path_nodes.push_back(u);
                }
              }
            }
            (void)stopped;
          }
          const std::uint32_t accepted =
              static_cast<std::uint32_t>(path_nodes.size() - 1u);
          const std::uint32_t count_acc = accepted + 1u;
          const std::uint32_t u_acc = path_nodes[accepted];
          bool non_linear = false;
          for (std::uint32_t d = 0u; d < count_acc; ++d) {
            if (path_nodes[d] != d) {
              non_linear = true;
              break;
            }
          }
          last_consumed_ = (consumed_pending ? 2U : 1U) + accepted;
          if (std::getenv("HY4_SPEC_DEBUG") != nullptr ||
              Hy4FileExists("/tmp/hy4-spec-debug")) {
            const auto ms = [](auto a, auto b) {
              return std::chrono::duration<double, std::milli>(b - a).count();
            };
            std::fprintf(stderr,
                         "[spec-tree] draft=%.1fms verify=%.1fms accepted=%u "
                         "max_d=%u nodes=%u branch=%d rescue=%d consumed=%u\n",
                         ms(t_draft0, t_draft1), ms(t_draft1, t_verify),
                         accepted, tree.max_depth, m,
                         tree.has_branch ? 1 : 0, rescued_by_branch ? 1 : 0,
                         last_consumed_);
            (void)t_cycle0;
          }
          if (non_linear) {
            if (run_layers_ > 64u) {
              throw std::runtime_error("too many layers for tree kv compact");
            }
            Hy4TreeKvCompactMeta kv_meta{};
            for (std::uint32_t il = 0u; il < run_layers_; ++il) {
              kv_meta.caches[il] = state.kv_cache[il];
              kv_meta.ring_cap[il] = layers_[il].is_swa ? SwaRows() : 0u;
            }
            for (std::uint32_t d = 0u; d < count_acc; ++d) {
              kv_meta.accepted_nodes[d] = path_nodes[d];
            }
            CheckKernel(
                hy4_compact_tree_kv_f16(&kv_meta, run_layers_, base, count_acc,
                                        config_.kv_row_width),
                "tree kv compact");
          }
          const std::uint32_t keep = base + count_acc;
          const std::uint32_t kpool =
              std::max<std::uint32_t>(1u, config_.indexer_kpool);
          if (tree_idx_layers_ > 0u &&
              std::getenv("HY4_NO_INDEXER") == nullptr) {
            if (tree_idx_layers_ > 32u) {
              throw std::runtime_error(
                  "too many indexer layers for tree commit");
            }
            const std::uint32_t idx_w = config_.indexer_head_dim;
            const std::uint32_t old_pools = base / kpool;
            const std::uint32_t new_total_pools = keep / kpool;
            const std::uint32_t new_pools =
                new_total_pools > old_pools ? (new_total_pools - old_pools)
                                            : 0u;
            Hy4IdxTreeCommitMeta cmeta{};
            for (std::uint32_t d = 0u; d < count_acc; ++d) {
              cmeta.accepted_nodes[d] = path_nodes[d];
            }
            std::uint32_t lay = 0u;
            for (std::uint32_t il = 0u; il < run_layers_; ++il) {
              if (!layers_[il].owns_indexer) continue;
              IndexerState& ix = state.indexers[il];
              const std::size_t tree_off =
                  static_cast<std::size_t>(lay) * kMaxTreeNodes * idx_w;
              cmeta.src_iv[lay] = tree_idx_iv_ + tree_off;
              cmeta.src_ig[lay] = tree_idx_ig_ + tree_off;
              cmeta.ape[lay] = layers_[il].indexer_kpool_ape.as<float>();
              cmeta.norm_weight[lay] =
                  layers_[il].indexer_kpool_norm.as<float>();
              cmeta.dst_iv[lay] = ix.iv;
              cmeta.dst_ig[lay] = ix.ig;
              cmeta.pool_out[lay] =
                  ix.pool + static_cast<std::size_t>(old_pools) * idx_w;
              cmeta.pool_f16_out[lay] =
                  ix.pool_f16 != nullptr
                      ? ix.pool_f16 +
                            static_cast<std::size_t>(old_pools) * idx_w
                      : nullptr;
              cmeta.pool_norm_out[lay] =
                  ix.pool_norm != nullptr ? ix.pool_norm + old_pools : nullptr;
              cmeta.theta_base[lay] = config_.RopeThetaFor(il);
              ++lay;
            }
            CheckKernel(hy4_indexer_commit_tree(
                            &cmeta, lay, count_acc, base, old_pools * kpool,
                            new_pools, kpool, idx_w, config_.rotary_dim,
                            config_.rms_eps, IndexerRingRows()),
                        "tree indexer commit");
            for (std::uint32_t il = 0u; il < run_layers_; ++il) {
              if (!layers_[il].owns_indexer) continue;
              IndexerState& ix = state.indexers[il];
              ix.pool_count = new_total_pools;
              const bool f16_ok = std::min(ix.pool_f16_synced, old_pools) ==
                                      old_pools &&
                                  ix.pool_f16 != nullptr &&
                                  ix.pool_norm != nullptr && idx_w == 128u;
              ix.pool_f16_synced =
                  f16_ok ? new_total_pools
                         : std::min(ix.pool_f16_synced, new_total_pools);
            }
          } else {
            const std::uint32_t new_total_pools = keep / kpool;
            for (auto& ix : state.indexers) {
              ix.pool_count = new_total_pools;
              ix.pool_f16_synced = std::min(ix.pool_f16_synced, ix.pool_count);
            }
          }
          state.tokens.resize(base);
          for (std::uint32_t d = 0u; d < count_acc; ++d) {
            state.tokens.push_back(tree.tokens[path_nodes[d]]);
          }
          if (!state.dfly_taps.empty() && u_acc < state.dfly_tap_rows) {
            state.dfly_tap_row = u_acc;
            if (non_linear) {
              for (std::size_t slot = 0u; slot < state.dfly_taps.size();
                   ++slot) {
                if (state.dfly_tap_has_sel[slot * kHy4DflyTapRows + u_acc] !=
                    0) {
                  CheckKernel(hy4_remap_tree_cells(
                                  state.dfly_taps[slot] +
                                      static_cast<std::size_t>(u_acc) *
                                          state.dfly_tap_stride,
                                  state.dfly_tap_stride, base, m,
                                  node_to_depth.data()),
                              "tree tap remap");
                }
              }
            }
          } else {
            state.dfly_tap_rows = 0u;
          }
          Check(hipMemcpyAsync(
                    state.spec_h,
                    verify_rows_ +
                        static_cast<std::size_t>(u_acc) * config_.hidden_size,
                    static_cast<std::size_t>(config_.hidden_size) *
                        sizeof(float),
                    hipMemcpyDeviceToDevice, nullptr),
                "spec h tree advance");
          state.spec_valid = true;
          if (pld_bypass_used) {
            if (accepted >= 3u) {
              ++state.pld_streak;
              state.pld_fail_shift = 0u;
              state.pld_cooldown = 0u;
            } else {
              state.pld_streak = 0u;
              state.pld_cooldown =
                  6u << std::min<std::uint32_t>(state.pld_fail_shift, 3u);
              ++state.pld_fail_shift;
            }
          } else if (state.pld_cooldown > 0u) {
            --state.pld_cooldown;
          }
          if (accepted_out != nullptr) *accepted_out = accepted;
          if (drafted_out != nullptr) {
            *drafted_out = std::min<std::uint32_t>(tree.max_depth, k);
          }
          if (synced_first != nullptr && !consumed_pending) {
            *synced_first = first;
          }
          std::vector<int> out;
          out.reserve(accepted + 1u + (consumed_pending ? 1u : 0u));
          if (consumed_pending) out.push_back(first);
          for (std::uint32_t d = 1u; d <= accepted; ++d) {
            out.push_back(tree.tokens[path_nodes[d]]);
          }
          out.push_back(corrected);
          return out;
        }
        n_draft = std::min<std::uint32_t>(
            static_cast<std::uint32_t>(tree.tokens.size() - 1u), k);
        drafts.assign(tree.tokens.begin() + 1,
                      tree.tokens.begin() + 1 + n_draft);
      } else if (dfly_loaded_ && !Hy4FileExists("/tmp/hy4-no-dfly")) {
        // Both TP ranks run the drafter, so their collective sequences match.
        float min_accept = (!NoStep6() && !NoStep6Policy()) ? 0.34F : 0.20F;
        if (const char* v = std::getenv("HY4_DFLY_MIN_ACCEPT")) {
          min_accept = std::strtof(v, nullptr);
        }
        if (std::FILE* f = std::fopen("/tmp/hy4-dfly-min-accept", "r")) {
          float file_value = 0.0F;
          if (std::fscanf(f, "%f", &file_value) == 1) min_accept = file_value;
          std::fclose(f);
        }
        drafts = DflyDraft(state, first, k, min_accept);
        if (step20_grammar && verifier->repair_drafts && is_rank0) {
          (void)verifier->repair_drafts(drafts, k);
        }
      } else if (layers_.size() > config_.num_layers && mtp_e_ != nullptr) {
        drafts.assign(k, 0);
        int cur = first;
        // llama.cpp feeds each draft step the hidden state emitted by the
        // previous draft step, not the trunk row that seeded the chain.
        const float* draft_h = state.spec_h;
        for (std::uint32_t i = 0; i < k; ++i) {
          drafts[i] = MtpPredictNextImpl(cur, base + i, draft_h, false);
          cur = drafts[i];
          draft_h = final_norm_;
        }
      }
      if (need_sync) {
        // DFly2 may stop its block early at the confidence threshold; a shorter
        // verify pass is cheaper and leaves the remaining rows for a later cycle.
        n_draft = static_cast<std::uint32_t>(drafts.size());
        t_draft1 = std::chrono::steady_clock::now();
        // TP2: both ranks must verify the same drafts, so rank 0's chain is
        // broadcast before the batched pass.  The count is rank 0's too: both
        // ranks run the replicated drafter, but a confidence tie at the cutoff
        // must not make their row counts differ.
        const bool sync_drafts = !Hy4FileExists("/tmp/hy4-dfly-no-sync");
        if (comm_ && comm_->world_size() > 1 && sync_drafts) {
          if (!NoStep6()) {
            if (draft_ids_ == nullptr) {
              draft_ids_ = NewDevice<float>(kDraftSyncCap);
            }
            const std::size_t pkt_len = static_cast<std::size_t>(k) + 2;
            std::vector<float> pkt(pkt_len, 0.0f);
            if (rank_ == 0) {
              const std::uint32_t cnt = std::min(n_draft, k);
              pkt[0] = static_cast<float>(cnt);
              pkt[1] = static_cast<float>(first);
              for (std::uint32_t i = 0; i < cnt; ++i) {
                pkt[2 + i] = static_cast<float>(drafts[i]);
              }
            }
            Check(hipMemcpy(draft_ids_, pkt.data(), pkt_len * sizeof(float),
                            hipMemcpyHostToDevice),
                  "draft sync upload");
            AllReduce(draft_ids_, static_cast<std::uint32_t>(pkt_len), kArSync);
            Check(hipMemcpy(pkt.data(), draft_ids_, pkt_len * sizeof(float),
                            hipMemcpyDeviceToHost),
                  "draft sync download");
            n_draft = std::min<std::uint32_t>(
                static_cast<std::uint32_t>(pkt[0] + 0.5f), k);
            first = static_cast<int>(pkt[1] + 0.5f);
            drafts.resize(n_draft, 0);
            for (std::uint32_t i = 0; i < n_draft; ++i) {
              drafts[i] = static_cast<int>(pkt[2 + i] + 0.5f);
            }
          } else {
            if (draft_count_ == nullptr) draft_count_ = NewDevice<float>(1);
            const float local_count =
                rank_ == 0 ? static_cast<float>(n_draft) : 0.0F;
            Check(hipMemcpy(draft_count_, &local_count, sizeof(local_count),
                            hipMemcpyHostToDevice),
                  "draft count upload");
            AllReduce(draft_count_, 1, kArSync);
            float count = 0.0F;
            Check(hipMemcpy(&count, draft_count_, sizeof(count),
                            hipMemcpyDeviceToHost),
                  "draft count download");
            n_draft = static_cast<std::uint32_t>(count + 0.5F);
            if (n_draft > k) n_draft = k;
            drafts.resize(n_draft, 0);
            if (n_draft > 0) {
              std::vector<float> ids(static_cast<std::size_t>(n_draft) + 1,
                                     0.0f);
              if (rank_ == 0) {
                ids[0] = static_cast<float>(first);
                for (std::uint32_t i = 0; i < n_draft; ++i) {
                  ids[i + 1] = static_cast<float>(drafts[i]);
                }
              }
              if (draft_ids_ == nullptr) {
                draft_ids_ = NewDevice<float>(kDraftSyncCap);
              }
              Check(hipMemcpy(draft_ids_, ids.data(),
                              ids.size() * sizeof(float),
                              hipMemcpyHostToDevice),
                    "draft ids upload");
              AllReduce(draft_ids_, static_cast<std::uint32_t>(ids.size()),
                        kArSync);
              Check(hipMemcpy(ids.data(), draft_ids_,
                              ids.size() * sizeof(float),
                              hipMemcpyDeviceToHost),
                    "draft ids download");
              first = static_cast<int>(ids[0] + 0.5f);
              for (std::uint32_t i = 0; i < n_draft; ++i) {
                drafts[i] = static_cast<int>(ids[i + 1] + 0.5f);
              }
            }
          }
        }
      }
    }
    std::vector<int> batch;
    batch.reserve(n_draft + 1);
    batch.push_back(first);
    for (int d : drafts) batch.push_back(d);
    std::vector<std::int32_t> argmax;
    PrefillChunk(batch, false, nullptr);
    const auto t_prefill = std::chrono::steady_clock::now();
    const bool constrained = picker != nullptr;
    const bool need_logits = constrained || use_verifier;
    ChunkArgmax(static_cast<std::uint32_t>(batch.size()), &argmax, need_logits,
                0, use_verifier);
    std::vector<float> constraint_logits;
    if (constrained || (use_verifier && is_rank0)) {
      constraint_logits.resize(batch.size() * config_.vocab_size);
      Check(hipMemcpy(constraint_logits.data(), verify_logits_,
                      constraint_logits.size() * sizeof(float),
                      hipMemcpyDeviceToHost),
            "verify logits host");
    }
    const auto t_verify = std::chrono::steady_clock::now();
    if (std::getenv("HY4_DETAIL_TIMING") != nullptr ||
        Hy4FileExists("/tmp/hy4-detail-timing")) {
      const auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
      };
      std::fprintf(stderr,
                   "[hy4] spec cycle: draft %.1f verify %.1f "
                   "(layers %.1f head %.1f) ms\n",
                   ms(t_draft0, t_draft1), ms(t_draft1, t_verify),
                   ms(t_draft1, t_prefill), ms(t_prefill, t_verify));
    }
    std::uint32_t accepted = 0;
    int corrected = -1;
    if (use_verifier) {
      bool stopped = false;
      if (is_rank0) {
        const std::size_t vocab = config_.vocab_size;
        while (accepted < n_draft) {
          const std::span<const float> row_logits(
              constraint_logits.data() +
                  static_cast<std::size_t>(accepted) * vocab,
              vocab);
          bool is_stop = false;
          const int target_tok = verifier->sample_row(row_logits, &is_stop);
          if (is_stop) {
            corrected = target_tok;
            stopped = true;
            break;
          }
          if (target_tok != drafts[accepted]) {
            corrected = target_tok;
            break;
          }
          verifier->accept_token(target_tok);
          ++accepted;
        }
        if (!stopped && corrected < 0) {
          const std::span<const float> row_logits(
              constraint_logits.data() +
                  static_cast<std::size_t>(accepted) * vocab,
              vocab);
          bool is_stop = false;
          corrected = verifier->sample_row(row_logits, &is_stop);
          stopped = is_stop;
        }
      }
      if (tp_active) {
        if (draft_ids_ == nullptr) {
          draft_ids_ = NewDevice<float>(kDraftSyncCap);
        }
        std::array<float, 3> pkt{};
        if (rank_ == 0) {
          pkt[0] = static_cast<float>(accepted);
          pkt[1] = static_cast<float>(corrected);
          pkt[2] = stopped ? 1.0F : 0.0F;
        }
        Check(hipMemcpy(draft_ids_, pkt.data(), sizeof(pkt),
                        hipMemcpyHostToDevice),
              "linear verify decision upload");
        AllReduce(draft_ids_, 3u, kArSync);
        Check(hipMemcpy(pkt.data(), draft_ids_, sizeof(pkt),
                        hipMemcpyDeviceToHost),
              "linear verify decision download");
        if (rank_ != 0) {
          accepted = std::min<std::uint32_t>(
              n_draft,
              pkt[0] >= 0.0F ? static_cast<std::uint32_t>(pkt[0] + 0.5F) : 0u);
          corrected = pkt[1] >= -0.5F ? static_cast<int>(pkt[1] + 0.5F) : -1;
        }
      }
      (void)stopped;
      if (corrected < 0) {
        throw std::runtime_error("sample verifier returned no token");
      }
    } else if (!constrained) {
      while (accepted < n_draft &&
             argmax[accepted] == static_cast<std::int32_t>(drafts[accepted])) {
        ++accepted;
      }
      corrected = static_cast<int>(argmax[accepted]);
    } else {
      // Each row's allowed set depends on the prefix above it, so the chain is
      // walked once and stops at the first row the constraint would not pick.
      // The caller already accepted the pending token, so the picker's start
      // state sits after it; only a freshly sampled `first` is still ahead.
      std::vector<int> prefix;
      prefix.reserve(static_cast<std::size_t>(n_draft) + 1);
      if (first_fresh) prefix.push_back(first);
      const std::size_t vocab = config_.vocab_size;
      const auto pick = [&](std::uint32_t row) {
        return (*picker)(
            prefix, std::span<const float>(
                        constraint_logits.data() +
                            static_cast<std::size_t>(row) * vocab,
                        vocab));
      };
      while (accepted < n_draft) {
        const int masked = pick(accepted);
        if (masked != drafts[accepted]) break;
        prefix.push_back(masked);
        ++accepted;
      }
      corrected = pick(accepted);
      if (Hy4FileExists("/tmp/hy4-cons-debug")) {
        std::fprintf(stderr,
                     "[cons] first=%d pending=%d ndraft=%u accepted=%u "
                     "corrected=%d prefix=%zu\n",
                     first, first_fresh ? 1 : 0, n_draft, accepted,
                     corrected, prefix.size());
        std::fflush(stderr);
      }
      if (corrected < 0) {
        throw std::runtime_error("constraint picker returned no token");
      }
    }
    last_consumed_ = (consumed_pending ? 2U : 1U) + accepted;
    if (std::getenv("HY4_SPEC_DEBUG") != nullptr ||
        Hy4FileExists("/tmp/hy4-spec-debug")) {
      const auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
      };
      std::fprintf(stderr,
                   "[spec-eng] draft=%.1fms verify=%.1fms accepted=%u k=%u "
                   "hit0=%d hit1=%d consumed=%u\n",
                   ms(t_draft0, t_draft1), ms(t_draft1, t_verify), accepted,
                   n_draft,
                   n_draft > 0 && argmax[0] == drafts[0] ? 1 : 0,
                   n_draft > 1 ? (argmax[1] == drafts[1] ? 1 : 0) : -1,
                   last_consumed_);
      (void)t_cycle0;
    }
    const std::uint32_t keep = base + 1 + accepted;
    if (state.tokens.size() > keep) state.tokens.resize(keep);
    if (!state.dfly_taps.empty()) {
      if (accepted >= state.dfly_tap_base &&
          accepted < state.dfly_tap_base + state.dfly_tap_rows) {
        state.dfly_tap_row = accepted - state.dfly_tap_base;
      } else {
        state.dfly_tap_rows = 0;
      }
    }
    const std::uint32_t kpool = config_.indexer_kpool;
    for (auto& ix : state.indexers) {
      ix.pool_count = keep / kpool;
      ix.pool_f16_synced = std::min(ix.pool_f16_synced, ix.pool_count);
    }
    // The next cycle pairs the corrected pending token with the trunk hidden
    // state of the last consumed token. ChunkArgmax computed exactly that row
    // for every verify position, so no extra single-token pass is needed.
    Check(hipMemcpyAsync(state.spec_h,
                         verify_rows_ + static_cast<std::size_t>(accepted) *
                                            config_.hidden_size,
                         static_cast<std::size_t>(config_.hidden_size) *
                             sizeof(float),
                         hipMemcpyDeviceToDevice, nullptr),
          "spec h advance");
    state.spec_valid = true;
    if (pld_bypass_used) {
      if (accepted >= 3u) {
        ++state.pld_streak;
        state.pld_fail_shift = 0u;
        state.pld_cooldown = 0u;
      } else {
        state.pld_streak = 0u;
        state.pld_cooldown =
            6u << std::min<std::uint32_t>(state.pld_fail_shift, 3u);
        ++state.pld_fail_shift;
      }
    } else if (state.pld_cooldown > 0u) {
      --state.pld_cooldown;
    }
    if (accepted_out != nullptr) *accepted_out = accepted;
    if (drafted_out != nullptr) *drafted_out = n_draft;
    if (synced_first != nullptr && !consumed_pending) {
      *synced_first = first;
    }
    std::vector<int> out;
    // `token` was already selected/emitted by the caller. In steady state the
    // corrected token from the previous cycle is exactly that pending token, so
    // re-emitting it here would duplicate output. The fallback path has one
    // extra freshly sampled token (`first`) that the caller has not seen yet.
    out.reserve(accepted + 1 + (consumed_pending ? 1 : 0));
    if (consumed_pending) out.push_back(first);
    for (std::uint32_t i = 0; i < accepted; ++i) out.push_back(drafts[i]);
    out.push_back(corrected);
    return out;
  }

  void PrefillChunk(std::span<const int> tokens, bool want_logits,
                    std::vector<std::int32_t>* chunk_argmax = nullptr,
                    bool need_full_logits = false,
                    std::uint32_t argmax_first = 0,
                    const DraftTree* tree = nullptr,
                    bool rank0_only_logits = false) {
    if (current_ == nullptr) throw std::runtime_error("no session state");
    if (ar_gate_counters_ == nullptr) {
      Check(hipMalloc(&ar_gate_counters_, kGateWords * sizeof(std::uint32_t)),
            "ar gate counters");
      ResetGateCounters();
    }
    if (ar_recheck_counters_ == nullptr) {
      Check(hipMalloc(&ar_recheck_counters_, 8 * sizeof(std::uint32_t)),
            "ar recheck counters");
      ResetRecheckCounters();
    }
    const bool nan_check = std::getenv("HY4_NAN_CHECK") != nullptr;
    // HY4_AR_PROBES alone probes only the all-reduces: nothing else runs in
    // between, which was seen to hide the fault the probes are after.
    const bool ar_only = !nan_check && std::getenv("HY4_AR_PROBES") != nullptr;
    if ((nan_check || ar_only) && nan_flags_ == nullptr) {
      layer_probes_ = nan_check;
      if (const char* v = std::getenv("HY4_NAN_FOCUS")) {
        // "N": the first N layers; "A-B": layers A to B; "1,11,21": those
        // layers. At most kFocusLayers of them.
        std::vector<std::uint32_t> layers;
        if (std::strchr(v, ',') != nullptr) {
          for (const char* p = v; *p != '\0';) {
            const long n = std::strtol(p, const_cast<char**>(&p), 10);
            if (n >= 0 && n < static_cast<long>(run_layers_)) {
              layers.push_back(static_cast<std::uint32_t>(n));
            }
            if (*p == ',') ++p; else break;
          }
        } else {
          const long first = std::atol(v);
          const char* dash = std::strchr(v, '-');
          const long last = dash != nullptr ? std::atol(dash + 1) : first - 1;
          for (long n = std::max<long>(0, first);
               n <= std::min<long>({last, run_layers_ - 1,
                                    first + static_cast<long>(kFocusLayers) - 1});
               ++n) {
            layers.push_back(static_cast<std::uint32_t>(n));
          }
        }
        layers.resize(std::min<std::size_t>(layers.size(), kFocusLayers));
        focus_index_.assign(run_layers_, -1);
        for (std::size_t at = 0; at < layers.size(); ++at) {
          focus_index_[layers[at]] = static_cast<int>(at);
        }
        focus_layers_ = static_cast<std::uint32_t>(layers.size());
        // HY4_NAN_FOCUS_MASK, as a hex number, keeps only those probes on
        // every row; the others read the last row as usual.
        if (const char* mask = std::getenv("HY4_NAN_FOCUS_MASK")) {
          focus_mask_ = static_cast<std::uint32_t>(std::strtoul(mask, nullptr, 16));
        }
      }
      if (focus_layers_ != 0) {
        Check(hipMalloc(&focus_, static_cast<std::size_t>(kFocusLayers) * kNanProbes *
                                   3 * sizeof(std::uint32_t)),
              "nan focus");
        focus_maxabs_ = NewDevice<int>(1);
        ArmFocus();
      }
      // Probes per layer, then the output head's final-norm and logits
      // slots after them. Per layer, on the last row: 0 the attention output
      // after its reduce, 1 the residual after attention, 2 the block output
      // after the FFN, 3 the residual after the FFN, 4 the normalized Engram
      // rows, 5 the Engram KV, 6 the residual after the Engram gate, 7 the
      // attention output before its reduce, 8 the FFN input norm, 9 the
      // attention input norm, 10 the attention core output, 11 after its wv
      // projection, 12 after its gate, 13 the absorbed query, 14 the
      // attention hyper-connection mixes.
      const std::size_t slots =
          static_cast<std::size_t>(run_layers_) * kNanProbes + 2 +
          kArProbeSlots;
      Check(hipMalloc(&nan_flags_, slots * sizeof(std::uint32_t)),
            "nan flags");
      Check(hipMemset(nan_flags_, 0, slots * sizeof(std::uint32_t)),
            "nan flags clear");
      ar_diag_ = nan_flags_ + slots - kArProbeSlots;
      ar_maxabs_ = reinterpret_cast<int*>(ar_diag_ + 9);
      ResetArProbes();
    }
    if (layer_probes_ && row_heads_ == nullptr) {
      // The last row's buffers of every layer, see ArchiveRow.
      archive_heads_ =
          *std::max_element(config_.heads.begin(), config_.heads.end());
      archive_cells_ = 1;
      for (std::uint32_t il = 0; il < run_layers_; ++il) {
        if (layers_[il].owns_indexer) {
          archive_cells_ = std::max(
              archive_cells_,
              std::max<std::uint32_t>(
                  1, config_.indexer_top_k / config_.indexer_kpool -
                         (config_.indexer_select_tail ? 1U : 0U)) *
                      config_.indexer_kpool +
                  config_.indexer_kpool);
        }
      }
      const std::size_t layers = run_layers_;
      const std::size_t width = config_.hidden_size;
      row_norm_ = NewDevice<float>(layers * width);
      row_out_ = NewDevice<float>(layers * width);
      row_q_ = NewDevice<std::uint16_t>(layers * archive_heads_ *
                                        config_.kv_row_width);
      row_heads_ = NewDevice<float>(layers * archive_heads_ *
                                    config_.kv_lora_rank);
      row_cells_ = NewDevice<std::int32_t>(layers * archive_cells_);
    }
    const std::uint32_t T = static_cast<std::uint32_t>(tokens.size());
    if (T == 0 || T > chunk_tokens_) {
      throw std::runtime_error("invalid prefill chunk");
    }
    const bool batch_mode = !batch_states_.empty();
    const bool tree_mode = tree != nullptr;
    if (batch_mode || T <= kBatchMetaMaxTokens) batch_meta_slot_ ^= 1u;
    std::vector<std::uint32_t> tok_pos(T);
    std::vector<std::uint32_t> tok_state(T, 0);
    if (batch_mode) {
      if (batch_token_state_.size() != T) {
        throw std::runtime_error("batch token/state size mismatch");
      }
      if (!batch_token_pos_.empty() && batch_token_pos_.size() != T) {
        throw std::runtime_error("batch token/position size mismatch");
      }
      for (std::uint32_t t = 0; t < T; ++t) {
        tok_state[t] = batch_token_state_[t];
        if (tok_state[t] >= batch_states_.size()) {
          throw std::runtime_error("batch state index out of range");
        }
        tok_pos[t] = batch_token_pos_.empty()
                         ? static_cast<std::uint32_t>(
                               batch_states_[tok_state[t]]->tokens.size())
                         : batch_token_pos_[t];
      }
    } else {
      for (std::uint32_t t = 0; t < T; ++t) {
        tok_pos[t] = static_cast<std::uint32_t>(current_->tokens.size()) + t;
      }
    }
    const std::uint32_t start_pos =
        batch_mode ? tok_pos[0]
                   : static_cast<std::uint32_t>(current_->tokens.size());
    const std::uint32_t kpool =
        std::max<std::uint32_t>(1, config_.indexer_kpool);
    const std::uint32_t ring_rows = IndexerRingRows();
    Hy4IdxTreeMeta tree_meta_host{};
    std::vector<std::int32_t> tree_q_pos_host;
    std::vector<std::uint64_t> tree_anc_host;
    std::uint32_t tree_old_pool_count = 0u;
    std::uint32_t n_tree_pools = 0u;
    const std::uint32_t tree_max_pools = std::max<std::uint32_t>(
        1u, config_.indexer_top_k / kpool -
                (config_.indexer_select_tail ? 1U : 0U));
    const std::uint32_t tree_mask_cells = tree_max_pools * kpool + kpool;
    if (tree_mode) {
      if (batch_mode || T > kMaxTreeNodes || tree->tokens.size() != T ||
          tree->parents.size() != T || tree->depths.size() != T ||
          tree->anc_packed.size() != T || current_->HasVisionRope()) {
        throw std::runtime_error("invalid draft tree prefill state");
      }
      EnsureTreeScratch();
      tree_old_pool_count = start_pos / kpool;
      tree_q_pos_host.resize(T);
      tree_anc_host.resize(T);
      std::array<std::int32_t, kMaxTreeNodes> node_pool_id{};
      node_pool_id.fill(-1);
      for (std::uint32_t u = 0u; u < T; ++u) {
        const std::uint32_t d = tree->depths[u];
        const std::uint32_t pos = start_pos + d;
        tree_q_pos_host[u] = static_cast<std::int32_t>(pos);
        tree_anc_host[u] = tree->anc_packed[u];
        tree_meta_host.tok_pos[u] = pos;
        tree_meta_host.rope_pos[u] = current_->TextRopePos(pos);
        if ((pos + 1u) % kpool == 0u) {
          const std::uint32_t p = n_tree_pools++;
          node_pool_id[u] = static_cast<std::int32_t>(p);
          const std::uint32_t gs = pos + 1u - kpool;
          tree_meta_host.pool_group_start[p] = gs;
          for (std::uint32_t s = 0u; s < kpool; ++s) {
            const std::uint32_t kp = gs + s;
            if (kp < start_pos) {
              const std::uint32_t r = ring_rows ? kp % ring_rows : kp;
              tree_meta_host.pool_src_row[p * 8u + s] =
                  -1 - static_cast<std::int32_t>(r);
              tree_meta_host.pool_kv_slots[p * 8u + s] =
                  static_cast<std::int32_t>(kp);
            } else {
              const std::uint32_t ad = kp - start_pos;
              const std::uint32_t anc = static_cast<std::uint32_t>(
                  (tree->anc_packed[u] >> (4u * ad)) & 0xFULL);
              tree_meta_host.pool_src_row[p * 8u + s] =
                  static_cast<std::int32_t>(anc);
              tree_meta_host.pool_kv_slots[p * 8u + s] =
                  static_cast<std::int32_t>(start_pos + anc);
            }
          }
        }
        const std::uint32_t gs_open = pos - (pos % kpool);
        const std::uint32_t tail_len = pos - gs_open + 1u;
        tree_meta_host.open_tail_len[u] = tail_len;
        for (std::uint32_t s = 0u; s < tail_len; ++s) {
          const std::uint32_t kp = gs_open + s;
          if (kp < start_pos) {
            tree_meta_host.open_tail_kv[u * 8u + s] =
                static_cast<std::int32_t>(kp);
          } else {
            const std::uint32_t ad = kp - start_pos;
            const std::uint32_t anc = static_cast<std::uint32_t>(
                (tree->anc_packed[u] >> (4u * ad)) & 0xFULL);
            tree_meta_host.open_tail_kv[u * 8u + s] =
                static_cast<std::int32_t>(start_pos + anc);
          }
        }
      }
      for (std::uint32_t u = 0u; u < T; ++u) {
        const std::uint32_t d = tree->depths[u];
        const std::uint32_t pos = tree_meta_host.tok_pos[u];
        std::uint32_t amask = 0u;
        std::uint32_t max_anc_tp = 0u;
        for (std::uint32_t ad = 0u; ad <= d; ++ad) {
          const std::uint32_t anc = static_cast<std::uint32_t>(
              (tree->anc_packed[u] >> (4u * ad)) & 0xFULL);
          if (node_pool_id[anc] >= 0) {
            const std::uint32_t tp =
                static_cast<std::uint32_t>(node_pool_id[anc]);
            amask |= (1u << tp);
            max_anc_tp = std::max(max_anc_tp, tp + 1u);
          }
        }
        tree_meta_host.anc_pool_mask[u] = amask;
        if (pos < tree_mask_cells) {
          tree_meta_host.n_pool_t[u] =
              std::min<std::uint32_t>(tree_old_pool_count, tree_max_pools);
        } else {
          tree_meta_host.n_pool_t[u] = tree_old_pool_count + max_anc_tp;
        }
      }
      Check(hipMemcpyAsync(tree_meta_dev_, &tree_meta_host,
                           sizeof(Hy4IdxTreeMeta), hipMemcpyHostToDevice,
                           nullptr),
            "tree idx meta upload");
      Check(hipMemcpyAsync(tree_q_pos_dev_, tree_q_pos_host.data(),
                           T * sizeof(std::int32_t), hipMemcpyHostToDevice,
                           nullptr),
            "tree q pos upload");
      Check(hipMemcpyAsync(tree_anc_dev_, tree_anc_host.data(),
                           T * sizeof(std::uint64_t), hipMemcpyHostToDevice,
                           nullptr),
            "tree anc upload");
    }
    const int trace_pos = LayerTraceTargetPos();
    const bool ltrace =
        !batch_mode && trace_pos >= 0 &&
        static_cast<std::uint32_t>(trace_pos) >= start_pos &&
        static_cast<std::uint32_t>(trace_pos) < start_pos + T;
    const std::uint32_t trace_u_pos =
        ltrace ? static_cast<std::uint32_t>(trace_pos) : 0;
    const std::uint32_t trace_row = ltrace ? trace_u_pos - start_pos : 0;
    // The rows this pass writes are backed before the first layer stores
    // into them.
    if (batch_mode) {
      std::vector<std::uint32_t> end(batch_states_.size(), 0);
      for (std::uint32_t t = 0; t < T; ++t)
        end[tok_state[t]] = std::max(end[tok_state[t]], tok_pos[t] + 1);
      for (std::size_t s = 0; s < end.size(); ++s)
        if (end[s] != 0) EnsureState(*batch_states_[s], end[s]);
    } else if (tree_mode) {
      EnsureState(*current_,
                  std::max<std::uint32_t>(
                      start_pos + T, (tree_old_pool_count + n_tree_pools) * kpool));
    } else {
      EnsureState(*current_, start_pos + T);
    }
    std::vector<std::array<std::uint32_t, 3>> state_runs;
    if (batch_mode) {
      for (std::uint32_t t = 0; t < T;) {
        const std::uint32_t sidx = tok_state[t];
        std::uint32_t end = t + 1;
        while (end < T && tok_state[end] == sidx &&
               tok_pos[end] == tok_pos[end - 1] + 1) {
          ++end;
        }
        state_runs.push_back({t, end, sidx});
        t = end;
      }
    }
    const std::uint32_t hc = config_.hc_mult;
    const std::uint32_t hidden = config_.hidden_size;
    const std::uint32_t max_heads =
        *std::max_element(config_.heads.begin(), config_.heads.end());
    const std::uint32_t q_dim = max_heads * config_.key_length_mla;
    const std::uint32_t v_dim = max_heads * config_.value_length_mla;
    const std::uint32_t nope = config_.NopeDim();
    const std::uint32_t rot = config_.rotary_dim;
    const std::uint32_t kv_width = config_.kv_row_width;
    const std::uint32_t v_head = config_.value_length_mla;

    // Batched causal attention. The scores scratch is B*heads*max(sw,2048)
    // floats, so split the token range when a chunk's score tile would not fit
    // (long contexts) instead of falling back to a per-token launch.
    const auto batched_causal_attention = [&](std::uint32_t il,
                                              const DeviceLayer& l,
                                              float* out,
                                              std::uint32_t ntok,
                                              std::uint32_t q_pos0) {
      const std::uint32_t heads = l.heads;
      const std::uint32_t kv_width = config_.kv_row_width;
      const std::uint32_t v_width = config_.kv_lora_rank;
      const std::uint32_t cap =
          std::max<std::uint32_t>(config_.sliding_window, 2048);
      const std::uint64_t budget =
          static_cast<std::uint64_t>(kScoreTokens) * max_heads * cap;
      const float scale =
          1.0F / std::sqrt(static_cast<float>(config_.key_length_mla));
      std::uint32_t done = 0;
      while (done < ntok) {
        std::uint32_t len = ntok - done;
        while (len > 1) {
          const std::uint64_t n_raw = q_pos0 + done + len;
          if (static_cast<std::uint64_t>(len) * heads * n_raw <= budget) break;
          const std::uint64_t per = static_cast<std::uint64_t>(heads) * n_raw;
          const std::uint32_t next = static_cast<std::uint32_t>(budget / per);
          len = (next >= 1 && next < len) ? next : 1;
        }
        const std::uint32_t n_raw = q_pos0 + done + len;
        CheckKernel(
            hy4_mla_attention_ring_f16_buf(
                b_q_abs_ + static_cast<std::size_t>(done) * heads * kv_width,
                current_->kv_cache[il], l.attn_sinks.as<float>(), len, n_raw,
                q_pos0 + done, 0, heads, kv_width, v_width, 0, 0, scale,
                out + static_cast<std::size_t>(done) * heads * v_width,
                b_scores_),
            "batch dense attention");
        done += len;
      }
    };

    // Routed-MoE tile width. The default rule picks the widest tile, which
    // over-computes badly when a 512-token chunk spreads 16 pairs per expert;
    // 32 measured best there and 64 from 1024 tokens up.
    const bool prefill_timing =
        std::getenv("HY4_PREFILL_TIMING") != nullptr ||
        Hy4FileExists("/tmp/hy4-prefill-timing");
    auto tune_int = [](const char* path, int fallback, int min_value) {
      if (std::FILE* f = std::fopen(path, "r")) {
        int value = 0;
        if (std::fscanf(f, "%d", &value) == 1 && value >= min_value) {
          fallback = value;
        }
        std::fclose(f);
      }
      return fallback;
    };
    auto tune_mode = [](const char* path) {
      char value[32] = {};
      if (std::FILE* f = std::fopen(path, "r")) {
        (void)std::fscanf(f, "%31s", value);
        std::fclose(f);
      }
      return std::string(value);
    };
    // Post-2026-11-22 kernels ported from franzmoca/hy4-gufo-extension:
    // a fused online-softmax prefill attention and register-resident FP16
    // routed experts. Both are default-on; /tmp kill files and env vars
    // provide a no-restart A/B.
    const bool use_fused_attn =
        std::getenv("HY4_NO_MLA_FUSED") == nullptr &&
        !Hy4FileExists("/tmp/hy4-no-mla-fused");
    const bool use_f16_absorb =
        use_fused_attn && std::getenv("HY4_NO_F16_ABSORB") == nullptr &&
        !Hy4FileExists("/tmp/hy4-no-f16-absorb");
    const bool use_mla_multi =
        use_fused_attn && std::getenv("HY4_NO_MLA_MULTI") == nullptr &&
        !Hy4FileExists("/tmp/hy4-no-mla-multi");
    const bool use_idx_multi =
        use_fused_attn && std::getenv("HY4_NO_IDX_MULTI") == nullptr &&
        !Hy4FileExists("/tmp/hy4-no-idx-multi");
    const bool use_f16_experts =
        std::getenv("HY4_NO_F16_EXPERTS") == nullptr &&
        !Hy4FileExists("/tmp/hy4-no-f16-experts");
    const std::string moe_mode = tune_mode("/tmp/hy4-moe-mode");
    const std::string w8a8_mode = tune_mode("/tmp/hy4-w8a8");
    w8a8_enabled_ = std::getenv("HY4_W8A8") != nullptr ||
                    (w8a8_mode != "0" &&
                     std::getenv("HY4_NO_W8A8") == nullptr);
    q8_hoist_off_ = Hy4FileExists("/tmp/hy4-no-q8-hoist");
    up16_enabled_ = std::getenv("HY4_NO_UP16_DENSE") == nullptr &&
                    !Hy4FileExists("/tmp/hy4-no-up16-dense");
    RefreshStep5bToggles();
    // The two hyper-connection fusions of a prompt pass: a block's reduce
    // with its norm (hc_reduce_norm_kernel), and a block's post update with
    // the next block's norm-mix (hc_post_norm_mix_kernel). A file switch
    // restores the separate kernels for an A/B; the probes read the buffers
    // in between. From kHcFusedMinTokens rows on: what they save is a pass
    // over the rows, and a decode step's few rows only pay their latency.
    const bool hc_reduce_norm_fused =
        T >= kHcFusedMinTokens && !nan_check &&
        !Hy4FileExists("/tmp/hy4-no-fused-reduce-norm");
    const bool hc_post_mix_fused =
        T >= kHcFusedMinTokens && !nan_check && hidden % 4 == 0 &&
        static_cast<std::size_t>(hc) * hidden * sizeof(float) <=
            64u * 1024u - 4u * 1024u &&
        !Hy4FileExists("/tmp/hy4-no-fused-post-mix");
    // Set when the block before made this block's mixes with its post update.
    bool attn_mixes_ready = false;
    const bool use_wmma = moe_mode.empty() || moe_mode == "wmma";
    const bool moe_gated = std::getenv("HY4_MOE_GATED") != nullptr ||
                           moe_mode == "gated";
    const bool moe_grouped = std::getenv("HY4_MOE_GROUPED") != nullptr ||
                             moe_mode == "grouped";
    // In the WMMA gate/up path this knob only reaches the raw Q6_K/Q4_K
    // down projection. A 64-row tile measured faster than 32 for 512-token
    // chunks (the gate/up tiles are selected separately).
    // Prompt passes with >=512 rows measured best at a 32-column routed tile;
    // small verify/decode passes keep the 64/128 choices.
    const int prefill_tile = T >= 512 ? 32 : 64;
    const int moe_tile = tune_int(
        "/tmp/hy4-moe-tile",
        batch_mode ? (T <= 1024 ? 64 : 128) : prefill_tile, 16);
    if (const char* v = std::getenv("HY4_MOE_TILE_COLS")) {
      qfn_mmq_set_routed_tile_cols(std::atoi(v));
    } else {
      qfn_mmq_set_routed_tile_cols(moe_tile);
    }
    const auto pf_all0 = std::chrono::steady_clock::now();
    dbg_ar_ms_ = 0.0;
    dbg_ar_calls_ = 0;
    double pf_engram_ms = 0.0;
    double pf_attn_ms = 0.0;
    double pf_ffn_ms = 0.0;
    double pf_proj_ms = 0.0;
    double pf_core_ms = 0.0;
    double pf_out_ms = 0.0;
    double pf_experts_ms = 0.0;
    // HY4_EXPERT_TIMING: wall-clock split of the routed expert section. Each
    // step is bracketed by a stream sync so the GPU time is attributed to the
    // step that produced it (diagnostic run only; the syncs slow the pass).
    const bool expert_timing =
        std::getenv("HY4_EXPERT_TIMING") != nullptr ||
        Hy4FileExists("/tmp/hy4-expert-timing");
    double ex_host_ms = 0.0;
    double ex_gu_ms = 0.0;
    double ex_down_ms = 0.0;
    double ex_wsum_ms = 0.0;
    double ex_router_ms = 0.0;
    double ex_rdown_ms = 0.0;
    double ex_rup_ms = 0.0;
    double ex_shared_ms = 0.0;
    double ex_ar_ms = 0.0;
    double p_q_ms = 0.0;
    double p_kv_ms = 0.0;
    double p_idx_ms = 0.0;
    // The indexer layers' sections, by GPU events, with the prefill timing:
    // preparation (the projections, the store and the pools), selection (the
    // scores, the top-k and the cells) and the sparse attention. What grows
    // with the context shows in which of the three.
    struct IndexerEvents {
      hipEvent_t at[4];
    };
    std::vector<IndexerEvents> indexer_events;
    double idx_prep_ms = 0.0;
    double idx_select_ms = 0.0;
    double idx_sparse_ms = 0.0;
    double idx_alloc_ms = 0.0;  // the scores buffer's growth, on the host
    double p_swa_ms = 0.0;
    double p_dense_ms = 0.0;
    double p_ar_attn_ms = 0.0;
    ar_engram_ms_ = 0.0;
    double p_wqa_ms = 0.0;
    double p_wqb_ms = 0.0;
    double p_abs_ms = 0.0;
    auto ex_sync = [](const char* what) {
      if (hipStreamSynchronize(nullptr) != hipSuccess) {
        throw std::runtime_error(what);
      }
    };
    const std::uint32_t pgen = (pinned_gen_ ^= 1u);
    std::vector<int32_t> ids(tokens.begin(), tokens.end());
    if (!NoStep7()) {
      if (tokens_upload_ev_[pgen] != nullptr) {
        Check(hipEventSynchronize(tokens_upload_ev_[pgen]), "sync tok pin");
      } else {
        Check(hipEventCreateWithFlags(&tokens_upload_ev_[pgen],
                                      hipEventDisableTiming),
              "create tok pin ev");
      }
      if (ids.size() > tokens_pinned_cap_[pgen]) {
        if (tokens_pinned_[pgen] != nullptr) {
          Check(hipHostFree(tokens_pinned_[pgen]), "free tok pin");
        }
        Check(hipHostMalloc(&tokens_pinned_[pgen],
                            ids.size() * sizeof(int32_t)),
              "alloc tok pin");
        tokens_pinned_cap_[pgen] = ids.size();
      }
      std::memcpy(tokens_pinned_[pgen], ids.data(),
                  ids.size() * sizeof(int32_t));
      Check(hipMemcpyAsync(b_tokens_, tokens_pinned_[pgen],
                           ids.size() * sizeof(int32_t),
                           hipMemcpyHostToDevice, nullptr),
            "prefill token ids async");
      Check(hipEventRecord(tokens_upload_ev_[pgen], nullptr), "rec tok pin ev");
    } else {
      Check(hipMemcpy(b_tokens_, ids.data(), ids.size() * sizeof(int32_t),
                      hipMemcpyHostToDevice),
            "prefill token ids");
    }
    bool all_text_rope = false;
    bool text_rope_pos0_ok = false;
    std::uint32_t text_rope_pos0 = 0u;
    const bool step7_absorb_wide =
        use_f16_absorb && T > 64u && !NoStep7() && !NoStep7Proj();
    if (tree_mode) {
      all_text_rope = true;
      text_rope_pos0_ok = false;
      Check(hipMemcpy(b_rope_pos_, tree_meta_host.rope_pos,
                      T * sizeof(std::uint32_t), hipMemcpyHostToDevice),
            "tree rope pos");
    } else if (use_f16_absorb && T >= 1 && (T <= 64 || step7_absorb_wide)) {
      if (!batch_mode && T > 64u) {
        if (!(current_->HasVisionRope() &&
              start_pos < current_->rope_prefix_len)) {
          text_rope_pos0_ok = true;
          text_rope_pos0 = current_->TextRopePos(start_pos);
        }
      } else {
        all_text_rope = true;
        std::vector<std::uint32_t> rope_pos(T);
        if (batch_mode) {
          for (const auto& run : state_runs) {
            const std::uint32_t begin = run[0];
            const std::uint32_t end = run[1];
            const State& s = *batch_states_[run[2]];
            if (s.HasVisionRope() && tok_pos[begin] < s.rope_prefix_len) {
              all_text_rope = false;
              break;
            }
            const std::uint32_t base = s.TextRopePos(tok_pos[begin]);
            for (std::uint32_t t = begin; t < end; ++t) {
              rope_pos[t] = base + (t - begin);
            }
          }
        } else {
          if (current_->HasVisionRope() &&
              start_pos < current_->rope_prefix_len) {
            all_text_rope = false;
          } else {
            const std::uint32_t base = current_->TextRopePos(start_pos);
            for (std::uint32_t t = 0; t < T; ++t) {
              rope_pos[t] = base + t;
            }
          }
        }
        if (all_text_rope) {
          Check(hipMemcpy(b_rope_pos_, rope_pos.data(),
                          T * sizeof(std::uint32_t), hipMemcpyHostToDevice),
                "prefill rope pos");
        }
      }
    }
    BatchKvTables* batch_kv_dev = nullptr;
    std::uint32_t batch_kv_max_pos = 0u;
    const bool batch_kv_multi_ok =
        batch_mode && !NoStep16() && !NoStep16KvMulti() &&
        T <= kBatchMetaMaxTokens &&
        batch_states_.size() <= kBatchMetaMaxStates &&
        run_layers_ <= kBatchKvMaxLayers;
    if (batch_kv_multi_ok) {
      EnsureBatchKvTables();
      BatchKvTables& hkv = batch_kv_host_[batch_meta_slot_];
      BatchKvTables* dkv = &batch_kv_dev_[batch_meta_slot_];
      for (std::uint32_t t = 0; t < T; ++t) {
        hkv.tok_state[t] = tok_state[t];
        hkv.q_pos[t] = static_cast<std::int32_t>(tok_pos[t]);
        hkv.rope_pos[t] = batch_states_[tok_state[t]]->TextRopePos(tok_pos[t]);
        batch_kv_max_pos = std::max(batch_kv_max_pos, tok_pos[t]);
      }
      for (std::uint32_t il_k = 0; il_k < run_layers_; ++il_k) {
        for (std::size_t s = 0; s < batch_states_.size(); ++s) {
          hkv.kv_by_layer[il_k][s] = batch_states_[s]->kv_cache[il_k];
        }
      }
      const std::size_t copy_bytes =
          offsetof(BatchKvTables, kv_by_layer) +
          static_cast<std::size_t>(run_layers_) * sizeof(hkv.kv_by_layer[0]);
      Check(hipMemcpyAsync(dkv, &hkv, copy_bytes, hipMemcpyHostToDevice,
                           nullptr),
            "batch kv tables upload");
      batch_kv_dev = dkv;
    }
    CheckKernel(hy4_embedding_batch(token_embd_.data, TypeCode(token_embd_.type),
                                    b_tokens_, T, config_.vocab_size, hidden, hc,
                                    b_hc_state_),
                "prefill embedding");
    if (!batch_mode && current_->vision_prompt != nullptr) {
      InjectImageEmbeddings(*current_, start_pos, T);
    }

    // Engram rows live on NVMe. Issue the layer lookups up front on workers
    // so their random reads overlap the GPU's dense/MoE work instead of
    // serialising before each Engram layer. A decode pass is a batch too
    // (the MTP verify rows): its rows are hashed per session.
    const auto eng_setup0 = std::chrono::steady_clock::now();
    engram_prefetch_pool_.WaitIdle();
    if (engram_prefetch_worker_.valid()) engram_prefetch_worker_.wait();
    engram_prefetch_.clear();
    struct EngramPrefetchGuard {
      EngramPrefetchPool& pool;
      std::future<void>& worker;
      std::vector<std::shared_ptr<EngramPrefetch>>& slots;
      ~EngramPrefetchGuard() {
        pool.WaitIdle();
        if (worker.valid()) worker.wait();
        slots.clear();
      }
    } engram_prefetch_guard{engram_prefetch_pool_, engram_prefetch_worker_,
                            engram_prefetch_};
    const bool engram_enabled =
        std::getenv("HY4_NO_ENGRAM") == nullptr &&
        std::getenv("HY4_NO_PREFETCH_ENGRAM") == nullptr;
    if (engram_enabled) {
      const std::uint32_t columns = config_.engram_columns;
      const std::uint32_t head_dim = config_.engram_head_dim;
      engram_prefetch_.resize(run_layers_);
      std::vector<std::shared_ptr<EngramPrefetch>> ordered;
      std::vector<std::int32_t> tok_scratch;
      std::vector<std::int32_t> hist_scratch;
      const auto masked_ids =
          batch_mode ? std::span<const std::int32_t>{}
                     : MaskEngramSlice(*current_, ids, start_pos, &tok_scratch);
      const auto masked_hist =
          batch_mode ? std::span<const std::int32_t>{}
                     : MaskEngramHistory(*current_, &hist_scratch);
      std::size_t pin_slot_idx = 0;
      const bool use_pinned_eng = !NoStep7();
      for (std::uint32_t il = 0; il < run_layers_; ++il) {
        if (layers_[il].engram_index < 0) continue;
        auto pf = std::make_shared<EngramPrefetch>();
        if (batch_mode) {
          HashEngramRuns(layers_[il], tokens, tok_state, tok_pos, &pf->hashes);
        } else if (tree_mode) {
          HashEngramTree(layers_[il], *tree, start_pos, &pf->hashes);
        } else {
          pf->hashes.resize(T);
          hasher_->HashBatch(
              static_cast<std::uint32_t>(layers_[il].engram_index),
              masked_ids, masked_hist, start_pos, &pf->hashes);
        }
        const std::size_t n_rows =
            static_cast<std::size_t>(T) * columns * head_dim;
        const std::size_t n_valid = static_cast<std::size_t>(T) * columns;
        if (use_pinned_eng && pf->hashes.size() == T) {
          PinnedEngramSlot& slot =
              AcquirePinnedEngramSlot(pgen, pin_slot_idx++, n_rows, n_valid);
          pf->pinned_rows = slot.rows;
          pf->rows_count = n_rows;
          pf->pinned_valid = slot.valid;
          pf->valid_count = n_valid;
          pf->upload_ev = slot.ev;
          for (std::uint32_t t = 0; t < T; ++t) {
            for (std::uint32_t c = 0; c < columns; ++c) {
              slot.valid[static_cast<std::size_t>(t) * columns + c] =
                  pf->hashes[t].valid[c];
            }
          }
        } else {
          pf->rows.resize(n_rows);
          pf->valid.resize(n_valid);
          for (std::uint32_t t = 0; t < T; ++t) {
            for (std::uint32_t c = 0; c < columns; ++c) {
              pf->valid[static_cast<std::size_t>(t) * columns + c] =
                  pf->hashes[t].valid[c];
            }
          }
        }
        pf->ready_future = pf->ready.get_future().share();
        engram_prefetch_[il] = pf;
        ordered.push_back(std::move(pf));
      }
      if (!ordered.empty()) {
        if (!NoStep14() && !NoStep14Eng()) {
          engram_prefetch_pool_.Submit(engram_store_.get(), ordered);
        } else {
          engram_prefetch_worker_ = std::async(
              std::launch::async,
              [this, ordered = std::move(ordered)]() {
                for (auto& pf : ordered) {
                  try {
                    const auto g0 = std::chrono::steady_clock::now();
                    std::span<float> dst =
                        pf->pinned_rows != nullptr
                            ? std::span<float>(pf->pinned_rows, pf->rows_count)
                            : std::span<float>(pf->rows);
                    engram_store_->GatherBatch(
                        std::span<const hy4::EngramHash>(pf->hashes), dst,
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
                }
              });
        }
      }
    }

    if (std::getenv("HY4_EXPERT_TIMING") != nullptr) {
      std::fprintf(stderr, "[engsetup] %.1f ms\n",
                   std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - eng_setup0)
                       .count());
    }

    // Step 7 deterministic cross-layer Engram + SP2 / Dual-Wave RDMA pipeline:
    // never depends on rank-local diagnostic files so both TP2 ranks always
    // post identical collective sequences.
    const std::uint32_t eng_pipe_min_rows =
        (!NoStep9() && std::getenv("HY4_NO_STEP9_ENG") == nullptr &&
         !Hy4FileExists("/tmp/hy4-no-step9-eng"))
            ? 1u
            : 1024u;
    const bool step7_pipe =
        !NoStep7() && !NoStep7Pipe() && tp_attn_ && engram_enabled &&
        !nan_check && !layer_probes_ &&
        std::getenv("HY4_DUMP_ENGRAM") == nullptr && !Hy4DumpBatchLayers() &&
        SlicedExchangeEligible(T, eng_pipe_min_rows);
    const std::uint32_t dw_chunk_rows =
        ArChunkFloats() % hidden == 0 ? ArChunkFloats() / hidden : 0u;
    const std::uint32_t dw_T0 =
        dw_chunk_rows >= 1024u
            ? std::min<std::uint32_t>(dw_chunk_rows, ((T / 2u) + 127u) & ~127u)
            : 0u;
    const std::uint32_t dw_T1 = dw_T0 > 0u && dw_T0 < T ? T - dw_T0 : 0u;
    const std::uint32_t sp2_align = Step22Sp2MidEnabled() ? 16u : 128u;
    const std::uint32_t sp2_min_t = Step22Sp2MinTokens();
    const std::uint32_t sp2_T0 =
        dw_chunk_rows >= 1024u
            ? (((T + 1u) / 2u + (sp2_align - 1u)) & ~(sp2_align - 1u))
            : 0u;
    const std::uint32_t sp2_T1 =
        sp2_T0 > 0u && sp2_T0 < T ? (T - sp2_T0) : 0u;
    const auto is_up16_w = [](const DeviceTensor& wt) {
      return wt.type == GgmlType::kQ8_0 || wt.type == GgmlType::kQ4_K ||
             wt.type == GgmlType::kQ6_K;
    };
    bool all_layers_dual_ok =
        hidden % 256u == 0u && config_.q_lora_rank % 256u == 0u &&
        kv_width % 8u == 0u && config_.expert_latent <= hidden &&
        config_.expert_latent % 256u == 0u && rot == 64u &&
        config_.key_length_mla == nope + rot;
    if (all_layers_dual_ok && step7_pipe && !batch_mode) {
      for (std::uint32_t il_chk = 0; il_chk < run_layers_; ++il_chk) {
        const DeviceLayer& lc = layers_[il_chk];
        if (lc.hc_attn_fn.type != GgmlType::kF32 ||
            lc.hc_ffn_fn.type != GgmlType::kF32 ||
            (lc.heads * v_head) % 256u != 0u || !is_up16_w(lc.wq_a) ||
            !is_up16_w(lc.wq_b) || !is_up16_w(lc.wkv_a_mqa) ||
            lc.wk_b.type != GgmlType::kQ8_0 ||
            lc.wv_b.type != GgmlType::kQ8_0 ||
            lc.attn_gate.type != GgmlType::kQ8_0 ||
            lc.wo.type != GgmlType::kQ8_0) {
          all_layers_dual_ok = false;
          break;
        }
        if (lc.owns_indexer &&
            (!is_up16_w(lc.indexer_attn_k) ||
             !is_up16_w(lc.indexer_attn_q_b) ||
             config_.indexer_head_dim != 128u ||
             config_.indexer_heads % 4u != 0u)) {
          all_layers_dual_ok = false;
          break;
        }
        if (lc.dense_ffn) {
          if (!is_up16_w(lc.dense_gate) || !is_up16_w(lc.dense_up) ||
              lc.dense_down.type != GgmlType::kQ8_0 ||
              config_.dense_ff % 256u != 0u) {
            all_layers_dual_ok = false;
            break;
          }
        } else {
          if (!is_up16_w(lc.routed_down) || !is_up16_w(lc.routed_up) ||
              !is_up16_w(lc.gate_shexp) || !is_up16_w(lc.up_shexp) ||
              lc.down_shexp.type != GgmlType::kQ8_0 ||
              config_.expert_ff % 256u != 0u ||
              lc.gate_exps.type != GgmlType::kQ4_K ||
              lc.up_exps.type != GgmlType::kQ4_K ||
              (lc.down_exps.type != GgmlType::kQ6_K &&
               lc.down_exps.type != GgmlType::kQ4_K)) {
            all_layers_dual_ok = false;
            break;
          }
        }
      }
    }
    const bool use_dual_wave =
        step7_pipe && !batch_mode &&
        (std::getenv("HY4_DUAL_WAVE") != nullptr ||
         Hy4FileExists("/tmp/hy4-dual-wave")) &&
        !Hy4FileExists("/tmp/hy4-no-dual-wave") && all_layers_dual_ok &&
        up16_enabled_ && hc_reduce_norm_fused && hc_post_mix_fused &&
        HcFused() && use_fused_attn && use_f16_absorb && use_wmma &&
        use_f16_experts && text_rope_pos0_ok && dw_chunk_rows >= 1024u &&
        T >= 1024u && T <= 2u * dw_chunk_rows && dw_T0 >= 512u &&
        dw_T1 >= 256u && T <= IndexerRingRows() &&
        std::getenv("HY4_NO_SPARSE_BATCH") == nullptr &&
        !Hy4FileExists("/tmp/hy4-no-sparse") &&
        std::getenv("HY4_DUMP_BATCH_EXPERT") == nullptr &&
        std::getenv("HY4_DUMP_BATCH_MOE") == nullptr &&
        std::getenv("HY4_DUMP_CELLS") == nullptr &&
        !Hy4FileExists("/tmp/hy4-dump-idx-inputs");
    const bool sp2_rope_ok =
        text_rope_pos0_ok ||
        (Step21VisionSp2Enabled() && !batch_mode && T > 64u && !tree_mode);
    const bool use_sp2_pipe =
        step7_pipe && !batch_mode && world_ == 2u && !use_dual_wave &&
        std::getenv("HY4_NO_SP2") == nullptr &&
        !Hy4FileExists("/tmp/hy4-no-sp2") && !NoStep7Proj() && !NoStep7Moe() &&
        all_layers_dual_ok && up16_enabled_ && hc_reduce_norm_fused &&
        hc_post_mix_fused && HcFused() && use_fused_attn && use_f16_absorb &&
        use_wmma && use_f16_experts && sp2_rope_ok &&
        dw_chunk_rows >= 1024u && T >= sp2_min_t && sp2_T0 <= dw_chunk_rows &&
        sp2_T1 >= 128u && sp2_T1 <= sp2_T0 && T <= IndexerRingRows() &&
        !ltrace && chunk_argmax == nullptr &&
        std::getenv("HY4_NO_SPARSE_BATCH") == nullptr &&
        !Hy4FileExists("/tmp/hy4-no-sparse") &&
        std::getenv("HY4_DUMP_BATCH_EXPERT") == nullptr &&
        std::getenv("HY4_DUMP_BATCH_MOE") == nullptr &&
        std::getenv("HY4_DUMP_CELLS") == nullptr &&
        !Hy4FileExists("/tmp/hy4-dump-idx-inputs");

    struct EngramAsyncJob {
      std::uint32_t start_il;
      std::uint32_t target_il;
      bool start_w2{false};
    };
    std::vector<EngramAsyncJob> eng_jobs;
    if (step7_pipe && !use_sp2_pipe) {
      std::uint32_t prev_eng_after = 0u;
      for (std::uint32_t il_e = 0; il_e < run_layers_; ++il_e) {
        if (layers_[il_e].engram_index < 0) continue;
        const std::uint32_t earliest = std::max<std::uint32_t>(
            prev_eng_after, il_e > 6u ? il_e - 6u : 0u);
        if (earliest < il_e && il_e < engram_prefetch_.size() &&
            engram_prefetch_[il_e] != nullptr &&
            (!batch_mode || engram_prefetch_[il_e]->hashes.size() == T)) {
          const bool start_w2 =
              T <= 64u && il_e == 1u && earliest == 0u &&
              layers_[0].dense_ffn && !NoStep14() && !NoStep14Eng();
          eng_jobs.push_back({earliest, il_e, start_w2});
        }
        prev_eng_after = il_e + 1u;
      }
    }
    struct EngramAsyncState {
      bool active = false;
      std::size_t job_cursor = 0;
      std::uint32_t target_il = 0;
      std::uint32_t out_w = 0;
      std::uint32_t in_w = 0;
      std::vector<std::uint32_t> sizes;
      std::vector<std::uint32_t> first;
      std::vector<std::uint8_t> halves;
      std::vector<Communicator::QueuedPartial> queued;
      std::vector<std::array<hipEvent_t, 4>> profiles;
      std::uint32_t next_to_stage = 0;
      std::uint32_t inflight_begin = 0;
      std::uint32_t inflight_count = 0;
    } eng_async;
    const auto begin_eng_async = [&](std::uint32_t target_il) {
      const DeviceLayer& tl = layers_[target_il];
      std::shared_ptr<EngramPrefetch> pf = engram_prefetch_[target_il];
      pf->ready_future.get();
      UploadEngramPrefetch(*pf);
      CheckKernel(hy4_engram_rows_norm_batch(
                      b_engram_rows_, tl.engram_lookup_norm.as<float>(),
                      b_engram_valid_, T, config_.engram_columns,
                      config_.engram_head_dim, 1.1920929e-07F),
                  "async engram norm");
      engram_prefetch_[target_il].reset();
      eng_async.active = true;
      eng_async.target_il = target_il;
      eng_async.out_w = hidden * (hc + 1);
      eng_async.in_w = config_.engram_columns * config_.engram_head_dim;
      const std::uint32_t chunk = std::min(ArChunkFloats(), 24u << 20);
      const std::uint32_t slice_rows =
          std::max<std::uint32_t>(128u, (chunk / eng_async.out_w) & ~63u);
      eng_async.sizes.clear();
      eng_async.first.clear();
      eng_async.halves.clear();
      for (std::uint32_t row = 0; row < T; row += slice_rows) {
        const std::uint32_t n = std::min(slice_rows, T - row);
        eng_async.sizes.push_back(n);
        eng_async.first.push_back(row);
        eng_async.halves.push_back(
            UseArF16(kArEngram,
                     static_cast<std::uint32_t>(std::min<std::size_t>(
                         static_cast<std::size_t>(n) * eng_async.out_w,
                         std::size_t(1) << 20)))
                ? 1
                : 0);
      }
      ArmArProfile();
      if (!ar_samples_.empty()) DrainArProfile();
      eng_async.queued.assign(eng_async.sizes.size(), {});
      eng_async.profiles.resize(eng_async.sizes.size());
      for (auto& p : eng_async.profiles) p.fill(nullptr);
      eng_async.next_to_stage = 0;
      eng_async.inflight_begin = 0;
      eng_async.inflight_count = 0;
    };
    const auto advance_eng_window = [&](std::uint32_t max_slices) {
      if (!eng_async.active || eng_async.inflight_count != 0) return;
      const std::uint32_t rem = static_cast<std::uint32_t>(
          eng_async.sizes.size() - eng_async.next_to_stage);
      const std::uint32_t take = std::min(max_slices, rem);
      if (take == 0) return;
      const DeviceLayer& tl = layers_[eng_async.target_il];
      eng_async.inflight_begin = eng_async.next_to_stage;
      eng_async.inflight_count = take;
      for (std::uint32_t i = 0; i < take; ++i) {
        const std::uint32_t s = eng_async.next_to_stage++;
        const std::uint32_t s_rows = eng_async.sizes[s];
        DenseMatmulN(
            tl.engram_kv,
            b_engram_rows_ +
                static_cast<std::size_t>(eng_async.first[s]) * eng_async.in_w,
            b_engram_kv_ +
                static_cast<std::size_t>(eng_async.first[s]) * eng_async.out_w,
            eng_async.out_w, s_rows, eng_async.in_w);
        StartSliced(
            b_engram_kv_ +
                static_cast<std::size_t>(eng_async.first[s]) * eng_async.out_w,
            s_rows * eng_async.out_w, &eng_async.queued[s],
            eng_async.halves[s] != 0, eng_async.profiles[s].data());
      }
    };
    const auto drain_eng_window = [&]() {
      if (!eng_async.active || eng_async.inflight_count == 0) return;
      for (std::uint32_t i = 0; i < eng_async.inflight_count; ++i) {
        const std::uint32_t s = eng_async.inflight_begin + i;
        FinishSliced(
            eng_async.queued[s],
            b_engram_kv_ +
                static_cast<std::size_t>(eng_async.first[s]) * eng_async.out_w,
            eng_async.sizes[s] * eng_async.out_w, eng_async.halves[s] != 0,
            kArEngram, eng_async.profiles[s].data());
      }
      eng_async.inflight_count = 0;
    };
    const auto finish_eng_target = [&](const DeviceLayer& l) {
      drain_eng_window();
      const std::uint32_t rem_begin = eng_async.next_to_stage;
      const std::uint32_t total_s =
          static_cast<std::uint32_t>(eng_async.sizes.size());
      for (std::uint32_t s = rem_begin; s < total_s; ++s) {
        const std::uint32_t s_rows = eng_async.sizes[s];
        DenseMatmulN(
            l.engram_kv,
            b_engram_rows_ +
                static_cast<std::size_t>(eng_async.first[s]) * eng_async.in_w,
            b_engram_kv_ +
                static_cast<std::size_t>(eng_async.first[s]) * eng_async.out_w,
            eng_async.out_w, s_rows, eng_async.in_w);
        if (s >= rem_begin + 2u) {
          const std::uint32_t d = s - 2u;
          FinishSliced(
              eng_async.queued[d],
              b_engram_kv_ + static_cast<std::size_t>(eng_async.first[d]) *
                                 eng_async.out_w,
              eng_async.sizes[d] * eng_async.out_w, eng_async.halves[d] != 0,
              kArEngram, eng_async.profiles[d].data());
        }
        StartSliced(
            b_engram_kv_ +
                static_cast<std::size_t>(eng_async.first[s]) * eng_async.out_w,
            s_rows * eng_async.out_w, &eng_async.queued[s],
            eng_async.halves[s] != 0, eng_async.profiles[s].data());
      }
      const std::uint32_t tail_start =
          total_s - rem_begin > 2u ? total_s - 2u : rem_begin;
      for (std::uint32_t d = tail_start; d < total_s; ++d) {
        FinishSliced(
            eng_async.queued[d],
            b_engram_kv_ +
                static_cast<std::size_t>(eng_async.first[d]) * eng_async.out_w,
            eng_async.sizes[d] * eng_async.out_w, eng_async.halves[d] != 0,
            kArEngram, eng_async.profiles[d].data());
      }
      CheckKernel(hy4_add_bias_batch(b_engram_kv_, l.engram_kv_b.as<float>(), T,
                                     eng_async.out_w),
                  "async engram bias");
      CheckKernel(hy4_engram_gate_batch(
                      b_hc_state_, b_engram_kv_, l.engram_gate.as<float>(),
                      l.engram_hc_scale.as<float>(),
                      l.engram_pre_gamma.as<float>(), hc, hidden, T,
                      1.1920929e-07F),
                  "async engram gate");
      eng_async.active = false;
      ++eng_async.job_cursor;
    };

    const bool npu_pass_ok =
        up16_enabled_ && !nan_check && !ltrace && !prefill_timing &&
        !expert_timing && !Hy4DumpBatchLayers() && !NoStep7() &&
        !NoStep7Proj() && !Hy4FileExists("/tmp/hy4-no-fused-attn-gate");
    npu_chunk_.Begin(npu_pass_ok ? npu_offload_.get() : nullptr, T);
    NpuChunkDrainGuard npu_drain_guard{&npu_chunk_};

    if (use_sp2_pipe) {
      const std::uint32_t T0 = sp2_T0;
      const std::uint32_t T1 = sp2_T1;
      const std::uint32_t own_row0 = (rank_ == 0u) ? 0u : T0;
      const std::uint32_t own_rows = (rank_ == 0u) ? T0 : T1;
      const std::uint32_t peer_row0 = (rank_ == 0u) ? T0 : 0u;
      const std::uint32_t peer_rows = (rank_ == 0u) ? T1 : T0;
      const std::size_t own_h_off = static_cast<std::size_t>(own_row0) * hidden;
      const std::size_t peer_h_off =
          static_cast<std::size_t>(peer_row0) * hidden;
      const std::size_t own_hc_off =
          static_cast<std::size_t>(own_row0) * hc * hidden;
      const std::size_t own_mix_off =
          static_cast<std::size_t>(own_row0) * 2u * hc;
      const std::size_t own_pre_off = static_cast<std::size_t>(own_row0) * hc;
      const std::uint32_t latent = config_.expert_latent;
      const std::uint32_t used = config_.experts_used;
      const std::uint32_t local_ff = plan_.experts.ff_count;
      const std::uint32_t idx_width = config_.indexer_head_dim;
      const std::uint32_t idx_heads = config_.indexer_heads;
      const std::uint32_t kpool = config_.indexer_kpool;
      const float mla_scale =
          1.0F / std::sqrt(static_cast<float>(config_.key_length_mla));
      const bool sp2_f16_rs =
          std::getenv("HY4_NO_SP2_F16_RS") == nullptr &&
          !Hy4FileExists("/tmp/hy4-no-sp2-f16-rs");
      const bool sp2_async_eng =
          std::getenv("HY4_NO_SP2_ASYNC_ENG") == nullptr &&
          !Hy4FileExists("/tmp/hy4-no-sp2-async-eng") &&
          std::getenv("HY4_NO_ENGRAM") == nullptr;
      const bool sp2_moe_wide1024 =
          T >= 1024u &&
          std::getenv("HY4_NO_MOE_WIDE1024") == nullptr &&
          !Hy4FileExists("/tmp/hy4-no-moe-wide1024");
      const bool sp2_full_wv =
          std::getenv("HY4_NO_SP2_FULL_WV") == nullptr &&
          !Hy4FileExists("/tmp/hy4-no-sp2-full-wv");

      const std::uint32_t eng_out_w = hidden * (hc + 1u);
      const std::uint32_t eng_in_w =
          config_.engram_columns * config_.engram_head_dim;
      constexpr std::uint32_t kEngSliceRows = 384u;
      const bool sp2_eng_f16_wide =
          sp2_f16_rs && std::getenv("HY4_NO_AR_F16") == nullptr &&
          std::getenv("HY4_NO_DENSE_ENG_DRAIN") == nullptr &&
          !Hy4FileExists("/tmp/hy4-no-dense-eng-drain");
      const bool sp2_eng_in_mode =
          !NoStep12() && !Hy4FileExists("/tmp/hy4-no-step12-eng-in") &&
          sp2_async_eng && sp2_f16_rs && up16_enabled_ &&
          (eng_in_w % 512u) == 0u && (eng_out_w % 256u) == 0u &&
          static_cast<std::size_t>(T0) * eng_in_w <= ArChunkFloats();
      const std::uint32_t eng_moe_slice = kEngSliceRows;
      const std::uint32_t eng_dense_slice = kEngSliceRows;

      EnsureFp16Buf(&b_norm_f16_, &b_norm_f16_cap_,
                    static_cast<std::size_t>(T) * hidden);
      EnsureFp16Buf(&b_qr_norm_f16_, &b_qr_norm_f16_cap_,
                    static_cast<std::size_t>(T) * config_.q_lora_rank);
      if (sp2_eng_in_mode) {
        EnsureFp16Buf(&b_engram_rows_f16_, &b_engram_rows_f16_cap_,
                      static_cast<std::size_t>(T) * eng_in_w);
      }
      EnsureFp16Buf(
          &dense_x_f16_, &dense_x_f16_cap_,
          std::max({static_cast<std::size_t>(own_rows) * latent,
                    static_cast<std::size_t>(own_rows) * config_.expert_ff,
                    static_cast<std::size_t>(own_rows) * config_.dense_ff,
                    static_cast<std::size_t>(eng_dense_slice) * eng_in_w}));
      EnsureSp2Buf(&sp2_kv_f16_, &sp2_kv_f16_cap_,
                   static_cast<std::size_t>(T0) * kv_width * sizeof(__half));
      const std::size_t attn_pack_max =
          static_cast<std::size_t>(T0) *
          (config_.q_lora_rank * sizeof(__half) + kv_width * sizeof(__half) +
           (2u * idx_width + idx_heads) * sizeof(float));
      const std::size_t moe_pack_bytes =
          static_cast<std::size_t>(T0) *
          (latent * sizeof(__half) + used * sizeof(std::uint16_t) +
           used * sizeof(float));
      const std::size_t sel_pack_max =
          static_cast<std::size_t>(T0) * 512u * sizeof(std::int32_t);
      EnsureSp2Buf(&sp2_pack_buf_, &sp2_pack_buf_cap_,
                   std::max({attn_pack_max, moe_pack_bytes, sel_pack_max}));

      for (std::uint32_t il_s = 0; il_s < run_layers_; ++il_s) {
        if (layers_[il_s].owns_indexer) {
          const std::uint32_t est_pools =
              current_->indexers[il_s].pool_count +
              (T + kpool - 1u) / kpool + 8u;
          const std::uint32_t est_s0 = (T + 1u) / 2u;
          idx_alloc_ms += EnsureIndexerScores(
              static_cast<std::size_t>(est_s0) * ((est_pools + 7u) & ~7u) *
              sizeof(float));
          break;
        }
      }
      for (std::uint32_t il_r = 0; il_r < run_layers_; ++il_r) {
        if (!layers_[il_r].dense_ffn) {
          (void)MaybeMirrorF32AsQ8(RouterFor(layers_[il_r], T),
                                   config_.num_experts, T, hidden);
        }
      }

      const auto sp2_start_bytes = [&](const void* payload,
                                       std::size_t valid_bytes,
                                       std::size_t wire_bytes,
                                       Communicator::QueuedPartial* q,
                                       hipEvent_t prof[4]) {
        ++ar_count_;
        if (prof != nullptr) ArmExchange(prof);
        std::string error;
        if (!comm_->QueuePartial(wire_bytes, q, &error)) {
          throw std::runtime_error("SP2 queue bytes failed: " + error);
        }
        if (NoStep13() || NoStep13Ar()) {
          Check(hipMemsetAsync(q->arrivals, 0, sizeof(std::uint32_t), nullptr),
                "sp2 arrivals reset");
        }
        CheckKernel(
            hy4_stage_bytes_padded(payload, valid_bytes, q->send, wire_bytes,
                                   SumsOf(q->send, wire_bytes), q->arrivals,
                                   q->ready, q->value),
            "sp2 stage bytes");
        if (prof != nullptr && prof[0] != nullptr) {
          Check(hipEventRecord(prof[1]), "sp2 profile stage");
        }
      };
      const auto sp2_start_f16 = [&](const float* partial,
                                     std::uint32_t valid_count,
                                     std::uint32_t wire_count,
                                     Communicator::QueuedPartial* q,
                                     hipEvent_t prof[4]) {
        ++ar_count_;
        if (prof != nullptr) ArmExchange(prof);
        const std::size_t wire_bytes =
            static_cast<std::size_t>(wire_count) * sizeof(__half);
        std::string error;
        if (!comm_->QueuePartial(wire_bytes, q, &error)) {
          throw std::runtime_error("SP2 queue f16 failed: " + error);
        }
        if (NoStep13() || NoStep13Ar()) {
          Check(hipMemsetAsync(q->arrivals, 0, sizeof(std::uint32_t), nullptr),
                "sp2 arrivals reset");
        }
        CheckKernel(
            hy4_stage_f16_padded(partial, valid_count, q->send, wire_count,
                                 SumsOf(q->send, wire_bytes), q->arrivals,
                                 q->ready, q->value),
            "sp2 stage f16");
        if (prof != nullptr && prof[0] != nullptr) {
          Check(hipEventRecord(prof[1]), "sp2 profile stage f16");
        }
      };
      const auto sp2_wait = [&](const Communicator::QueuedPartial& q,
                                hipEvent_t prof[4]) {
        if (prof != nullptr && prof[0] != nullptr) {
          Check(hipEventRecord(prof[2]), "sp2 profile wait");
        }
        CheckKernel(
            hy4_wait_value(q.arrived, q.value, q.wait_ticks, q.timed_out),
            "sp2 wait");
      };
      const auto sp2_close_prof = [&](hipEvent_t prof[4], int site,
                                      std::uint32_t count) {
        if (prof != nullptr) CloseExchange(prof, site, count);
      };

      bool own_attn_norm_ready = false;
      const bool attn_ar_f16 = UseArF16(
          kArAttnOut,
          static_cast<std::uint32_t>(std::min<std::size_t>(
              static_cast<std::size_t>(T) * hidden, std::size_t(1) << 20)));
      const bool lat_ar_f16 = UseArF16(kArLatent, T * latent);

      std::vector<EngramAsyncJob> sp2_eng_jobs;
      if (sp2_async_eng) {
        std::uint32_t prev_eng_after = 0u;
        for (std::uint32_t il_e = 0; il_e < run_layers_; ++il_e) {
          if (layers_[il_e].engram_index < 0) continue;
          const std::uint32_t earliest = std::max<std::uint32_t>(
              prev_eng_after, il_e > 6u ? il_e - 6u : 0u);
          if (earliest < il_e && il_e < engram_prefetch_.size() &&
              engram_prefetch_[il_e] != nullptr &&
              engram_prefetch_[il_e]->hashes.size() == T) {
            sp2_eng_jobs.push_back({earliest, il_e});
          }
          prev_eng_after = sp2_eng_f16_wide ? il_e : (il_e + 1u);
        }
      }
      struct Sp2EngState {
        enum class Phase : std::uint8_t {
          kIdle = 0,
          kNeedInputRs = 1,
          kNeedKvGemm = 2,
          kNpuInFlight = 3,
          kReady = 4,
        };
        bool active = false;
        Phase phase = Phase::kIdle;
        std::size_t job_cursor = 0;
        std::uint32_t target_il = 0;
        std::uint32_t start_il = 0;
        std::uint32_t off = 0;
        std::uint32_t kv_enqueued = 0;
        std::uint32_t npu_slots_used = 0;
        std::uint32_t npu_off[2] = {0u, 0u};
        Hy4NpuOffload::PendingJob npu_jobs[2]{};
      } sp2_eng;

      __half* own_eng_f16 =
          sp2_eng_in_mode
              ? (static_cast<__half*>(b_engram_rows_f16_) +
                 static_cast<std::size_t>(own_row0) * eng_in_w)
              : nullptr;

      const auto sp2_begin_eng = [&](std::uint32_t start_il,
                                     std::uint32_t target_il) {
        const DeviceLayer& tl = layers_[target_il];
        std::shared_ptr<EngramPrefetch> pf = engram_prefetch_[target_il];
        pf->ready_future.get();
        UploadEngramPrefetch(*pf);
        engram_prefetch_[target_il].reset();
        CheckKernel(hy4_engram_rows_norm_batch(
                        b_engram_rows_, tl.engram_lookup_norm.as<float>(),
                        b_engram_valid_, T, config_.engram_columns,
                        config_.engram_head_dim, 1.1920929e-07F),
                    "sp2 async engram norm");
        sp2_eng.active = true;
        sp2_eng.phase = sp2_eng_in_mode ? Sp2EngState::Phase::kNeedInputRs
                                        : Sp2EngState::Phase::kIdle;
        sp2_eng.start_il = start_il;
        sp2_eng.target_il = target_il;
        sp2_eng.off = 0u;
        sp2_eng.kv_enqueued = 0u;
        sp2_eng.npu_slots_used = 0u;
        sp2_eng.npu_jobs[0] = {};
        sp2_eng.npu_jobs[1] = {};
      };

      const auto sp2_eng_in_start_rs = [&](Communicator::QueuedPartial* q,
                                           hipEvent_t prof[4], int* rs_mode) {
        const bool eng_f16 = UseArF16(
            kArEngram,
            static_cast<std::uint32_t>(std::min<std::size_t>(
                static_cast<std::size_t>(T0) * eng_in_w, std::size_t(1) << 20)));
        float* peer_src =
            b_engram_rows_ + static_cast<std::size_t>(peer_row0) * eng_in_w;
        if (sp2_f16_rs && eng_f16) {
          sp2_start_f16(peer_src, peer_rows * eng_in_w, T0 * eng_in_w, q, prof);
          *rs_mode = 1;
        } else {
          sp2_start_bytes(
              peer_src,
              static_cast<std::size_t>(peer_rows) * eng_in_w * sizeof(float),
              static_cast<std::size_t>(T0) * eng_in_w * sizeof(float), q, prof);
          *rs_mode = eng_f16 ? (rank_ == 0u ? 4 : 3) : 2;
        }
      };

      const auto sp2_eng_in_finish_rs = [&](const Communicator::QueuedPartial& q,
                                            hipEvent_t prof[4], int rs_mode) {
        sp2_wait(q, prof);
        CheckKernel(
            hy4_sp2_finish_rs(
                b_engram_rows_ + static_cast<std::size_t>(own_row0) * eng_in_w,
                q.peer, own_rows * eng_in_w, rs_mode, own_eng_f16),
            "sp2 engram input rs");
        sp2_close_prof(prof, kArEngram, T0 * eng_in_w);
        sp2_eng.phase = Sp2EngState::Phase::kNeedKvGemm;
      };

      const auto sp2_eng_in_enqueue_npu = [&]() {
        if (!sp2_eng_in_mode || !sp2_eng.active ||
            sp2_eng.phase != Sp2EngState::Phase::kNeedKvGemm) {
          return;
        }
        std::uint32_t off = sp2_eng.kv_enqueued;
        while (off < own_rows && sp2_eng.npu_slots_used < 2u) {
          const int slot = static_cast<int>(sp2_eng.npu_slots_used);
          const Hy4NpuOffload::PendingJob job = npu_chunk_.EnqueueDirect(
              Hy4NpuOp::kEngramKv, sp2_eng.target_il, slot, /*is_peer=*/false,
              own_eng_f16 + static_cast<std::size_t>(off) * eng_in_w,
              own_rows - off);
          if (!job.active) break;
          sp2_eng.npu_off[sp2_eng.npu_slots_used] = off;
          sp2_eng.npu_jobs[sp2_eng.npu_slots_used] = job;
          ++sp2_eng.npu_slots_used;
          off += job.npu_rows;
        }
        sp2_eng.kv_enqueued = off;
        if (sp2_eng.npu_slots_used > 0u) {
          sp2_eng.phase = Sp2EngState::Phase::kNpuInFlight;
        }
      };

      const auto sp2_eng_in_run_gpu_kv = [&](const DeviceLayer& tl,
                                             std::uint32_t row_off,
                                             std::uint32_t rcnt) {
        if (rcnt == 0u) return;
        float* out_ptr =
            b_engram_kv_ +
            static_cast<std::size_t>(own_row0 + row_off) * eng_out_w;
        DenseMatmulN(tl.engram_kv, nullptr, out_ptr, eng_out_w, rcnt, eng_in_w,
                     nullptr,
                     own_eng_f16 + static_cast<std::size_t>(row_off) * eng_in_w);
        CheckKernel(
            hy4_add_bias_batch(out_ptr, tl.engram_kv_b.as<float>(), rcnt,
                               eng_out_w),
            "sp2 eng in bias");
      };

      const auto sp2_eng_in_finish_kv = [&](const DeviceLayer& tl) {
        if (!sp2_eng_in_mode || !sp2_eng.active ||
            sp2_eng.phase == Sp2EngState::Phase::kReady) {
          return;
        }
        if (sp2_eng.phase == Sp2EngState::Phase::kNeedInputRs) {
          Communicator::QueuedPartial q_eng_in{};
          std::array<hipEvent_t, 4> prof_eng_in{};
          prof_eng_in.fill(nullptr);
          int rs_mode = 2;
          sp2_eng_in_start_rs(&q_eng_in, prof_eng_in.data(), &rs_mode);
          sp2_eng_in_finish_rs(q_eng_in, prof_eng_in.data(), rs_mode);
        }
        for (std::uint32_t i = 0u; i < sp2_eng.npu_slots_used; ++i) {
          Hy4NpuOffload::PendingJob& job = sp2_eng.npu_jobs[i];
          const std::uint32_t row_off = sp2_eng.npu_off[i];
          std::uint32_t done = 0u;
          float* out_ptr =
              b_engram_kv_ +
              static_cast<std::size_t>(own_row0 + row_off) * eng_out_w;
          if (job.active) {
            (void)npu_chunk_.offload->FinishLinear(
                &job, tl.engram_kv_b.as<float>(), out_ptr, &done, nullptr);
          }
          if (done < job.npu_rows) {
            sp2_eng_in_run_gpu_kv(tl, row_off + done, job.npu_rows - done);
          }
        }
        sp2_eng.npu_slots_used = 0u;
        if (sp2_eng.kv_enqueued < own_rows) {
          sp2_eng_in_run_gpu_kv(tl, sp2_eng.kv_enqueued,
                                own_rows - sp2_eng.kv_enqueued);
          sp2_eng.kv_enqueued = own_rows;
        }
        sp2_eng.phase = Sp2EngState::Phase::kReady;
      };
      const auto sp2_run_eng_slice_sync = [&](const DeviceLayer& el,
                                              std::uint32_t off) {
        const std::uint32_t w_rows = std::min(eng_moe_slice, T0 - off);
        const std::uint32_t own_v =
            off < own_rows ? std::min(w_rows, own_rows - off) : 0u;
        const std::uint32_t peer_v =
            off < peer_rows ? std::min(w_rows, peer_rows - off) : 0u;
        const bool eng_f16 = UseArF16(
            kArEngram,
            static_cast<std::uint32_t>(std::min<std::size_t>(
                static_cast<std::size_t>(w_rows) * eng_out_w,
                std::size_t(1) << 20)));
        if (peer_v > 0u) {
          DenseMatmulN(
              el.engram_kv,
              b_engram_rows_ +
                  static_cast<std::size_t>(peer_row0 + off) * eng_in_w,
              b_engram_kv_ +
                  static_cast<std::size_t>(peer_row0 + off) * eng_out_w,
              eng_out_w, peer_v, eng_in_w);
        }
        Communicator::QueuedPartial q_eng{};
        std::array<hipEvent_t, 4> prof_eng{};
        prof_eng.fill(nullptr);
        float* peer_src =
            b_engram_kv_ +
            static_cast<std::size_t>(peer_row0 + off) * eng_out_w;
        int eng_rs_mode = 2;
        if (sp2_f16_rs && eng_f16) {
          sp2_start_f16(peer_src, peer_v * eng_out_w, w_rows * eng_out_w,
                        &q_eng, prof_eng.data());
          eng_rs_mode = 1;
        } else {
          sp2_start_bytes(
              peer_src,
              static_cast<std::size_t>(peer_v) * eng_out_w * sizeof(float),
              static_cast<std::size_t>(w_rows) * eng_out_w * sizeof(float),
              &q_eng, prof_eng.data());
          eng_rs_mode = eng_f16 ? (rank_ == 0u ? 4 : 3) : 2;
        }
        if (own_v > 0u) {
          DenseMatmulN(
              el.engram_kv,
              b_engram_rows_ +
                  static_cast<std::size_t>(own_row0 + off) * eng_in_w,
              b_engram_kv_ +
                  static_cast<std::size_t>(own_row0 + off) * eng_out_w,
              eng_out_w, own_v, eng_in_w);
        }
        sp2_wait(q_eng, prof_eng.data());
        if (own_v > 0u) {
          CheckKernel(
              hy4_sp2_finish_rs(
                  b_engram_kv_ +
                      static_cast<std::size_t>(own_row0 + off) * eng_out_w,
                  q_eng.peer, own_v * eng_out_w, eng_rs_mode),
              "sp2 engram rs");
        }
        sp2_close_prof(prof_eng.data(), kArEngram, w_rows * eng_out_w);
      };

      for (std::uint32_t il = 0; il < run_layers_; ++il) {
        const DeviceLayer& l = layers_[il];
        ar_note_ = il * 128u;
        ArmArProfile();
        if (!ar_samples_.empty()) DrainArProfile();

        const std::uint32_t layer_q_dim = l.heads * config_.key_length_mla;
        const std::uint32_t layer_v_dim = l.heads * v_head;
        const std::uint32_t cache_rows = l.is_swa ? SwaRows() : context_;
        const bool has_idx =
            l.owns_indexer && std::getenv("HY4_NO_INDEXER") == nullptr;

        hipEvent_t pf_ev[8] = {};
        if (prefill_timing) {
          for (auto& ev : pf_ev) {
            Check(hipEventCreate(&ev), "sp2 prefill timing event");
          }
          Check(hipEventRecord(pf_ev[0]), "sp2 pf ev 0");
        }

        // Step 1: Finish async Engram (or run sync fallback) & kick off next
        // upcoming Engram job 6 layers early!
        const auto pf_eng0 = std::chrono::steady_clock::now();
        if (l.engram_index >= 0 && std::getenv("HY4_NO_ENGRAM") == nullptr) {
          if (sp2_eng.active && sp2_eng.target_il == il) {
            if (sp2_eng_in_mode) {
              sp2_eng_in_finish_kv(l);
            } else {
              for (std::uint32_t off = sp2_eng.off; off < T0;
                   off += eng_moe_slice) {
                sp2_run_eng_slice_sync(l, off);
              }
              CheckKernel(
                  hy4_add_bias_batch(
                      b_engram_kv_ +
                          static_cast<std::size_t>(own_row0) * eng_out_w,
                      l.engram_kv_b.as<float>(), own_rows, eng_out_w),
                  "sp2 async engram bias");
            }
            CheckKernel(
                hy4_engram_gate_batch(
                    b_hc_state_ + own_hc_off,
                    b_engram_kv_ +
                        static_cast<std::size_t>(own_row0) * eng_out_w,
                    l.engram_gate.as<float>(), l.engram_hc_scale.as<float>(),
                    l.engram_pre_gamma.as<float>(), hc, hidden, own_rows,
                    1.1920929e-07F),
                "sp2 async engram gate");
            sp2_eng.active = false;
            sp2_eng.phase = Sp2EngState::Phase::kIdle;
            ++sp2_eng.job_cursor;
          } else {
            std::shared_ptr<EngramPrefetch> pf =
                il < engram_prefetch_.size() ? engram_prefetch_[il] : nullptr;
            if (pf != nullptr) {
              pf->ready_future.get();
              UploadEngramPrefetch(*pf);
              engram_prefetch_[il].reset();
            } else {
              AddEngramBatch(l, il, tokens, start_pos);
            }
            if (pf != nullptr) {
              CheckKernel(hy4_engram_rows_norm_batch(
                              b_engram_rows_, l.engram_lookup_norm.as<float>(),
                              b_engram_valid_, T, config_.engram_columns,
                              config_.engram_head_dim, 1.1920929e-07F),
                          "sp2 engram norm");
              for (std::uint32_t off = 0u; off < T0; off += eng_moe_slice) {
                sp2_run_eng_slice_sync(l, off);
              }
              CheckKernel(
                  hy4_add_bias_batch(
                      b_engram_kv_ +
                          static_cast<std::size_t>(own_row0) * eng_out_w,
                      l.engram_kv_b.as<float>(), own_rows, eng_out_w),
                  "sp2 engram bias");
              CheckKernel(
                  hy4_engram_gate_batch(
                      b_hc_state_ + own_hc_off,
                      b_engram_kv_ +
                          static_cast<std::size_t>(own_row0) * eng_out_w,
                      l.engram_gate.as<float>(), l.engram_hc_scale.as<float>(),
                      l.engram_pre_gamma.as<float>(), hc, hidden, own_rows,
                      1.1920929e-07F),
                  "sp2 engram gate");
            }
          }
          own_attn_norm_ready = false;
        }
        if (!sp2_eng.active && sp2_eng.job_cursor < sp2_eng_jobs.size() &&
            il == sp2_eng_jobs[sp2_eng.job_cursor].start_il) {
          sp2_begin_eng(sp2_eng_jobs[sp2_eng.job_cursor].start_il,
                        sp2_eng_jobs[sp2_eng.job_cursor].target_il);
        }
        if (prefill_timing) {
          Check(hipDeviceSynchronize(), "sp2 eng sync");
          pf_engram_ms += std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - pf_eng0)
                              .count();
          Check(hipEventRecord(pf_ev[1]), "sp2 pf ev 1");
        }

        // Step 2: Attention HC input norm on own_rows (skipped when fused at
        // the end of Layer il - 1).
        const auto pf_attn0 = std::chrono::steady_clock::now();
        __half* own_norm_f16 = static_cast<__half*>(b_norm_f16_) + own_h_off;
        __half* peer_norm_f16 = static_cast<__half*>(b_norm_f16_) + peer_h_off;
        if (own_attn_norm_ready) {
          own_attn_norm_ready = false;
        } else {
          CheckKernel(hy4_hc_norm_mix(b_hc_state_ + own_hc_off,
                                      l.hc_attn_fn.as<float>(),
                                      b_hc_mixes_ + own_mix_off, own_rows,
                                      hc * hidden, 2u * hc, config_.rms_eps),
                      "sp2 hc attn norm mix");
          CheckKernel(hy4_hc_mix_batch(b_hc_mixes_ + own_mix_off,
                                       l.hc_attn_scale.as<float>(),
                                       l.hc_attn_base.as<float>(), hc, own_rows,
                                       config_.hc_magnitude, config_.hc_eps,
                                       b_hc_pre_ + own_pre_off,
                                       b_hc_post_ + own_pre_off),
                      "sp2 hc attn mix");
          CheckKernel(
              hy4_hc_reduce_norm_f16(
                  b_hc_state_ + own_hc_off, b_hc_pre_ + own_pre_off,
                  l.attn_norm.as<float>(),
                  has_idx ? (b_norm_ + own_h_off) : nullptr, own_norm_f16, hc,
                  hidden, own_rows, config_.rms_eps),
              "sp2 hc attn reduce norm f16");
        }
        npu_chunk_.TryEnqueue(il, 0, /*is_peer=*/false, own_norm_f16, own_rows);

        // Step 3: Sequence-parallel wq_a, q_a_norm, wkv_a_mqa, StoreKvRingF16,
        // and Indexer K/V/Gate/Proj on own_rows, then send q_pack FIRST
        // (6.25 MiB SWA / 8.31 MiB MLA) overlapped under wq_b + absorb_q(own)!
        __half* own_qr_f16 =
            static_cast<__half*>(b_qr_norm_f16_) +
            static_cast<std::size_t>(own_row0) * config_.q_lora_rank;
        __half* peer_qr_f16 =
            static_cast<__half*>(b_qr_norm_f16_) +
            static_cast<std::size_t>(peer_row0) * config_.q_lora_rank;
        DenseMatmulN(l.wq_a, nullptr, b_qr_, config_.q_lora_rank, own_rows,
                     hidden, nullptr, own_norm_f16);
        CheckKernel(
            hy4_rms_norm_f16(b_qr_, l.q_a_norm.as<float>(), nullptr, own_qr_f16,
                             own_rows, config_.q_lora_rank, config_.rms_eps),
            "sp2 q_a norm f16");
        DenseMatmulN(l.wkv_a_mqa, nullptr, b_kv_, kv_width, own_rows, hidden,
                     nullptr, own_norm_f16);
        StoreKvRingF16(*current_, b_kv_, l.kv_a_norm.as<float>(), sp2_kv_f16_,
                       own_rows, kv_width, config_.kv_lora_rank, rot,
                       start_pos + own_row0, 0u, 0u, config_.RopeThetaFor(il),
                       config_.rms_eps, "sp2 kv store");
        if (has_idx) {
          DenseMatmulN(l.indexer_attn_k, nullptr, b_idx_ik_, idx_width,
                       own_rows, hidden, nullptr, own_norm_f16);
          CheckKernel(hy4_rms_norm(b_idx_ik_, l.indexer_k_norm.as<float>(),
                                   b_idx_ik_, own_rows, idx_width,
                                   config_.rms_eps),
                      "sp2 idx k norm");
          DenseMatmulN(l.indexer_kpool_value, b_idx_ik_, b_idx_iv_, idx_width,
                       own_rows, idx_width);
          DenseMatmulN(l.indexer_kpool_gate, b_idx_ik_, b_idx_ig_, idx_width,
                       own_rows, idx_width);
          DenseMatmulN(l.indexer_proj, b_norm_ + own_h_off, b_idx_weights_,
                       idx_heads, own_rows, hidden, nullptr, own_norm_f16);
        }
        CheckKernel(
            hy4_sp2_pack_attn(own_qr_f16, sp2_kv_f16_,
                              has_idx ? b_idx_iv_ : nullptr,
                              has_idx ? b_idx_ig_ : nullptr,
                              has_idx ? b_idx_weights_ : nullptr, sp2_pack_buf_,
                              own_rows, T0, config_.q_lora_rank, kv_width,
                              idx_width, idx_heads, has_idx ? 1 : 0),
            "sp2 pack attn");

        const std::size_t attn_pack_bytes =
            static_cast<std::size_t>(T0) *
            (config_.q_lora_rank * sizeof(__half) + kv_width * sizeof(__half) +
             (has_idx ? (2u * idx_width + idx_heads) * sizeof(float) : 0u));
        Communicator::QueuedPartial q_pack{};
        std::array<hipEvent_t, 4> prof_pack{};
        prof_pack.fill(nullptr);
        sp2_start_bytes(sp2_pack_buf_, attn_pack_bytes, attn_pack_bytes,
                        &q_pack, prof_pack.data());

        const auto run_wqb_absorb = [&](std::uint32_t r0, std::uint32_t rcnt,
                                        const void* qr_f16_ptr) {
          float* q_slice =
              b_q_ + static_cast<std::size_t>(r0) * layer_q_dim;
          __half* q_abs_slice =
              b_q_abs_half_ + static_cast<std::size_t>(r0) * l.heads * kv_width;
          DenseMatmulN(l.wq_b, nullptr, q_slice, layer_q_dim, rcnt,
                       config_.q_lora_rank, nullptr, qr_f16_ptr);
          bool f16_abs = false;
          if (text_rope_pos0_ok && hy4_proj_gemm_tiled(rcnt) != 0) {
            f16_abs =
                hy4_absorb_q_packed_pos0_f16_tiled(
                    q_slice, l.wk_b.data, rcnt, l.heads, nope,
                    config_.kv_lora_rank, rot, text_rope_pos0 + r0,
                    config_.RopeThetaFor(il), q_abs_slice, nullptr) != 0;
          }
          if (!f16_abs) {
            CheckKernel(hy4_split_q(q_slice, b_q_nope_, b_q_pe_, rcnt, l.heads,
                                    config_.key_length_mla, nope, rot),
                        "sp2 split q");
            ApplyRopePairs(*current_, b_q_pe_, rcnt, l.heads, rot,
                           start_pos + r0, config_.RopeThetaFor(il),
                           "sp2 q rope");
            CheckKernel(hy4_absorb_q_f16(b_q_nope_, b_q_pe_, l.wk_b.data, rcnt,
                                         l.heads, nope, config_.kv_lora_rank,
                                         rot, q_abs_slice),
                        "sp2 absorb q f16");
          }
        };

        run_wqb_absorb(own_row0, own_rows, own_qr_f16);

        bool precomputed_idx_q = false;
        if (has_idx && !Hy4FileExists("/tmp/hy4-no-idx-q-overlap")) {
          const std::uint32_t max_pools_pre = std::max<std::uint32_t>(
              1u, config_.indexer_top_k / kpool -
                      (config_.indexer_select_tail ? 1u : 0u));
          const std::uint32_t full_keys_pre = max_pools_pre * kpool;
          const std::uint32_t fast_pre =
              start_pos < full_keys_pre
                  ? std::min<std::uint32_t>(T, full_keys_pre - start_pos)
                  : 0u;
          const std::uint32_t sparse_pre = T - fast_pre;
          const std::uint32_t s0_pre = (sparse_pre + 1u) / 2u;
          const IndexerState& st_pre = current_->indexers[il];
          const bool use_f16_pre =
              step5b_idx_f16pool_ && idx_width == 128u &&
              st_pre.pool_f16 != nullptr && st_pre.pool_norm != nullptr;
          if (fast_pre == 0u && sparse_pre >= 256u && use_f16_pre &&
              s0_pre == T0 && own_rows > 0u) {
            DenseMatmulN(
                l.indexer_attn_q_b, nullptr,
                b_idx_iq_ +
                    static_cast<std::size_t>(own_row0) * idx_heads * idx_width,
                idx_heads * idx_width, own_rows, config_.q_lora_rank, nullptr,
                own_qr_f16);
            RopeTailTokens(
                *current_,
                b_idx_iq_ +
                    static_cast<std::size_t>(own_row0) * idx_heads * idx_width,
                own_rows, idx_heads, idx_width, rot, start_pos + own_row0,
                config_.RopeThetaFor(il), "sp2 idx q rope pre");
            precomputed_idx_q = true;
          }
        }

        sp2_wait(q_pack, prof_pack.data());
        CheckKernel(
            hy4_sp2_unpack_attn(
                sp2_pack_buf_, q_pack.peer, b_qr_norm_f16_,
                current_->kv_cache[il], has_idx ? b_idx_iv_ : nullptr,
                has_idx ? b_idx_ig_ : nullptr,
                has_idx ? b_idx_weights_ : nullptr, own_row0, own_rows,
                peer_row0, peer_rows, T0, start_pos,
                l.is_swa ? cache_rows : 0u, config_.q_lora_rank, kv_width,
                idx_width, idx_heads, has_idx ? 1 : 0),
            "sp2 unpack attn");
        sp2_close_prof(prof_pack.data(), kArAttnOut,
                       static_cast<std::uint32_t>(attn_pack_bytes / 4u));

        // Step 4: Send q_norm SECOND (own_norm_f16 -> peer_norm_f16, 12 MiB),
        // 100% hidden under wq_b + absorb_q(peer) + Indexer / Attention Core!
        Communicator::QueuedPartial q_norm{};
        std::array<hipEvent_t, 4> prof_norm{};
        prof_norm.fill(nullptr);
        sp2_start_bytes(
            own_norm_f16,
            static_cast<std::size_t>(own_rows) * hidden * sizeof(__half),
            static_cast<std::size_t>(T0) * hidden * sizeof(__half), &q_norm,
            prof_norm.data());
        bool q_norm_open = true;
        const auto finish_q_norm = [&]() {
          if (q_norm_open) {
            sp2_wait(q_norm, prof_norm.data());
            Check(hipMemcpyAsync(peer_norm_f16, q_norm.peer,
                                 static_cast<std::size_t>(peer_rows) * hidden *
                                     sizeof(__half),
                                 hipMemcpyDeviceToDevice, nullptr),
                  "sp2 copy peer norm f16");
            sp2_close_prof(prof_norm.data(), kArAttnOut, T0 * (hidden / 2u));
            q_norm_open = false;
          }
        };

        run_wqb_absorb(peer_row0, peer_rows, peer_qr_f16);

        bool npu_peer_enqueued = false;
        const auto maybe_enqueue_npu_peer = [&]() {
          if (npu_peer_enqueued) return;
          if (!npu_chunk_.WillOffload(il, /*is_peer=*/true, peer_rows)) return;
          finish_q_norm();
          npu_chunk_.TryEnqueue(il, 1, /*is_peer=*/true, peer_norm_f16,
                                peer_rows);
          npu_peer_enqueued = true;
        };

        if (prefill_timing) {
          Check(hipEventRecord(pf_ev[2]), "sp2 pf ev 2");
        }

        // Step 5 & 6: Indexer split-query selection + out_half Attention!
        if (has_idx) {
          hipEvent_t idx_ev[4] = {};
          if (prefill_timing) {
            for (auto& ev : idx_ev) {
              Check(hipEventCreate(&ev), "sp2 idx ev");
            }
            Check(hipEventRecord(idx_ev[0]), "sp2 idx ev 0");
          }
          const float theta = config_.RopeThetaFor(il);
          IndexerState& st = current_->indexers[il];
          const std::uint32_t max_pools = std::max<std::uint32_t>(
              1u, config_.indexer_top_k / kpool -
                      (config_.indexer_select_tail ? 1u : 0u));
          const std::uint32_t mask_cells = max_pools * kpool + kpool;
          const std::uint32_t full_keys = max_pools * kpool;
          std::uint32_t fast = 0u;
          if (start_pos < full_keys) {
            fast = std::min<std::uint32_t>(T, full_keys - start_pos);
          }
          const std::uint32_t first_end =
              start_pos + (kpool - 1u - start_pos % kpool) % kpool;
          const std::uint32_t pools =
              first_end < start_pos + T
                  ? (start_pos + T - 1u - first_end) / kpool + 1u
                  : 0u;
          CheckKernel(hy4_indexer_store_chunk(b_idx_iv_, b_idx_ig_, st.iv,
                                              st.ig, T, idx_width, start_pos,
                                              IndexerRingRows()),
                      "sp2 idx store");
          if (pools > 0u) {
            if (current_->HasVisionRope()) {
              CheckKernel(
                  hy4_indexer_pool_batch_mrope(
                      st.iv, st.ig, l.indexer_kpool_ape.as<float>(),
                      l.indexer_kpool_norm.as<float>(),
                      st.pool +
                          static_cast<std::size_t>(st.pool_count) * idx_width,
                      first_end + 1u - kpool, pools, kpool, idx_width, rot,
                      current_->DeviceRope(), theta, config_.rms_eps,
                      IndexerRingRows()),
                  "sp2 idx pool mrope");
            } else {
              CheckKernel(
                  hy4_indexer_pool_batch(
                      st.iv, st.ig, l.indexer_kpool_ape.as<float>(),
                      l.indexer_kpool_norm.as<float>(),
                      st.pool +
                          static_cast<std::size_t>(st.pool_count) * idx_width,
                      first_end + 1u - kpool, pools, kpool, idx_width, rot,
                      theta, config_.rms_eps, IndexerRingRows()),
                  "sp2 idx pool");
            }
            st.pool_count += pools;
          }
          if (prefill_timing) {
            Check(hipEventRecord(idx_ev[1]), "sp2 idx ev 1");
          }
          if (fast < T && st.pool_count > 0u) {
            const std::uint32_t sparse = T - fast;
            const bool use_f16pool = step5b_idx_f16pool_ &&
                                     idx_width == 128u &&
                                     st.pool_f16 != nullptr &&
                                     st.pool_norm != nullptr;
            if (use_f16pool) {
              SyncIndexerPoolF16(st, st.pool_count, idx_width);
            }
            CheckKernel(hy4_indexer_fill_pool_counts(
                            b_idx_pool_counts_, start_pos + fast, sparse,
                            st.pool_count, kpool),
                        "sp2 idx pool counts");
            const float idx_wscale =
                1.0F / std::sqrt(static_cast<float>(idx_width * idx_heads));
            if (sparse >= 256u && use_f16pool) {
              const std::uint32_t s0 = (sparse + 1u) / 2u;
              const std::uint32_t s1 = sparse - s0;
              const std::uint32_t s_row0 = (rank_ == 0u) ? 0u : s0;
              const std::uint32_t s_rows = (rank_ == 0u) ? s0 : s1;
              const std::uint32_t s_peer0 = (rank_ == 0u) ? s0 : 0u;
              const std::uint32_t s_peer_rows = (rank_ == 0u) ? s1 : s0;
              const std::uint32_t q_row0 = fast + s_row0;
              idx_alloc_ms += EnsureIndexerScores(
                  static_cast<std::size_t>(s_rows) *
                  ((st.pool_count + 7u) & ~7u) * sizeof(float));
              if (!precomputed_idx_q) {
                DenseMatmulN(
                    l.indexer_attn_q_b, nullptr,
                    b_idx_iq_ +
                        static_cast<std::size_t>(q_row0) * idx_heads * idx_width,
                    idx_heads * idx_width, s_rows, config_.q_lora_rank, nullptr,
                    static_cast<const __half*>(b_qr_norm_f16_) +
                        static_cast<std::size_t>(q_row0) * config_.q_lora_rank);
                RopeTailTokens(
                    *current_,
                    b_idx_iq_ +
                        static_cast<std::size_t>(q_row0) * idx_heads * idx_width,
                    s_rows, idx_heads, idx_width, rot, start_pos + q_row0, theta,
                    "sp2 idx q rope");
              }
              CheckKernel(
                  hy4_indexer_select_batch_f16pool(
                      b_idx_iq_ + static_cast<std::size_t>(q_row0) * idx_heads *
                                      idx_width,
                      b_idx_weights_ +
                          static_cast<std::size_t>(q_row0) * idx_heads,
                      st.pool, st.pool_f16, st.pool_norm,
                      b_idx_pool_counts_ + s_row0, s_rows, st.pool_count,
                      idx_heads, idx_width, idx_wscale, max_pools,
                      config_.indexer_top_k, kpool, start_pos + q_row0,
                      mask_cells, b_idx_scores_batch_,
                      b_idx_selected_batch_ +
                          static_cast<std::size_t>(s_row0) * max_pools,
                      /*cells=*/nullptr),
                  "sp2 idx select split");

              // Expand own s_rows cells FIRST, start q_sel RDMA, and overlap
              // MlaPrefill on (fast + own s_rows) while q_sel flies!
              if (s_rows > 0u) {
                CheckKernel(
                    hy4_indexer_expand_cells(
                        b_idx_selected_batch_ +
                            static_cast<std::size_t>(s_row0) * max_pools,
                        b_idx_pool_counts_ + s_row0, s_rows, max_pools,
                        mask_cells, kpool, start_pos + fast + s_row0,
                        config_.indexer_top_k,
                        b_mask_cells_ +
                            static_cast<std::size_t>(fast + s_row0) *
                                mask_cells),
                    "sp2 idx expand own cells");
              }

              // Finish q_norm (already arrived ~6 ms ago!) before q_sel so
              // strictly at most 1 RDMA exchange is ever in flight!
              finish_q_norm();
              maybe_enqueue_npu_peer();

              Communicator::QueuedPartial q_sel{};
              std::array<hipEvent_t, 4> prof_sel{};
              prof_sel.fill(nullptr);
              const bool sel_u16 = (st.pool_count < 65535u);
              const std::uint32_t total_u16 = (s0 * max_pools + 1u) & ~1u;
              if (sel_u16) {
                const std::size_t sel_wire =
                    static_cast<std::size_t>(total_u16) * sizeof(std::uint16_t);
                CheckKernel(
                    hy4_sp2_pack_sel_u16(
                        b_idx_selected_batch_ +
                            static_cast<std::size_t>(s_row0) * max_pools,
                        sp2_pack_buf_, s_rows * max_pools, total_u16),
                    "sp2 pack sel u16");
                sp2_start_bytes(sp2_pack_buf_, sel_wire, sel_wire, &q_sel,
                                prof_sel.data());
              } else {
                const std::size_t valid_b =
                    static_cast<std::size_t>(s_rows) * max_pools *
                    sizeof(std::int32_t);
                const std::size_t wire_b =
                    static_cast<std::size_t>(s0) * max_pools *
                    sizeof(std::int32_t);
                sp2_start_bytes(
                    b_idx_selected_batch_ +
                        static_cast<std::size_t>(s_row0) * max_pools,
                    valid_b, wire_b, &q_sel, prof_sel.data());
              }

              if (prefill_timing) {
                Check(hipEventRecord(idx_ev[2]), "sp2 idx ev 2");
              }

              const auto run_mla_slice = [&](std::uint32_t sub_t0,
                                             std::uint32_t sub_n,
                                             bool use_sel) {
                if (sub_n == 0u) return;
                const auto* q_sub =
                    static_cast<const __half*>(b_q_abs_half_) +
                    static_cast<std::size_t>(sub_t0) * l.heads * kv_width;
                const std::int32_t* sel_sub =
                    use_sel ? (b_mask_cells_ +
                               static_cast<std::size_t>(sub_t0) * mask_cells)
                            : nullptr;
                auto* out_sub =
                    reinterpret_cast<__half*>(b_attn_heads_) +
                    static_cast<std::size_t>(sub_t0) * l.heads *
                        config_.kv_lora_rank;
                CheckKernel(
                    hy4_mla_prefill_f16_out_half(
                        q_sub, current_->kv_cache[il], context_, 0,
                        static_cast<std::int32_t>(start_pos + sub_t0), 0,
                        sel_sub, mask_cells, l.attn_sinks.as<float>(),
                        mla_scale, out_sub, sub_n, l.heads, kv_width,
                        config_.kv_lora_rank),
                    "sp2 mla prefill slice");
              };

              if (!Hy4FileExists("/tmp/hy4-no-sel-overlap")) {
                if (s_row0 == 0u) {
                  run_mla_slice(0u, fast + s_rows, fast + s_rows > fast);
                } else {
                  if (fast > 0u) run_mla_slice(0u, fast, false);
                  run_mla_slice(fast + s_row0, s_rows, true);
                }
              }

              sp2_wait(q_sel, prof_sel.data());
              if (sel_u16) {
                CheckKernel(
                    hy4_sp2_unpack_sel_u16(
                        q_sel.peer,
                        b_idx_selected_batch_ +
                            static_cast<std::size_t>(s_peer0) * max_pools,
                        s_peer_rows * max_pools),
                    "sp2 unpack sel u16");
                sp2_close_prof(prof_sel.data(), kArAttnRow, total_u16 / 2u);
              } else {
                Check(hipMemcpyAsync(
                          b_idx_selected_batch_ +
                              static_cast<std::size_t>(s_peer0) * max_pools,
                          q_sel.peer,
                          static_cast<std::size_t>(s_peer_rows) * max_pools *
                              sizeof(std::int32_t),
                          hipMemcpyDeviceToDevice, nullptr),
                      "sp2 copy sel i32");
                sp2_close_prof(prof_sel.data(), kArAttnRow, s0 * max_pools);
              }
              if (s_peer_rows > 0u) {
                CheckKernel(
                    hy4_indexer_expand_cells(
                        b_idx_selected_batch_ +
                            static_cast<std::size_t>(s_peer0) * max_pools,
                        b_idx_pool_counts_ + s_peer0, s_peer_rows, max_pools,
                        mask_cells, kpool, start_pos + fast + s_peer0,
                        config_.indexer_top_k,
                        b_mask_cells_ +
                            static_cast<std::size_t>(fast + s_peer0) *
                                mask_cells),
                    "sp2 idx expand peer cells");
              }
              CaptureDflyBatchSelections(*current_, il, T, fast, b_mask_cells_,
                                         mask_cells, true);
              if (!Hy4FileExists("/tmp/hy4-no-sel-overlap")) {
                run_mla_slice(fast + s_peer0, s_peer_rows, true);
              } else {
                run_mla_slice(0u, T, true);
              }
            } else {
              idx_alloc_ms += EnsureIndexerScores(
                  static_cast<std::size_t>(sparse) *
                  ((st.pool_count + 7u) & ~7u) * sizeof(float));
              DenseMatmulN(
                  l.indexer_attn_q_b, nullptr,
                  b_idx_iq_ +
                      static_cast<std::size_t>(fast) * idx_heads * idx_width,
                  idx_heads * idx_width, sparse, config_.q_lora_rank, nullptr,
                  static_cast<const __half*>(b_qr_norm_f16_) +
                      static_cast<std::size_t>(fast) * config_.q_lora_rank);
              RopeTailTokens(
                  *current_,
                  b_idx_iq_ +
                      static_cast<std::size_t>(fast) * idx_heads * idx_width,
                  sparse, idx_heads, idx_width, rot, start_pos + fast, theta,
                  "sp2 idx q rope small");
              if (use_f16pool) {
                CheckKernel(
                    hy4_indexer_select_batch_f16pool(
                        b_idx_iq_ + static_cast<std::size_t>(fast) * idx_heads *
                                        idx_width,
                        b_idx_weights_ +
                            static_cast<std::size_t>(fast) * idx_heads,
                        st.pool, st.pool_f16, st.pool_norm, b_idx_pool_counts_,
                        sparse, st.pool_count, idx_heads, idx_width, idx_wscale,
                        max_pools, config_.indexer_top_k, kpool,
                        start_pos + fast, mask_cells, b_idx_scores_batch_,
                        b_idx_selected_batch_,
                        b_mask_cells_ +
                            static_cast<std::size_t>(fast) * mask_cells),
                    "sp2 idx select full");
              } else {
                CheckKernel(
                    hy4_indexer_select_batch(
                        b_idx_iq_ + static_cast<std::size_t>(fast) * idx_heads *
                                        idx_width,
                        b_idx_weights_ +
                            static_cast<std::size_t>(fast) * idx_heads,
                        st.pool, b_idx_pool_counts_, sparse, st.pool_count,
                        idx_heads, idx_width, idx_wscale, max_pools,
                        config_.indexer_top_k, kpool, start_pos + fast,
                        mask_cells, b_idx_scores_batch_, b_idx_selected_batch_,
                        b_mask_cells_ +
                            static_cast<std::size_t>(fast) * mask_cells),
                    "sp2 idx select f32");
              }
              if (prefill_timing) {
                Check(hipEventRecord(idx_ev[2]), "sp2 idx ev 2");
              }
              CaptureDflyBatchSelections(*current_, il, T, fast, b_mask_cells_,
                                         mask_cells, true);
              maybe_enqueue_npu_peer();
              CheckKernel(
                  hy4_mla_prefill_f16_out_half(
                      b_q_abs_half_, current_->kv_cache[il], context_, 0,
                      static_cast<std::int32_t>(start_pos), 0, b_mask_cells_,
                      mask_cells, l.attn_sinks.as<float>(), mla_scale,
                      b_attn_heads_, T, l.heads, kv_width,
                      config_.kv_lora_rank),
                  "sp2 mla prefill out_half small");
            }
          } else {
            if (prefill_timing) {
              Check(hipEventRecord(idx_ev[2]), "sp2 idx ev 2");
            }
            current_->dfly_tap_rows = 0;
            maybe_enqueue_npu_peer();
            CheckKernel(
                hy4_mla_prefill_f16_out_half(
                    b_q_abs_half_, current_->kv_cache[il], context_, 0,
                    static_cast<std::int32_t>(start_pos), 0, nullptr,
                    mask_cells, l.attn_sinks.as<float>(), mla_scale,
                    b_attn_heads_, T, l.heads, kv_width, config_.kv_lora_rank),
                "sp2 mla prefill dense fast");
          }
          if (prefill_timing) {
            Check(hipEventRecord(idx_ev[3]), "sp2 idx ev 3");
            indexer_events.push_back(
                {idx_ev[0], idx_ev[1], idx_ev[2], idx_ev[3]});
          }
        } else if (l.is_swa) {
          const std::uint32_t swa_t0 = (T / 2u) & ~15u;
          const bool swa_2half =
              !NoStep12() && !Hy4FileExists("/tmp/hy4-no-step12-swa-split") &&
              T >= 1536u && swa_t0 >= 512u && (T - swa_t0) >= 512u &&
              !npu_peer_enqueued &&
              npu_chunk_.WillOffload(il, /*is_peer=*/true, peer_rows);
          if (swa_2half) {
            CheckKernel(
                hy4_mla_prefill_f16_out_half(
                    b_q_abs_half_, current_->kv_cache[il], cache_rows, 0,
                    static_cast<std::int32_t>(start_pos), config_.sliding_window,
                    nullptr, 0, l.attn_sinks.as<float>(), mla_scale,
                    b_attn_heads_, swa_t0, l.heads, kv_width,
                    config_.kv_lora_rank),
                "sp2 swa prefill out_half s0");
            maybe_enqueue_npu_peer();
            CheckKernel(
                hy4_mla_prefill_f16_out_half(
                    static_cast<const __half*>(b_q_abs_half_) +
                        static_cast<std::size_t>(swa_t0) * l.heads * kv_width,
                    current_->kv_cache[il], cache_rows, 0,
                    static_cast<std::int32_t>(start_pos + swa_t0),
                    config_.sliding_window, nullptr, 0,
                    l.attn_sinks.as<float>(), mla_scale,
                    reinterpret_cast<__half*>(b_attn_heads_) +
                        static_cast<std::size_t>(swa_t0) * l.heads *
                            config_.kv_lora_rank,
                    T - swa_t0, l.heads, kv_width, config_.kv_lora_rank),
                "sp2 swa prefill out_half s1");
          } else {
            maybe_enqueue_npu_peer();
            CheckKernel(
                hy4_mla_prefill_f16_out_half(
                    b_q_abs_half_, current_->kv_cache[il], cache_rows, 0,
                    static_cast<std::int32_t>(start_pos), config_.sliding_window,
                    nullptr, 0, l.attn_sinks.as<float>(), mla_scale,
                    b_attn_heads_, T, l.heads, kv_width, config_.kv_lora_rank),
                "sp2 swa prefill out_half");
          }
        } else {
          maybe_enqueue_npu_peer();
          CheckKernel(
              hy4_mla_prefill_f16_out_half(
                  b_q_abs_half_, current_->kv_cache[il], cache_rows, 0,
                  static_cast<std::int32_t>(start_pos), 0, nullptr, 0,
                  l.attn_sinks.as<float>(), mla_scale, b_attn_heads_, T,
                  l.heads, kv_width, config_.kv_lora_rank),
              "sp2 dense prefill out_half");
        }
        finish_q_norm();
        if (prefill_timing) {
          Check(hipEventRecord(pf_ev[3]), "sp2 pf ev 3");
        }

        std::uint32_t partial_moe_prep = 0u;
        const auto run_moe_prep_slice = [&](std::uint32_t r0,
                                            std::uint32_t rcnt) {
          if (rcnt == 0u) return;
          const DeviceTensor router_eff = MaybeMirrorF32AsQ8(
              RouterFor(l, T), config_.num_experts, T, hidden);
          const std::size_t abs_r0 = static_cast<std::size_t>(own_row0) + r0;
          const __half* norm_sub =
              own_norm_f16 + static_cast<std::size_t>(r0) * hidden;
          float* rlogits_sub =
              b_router_logits_ + abs_r0 * config_.num_experts;
          float* rin_sub = b_routed_in_ + abs_r0 * latent;
          std::int32_t* sel_sub = b_selected_ + abs_r0 * used;
          float* rw_sub = b_router_weights_ + abs_r0 * used;
          __half* xh_sub = moe_x_half_ + abs_r0 * latent;
          DenseMatmulN(router_eff, nullptr, rlogits_sub, config_.num_experts,
                       rcnt, hidden, nullptr, norm_sub);
          DenseMatmulN(l.routed_down, nullptr, rin_sub, latent, rcnt, hidden,
                       nullptr, norm_sub);
          CheckKernel(
              hy4_router_topk(
                  rlogits_sub,
                  l.router_bias.empty() ? nullptr : l.router_bias.as<float>(),
                  rcnt, config_.num_experts, used, config_.expert_weights_scale,
                  sel_sub, rw_sub),
              "sp2 router topk");
          qrocm::NarrowActivations(rin_sub, xh_sub, false,
                                   static_cast<std::size_t>(rcnt) * latent,
                                   nullptr);
        };

        // Step 7: Peer-first wv_b + attn_gate + wo -> q_attn (12.58 MiB FP16
        // RS) overlapped with ALL THREE of own wv_b + attn_gate + wo (~8.9 ms
        // WMMA compute completely hiding ~6.2 ms wire) -> 1-launch fused HC!
        const bool did_full_wv_gate =
            (std::getenv("HY4_SP2_FULL_WV") != nullptr ||
             Hy4FileExists("/tmp/hy4-sp2-full-wv") ||
             Hy4FileExists("/tmp/hy4-no-peer-first-out") ||
             Hy4FileExists("/tmp/hy4-sp2-wo-2slice")) &&
            sp2_full_wv && up16_enabled_ && T >= 256u && T0 >= 256u &&
            (layer_v_dim % 256u) == 0u && (hidden % 256u) == 0u &&
            l.attn_gate.type == GgmlType::kQ8_0 &&
            l.wo.type == GgmlType::kQ8_0 &&
            !Hy4FileExists("/tmp/hy4-no-fused-attn-gate") &&
            !Hy4FileExists("/tmp/hy4-no-wv-f16") && sp2_f16_rs && attn_ar_f16 &&
            hy4_apply_wv_f16_in_half(b_attn_heads_, l.wv_b.data, T, l.heads,
                                     config_.kv_lora_rank, v_head, b_attn_proj_,
                                     nullptr) != 0;
        if (did_full_wv_gate) {
          auto* npu_peer_job =
              npu_chunk_.FindJob(il, peer_norm_f16, peer_rows);
          auto* npu_own_job = npu_chunk_.FindJob(il, own_norm_f16, own_rows);
          if (npu_peer_job == nullptr && npu_own_job == nullptr) {
            gufo::hip::LaunchBatchedQuantGEMMAttnGateFp16InHalf(
                l.attn_gate.type, l.attn_gate.data, b_norm_f16_, b_attn_proj_,
                b_attn_gate_, T, layer_v_dim, hidden, nullptr);
          } else {
            const auto run_half_gate = [&](Hy4NpuOffload::PendingJob* job,
                                           std::uint32_t row0,
                                           std::uint32_t rows) {
              const __half* x_ptr = static_cast<const __half*>(b_norm_f16_) +
                                    static_cast<std::size_t>(row0) * hidden;
              const __half* proj_ptr =
                  reinterpret_cast<const __half*>(b_attn_proj_) +
                  static_cast<std::size_t>(row0) * layer_v_dim;
              __half* gate_ptr = reinterpret_cast<__half*>(b_attn_gate_) +
                                 static_cast<std::size_t>(row0) * layer_v_dim;
              std::uint32_t done_rows = 0u;
              if (job != nullptr) {
                (void)npu_chunk_.offload->FinishAttnGate(
                    job, proj_ptr, /*proj_is_half=*/true, gate_ptr, &done_rows,
                    nullptr);
              }
              if (done_rows < rows) {
                gufo::hip::LaunchBatchedQuantGEMMAttnGateFp16InHalf(
                    l.attn_gate.type, l.attn_gate.data,
                    x_ptr + static_cast<std::size_t>(done_rows) * hidden,
                    proj_ptr +
                        static_cast<std::size_t>(done_rows) * layer_v_dim,
                    gate_ptr +
                        static_cast<std::size_t>(done_rows) * layer_v_dim,
                    rows - done_rows, layer_v_dim, hidden, nullptr);
              }
            };
            run_half_gate(npu_peer_job, peer_row0, peer_rows);
            run_half_gate(npu_own_job, own_row0, own_rows);
          }
          const __half* gate_all_f16 =
              reinterpret_cast<const __half*>(b_attn_gate_);
          const std::uint32_t w0 =
              (Hy4FileExists("/tmp/hy4-sp2-wo-2slice") && T0 >= 512u)
                  ? (((T0 / 2u) + 127u) & ~127u)
                  : T0;
          if (w0 > 0u && w0 < T0) {
            const std::uint32_t w1 = T0 - w0;
            const std::uint32_t p_s0 = std::min(w0, peer_rows);
            const std::uint32_t p_s1 =
                peer_rows > w0 ? (peer_rows - w0) : 0u;
            const std::uint32_t o_s0 = std::min(w0, own_rows);
            const std::uint32_t o_s1 =
                own_rows > w0 ? (own_rows - w0) : 0u;

            if (p_s0 > 0u) {
              gufo::hip::LaunchBatchedQuantGEMMFp16(
                  l.wo.type, l.wo.data,
                  gate_all_f16 + static_cast<std::size_t>(peer_row0) * layer_v_dim,
                  b_attn_out_ + peer_h_off, p_s0, hidden, layer_v_dim, nullptr);
            }
            Communicator::QueuedPartial q_attn0{};
            std::array<hipEvent_t, 4> prof_attn0{};
            prof_attn0.fill(nullptr);
            sp2_start_f16(b_attn_out_ + peer_h_off, p_s0 * hidden, w0 * hidden,
                          &q_attn0, prof_attn0.data());

            if (p_s1 > 0u) {
              gufo::hip::LaunchBatchedQuantGEMMFp16(
                  l.wo.type, l.wo.data,
                  gate_all_f16 +
                      static_cast<std::size_t>(peer_row0 + w0) * layer_v_dim,
                  b_attn_out_ +
                      static_cast<std::size_t>(peer_row0 + w0) * hidden,
                  p_s1, hidden, layer_v_dim, nullptr);
            }
            if (o_s0 > 0u) {
              gufo::hip::LaunchBatchedQuantGEMMFp16(
                  l.wo.type, l.wo.data,
                  gate_all_f16 + static_cast<std::size_t>(own_row0) * layer_v_dim,
                  b_attn_out_ + own_h_off, o_s0, hidden, layer_v_dim, nullptr);
            }

            sp2_wait(q_attn0, prof_attn0.data());
            if (o_s0 > 0u) {
              CheckKernel(hy4_sp2_finish_rs(b_attn_out_ + own_h_off,
                                            q_attn0.peer, o_s0 * hidden, 1),
                          "sp2 attn rs0");
            }
            sp2_close_prof(prof_attn0.data(), kArAttnOut, w0 * hidden);

            Communicator::QueuedPartial q_attn1{};
            std::array<hipEvent_t, 4> prof_attn1{};
            prof_attn1.fill(nullptr);
            sp2_start_f16(
                b_attn_out_ + static_cast<std::size_t>(peer_row0 + w0) * hidden,
                p_s1 * hidden, w1 * hidden, &q_attn1, prof_attn1.data());

            if (o_s1 > 0u) {
              gufo::hip::LaunchBatchedQuantGEMMFp16(
                  l.wo.type, l.wo.data,
                  gate_all_f16 +
                      static_cast<std::size_t>(own_row0 + w0) * layer_v_dim,
                  b_attn_out_ +
                      static_cast<std::size_t>(own_row0 + w0) * hidden,
                  o_s1, hidden, layer_v_dim, nullptr);
            }

            sp2_wait(q_attn1, prof_attn1.data());
            if (o_s1 > 0u) {
              CheckKernel(
                  hy4_sp2_finish_rs(
                      b_attn_out_ +
                          static_cast<std::size_t>(own_row0 + w0) * hidden,
                      q_attn1.peer, o_s1 * hidden, 1),
                  "sp2 attn rs1");
            }
            sp2_close_prof(prof_attn1.data(), kArAttnOut, w1 * hidden);

            CheckKernel(
                hy4_hc_step_fused_f16(
                    b_hc_state_ + own_hc_off, b_attn_out_ + own_h_off, nullptr,
                    0, l.attn_post_norm.as<float>(), b_hc_post_ + own_pre_off,
                    l.hc_ffn_fn.as<float>(), l.hc_ffn_scale.as<float>(),
                    l.hc_ffn_base.as<float>(), l.ffn_norm.as<float>(),
                    b_hc_state_ + own_hc_off, nullptr, b_hc_post_ + own_pre_off,
                    /*out_norm_f32=*/nullptr, own_norm_f16, hc, hidden,
                    own_rows, config_.rms_eps, config_.hc_magnitude,
                    config_.hc_eps),
                "sp2 hc post attn fused 2slice");
          } else {
            gufo::hip::LaunchBatchedQuantGEMMFp16(
                l.wo.type, l.wo.data,
                gate_all_f16 + static_cast<std::size_t>(peer_row0) * layer_v_dim,
                b_attn_out_ + peer_h_off, peer_rows, hidden, layer_v_dim,
                nullptr);
            Communicator::QueuedPartial q_attn{};
            std::array<hipEvent_t, 4> prof_attn{};
            prof_attn.fill(nullptr);
            sp2_start_f16(b_attn_out_ + peer_h_off, peer_rows * hidden,
                          T0 * hidden, &q_attn, prof_attn.data());
            gufo::hip::LaunchBatchedQuantGEMMFp16(
                l.wo.type, l.wo.data,
                gate_all_f16 + static_cast<std::size_t>(own_row0) * layer_v_dim,
                b_attn_out_ + own_h_off, own_rows, hidden, layer_v_dim,
                nullptr);
            sp2_wait(q_attn, prof_attn.data());
            CheckKernel(
                hy4_hc_step_fused_f16(
                    b_hc_state_ + own_hc_off, b_attn_out_ + own_h_off,
                    q_attn.peer, 1, l.attn_post_norm.as<float>(),
                    b_hc_post_ + own_pre_off, l.hc_ffn_fn.as<float>(),
                    l.hc_ffn_scale.as<float>(), l.hc_ffn_base.as<float>(),
                    l.ffn_norm.as<float>(), b_hc_state_ + own_hc_off, nullptr,
                    b_hc_post_ + own_pre_off, /*out_norm_f32=*/nullptr,
                    own_norm_f16, hc, hidden, own_rows, config_.rms_eps,
                    config_.hc_magnitude, config_.hc_eps),
                "sp2 hc post attn fused 1slice");
            sp2_close_prof(prof_attn.data(), kArAttnOut, T0 * hidden);
          }
        } else {
          const std::size_t own_v_off =
              static_cast<std::size_t>(own_row0) * layer_v_dim;
          const std::size_t peer_v_off =
              static_cast<std::size_t>(peer_row0) * layer_v_dim;
          const std::size_t own_heads_off =
              static_cast<std::size_t>(own_row0) * l.heads *
              config_.kv_lora_rank;
          const std::size_t peer_heads_off =
              static_cast<std::size_t>(peer_row0) * l.heads *
              config_.kv_lora_rank;

          const std::uint32_t mla_w0 = ((T0 / 2u) + 127u) & ~127u;
          const bool mla_2slice =
              !NoStep12() && !Hy4FileExists("/tmp/hy4-no-step12-mla2s") &&
              !l.is_swa && T0 >= 1536u && mla_w0 > 0u && mla_w0 < T0 &&
              peer_rows >= 128u && own_rows >= 128u && sp2_f16_rs &&
              attn_ar_f16 && up16_enabled_ && (layer_v_dim % 256u) == 0u &&
              (hidden % 256u) == 0u && l.attn_gate.type == GgmlType::kQ8_0 &&
              l.wo.type == GgmlType::kQ8_0 &&
              !Hy4FileExists("/tmp/hy4-no-fused-attn-gate");
          if (mla_2slice) {
            const std::uint32_t mla_w1 = T0 - mla_w0;
            const std::uint32_t p_s0 = std::min(mla_w0, peer_rows);
            const std::uint32_t p_s1 =
                peer_rows > mla_w0 ? (peer_rows - mla_w0) : 0u;
            const std::uint32_t o_s0 = std::min(mla_w0, own_rows);
            const std::uint32_t o_s1 =
                own_rows > mla_w0 ? (own_rows - mla_w0) : 0u;

            (void)ProjectAttnGateOnly(l, peer_rows, peer_v_off, peer_heads_off,
                                      hidden, layer_v_dim, v_head,
                                      peer_norm_f16, /*allow_wv_f16=*/true,
                                      /*heads_is_half=*/true);
            const __half* peer_gate_f16 =
                reinterpret_cast<const __half*>(b_attn_gate_ + peer_v_off);
            const __half* own_gate_f16 =
                reinterpret_cast<const __half*>(b_attn_gate_ + own_v_off);
            if (p_s0 > 0u) {
              RunAttnWoRows(l, p_s0, peer_gate_f16, b_attn_out_ + peer_h_off,
                            layer_v_dim, hidden, 1);
            }

            Communicator::QueuedPartial q_attn0{};
            std::array<hipEvent_t, 4> prof_attn0{};
            prof_attn0.fill(nullptr);
            sp2_start_f16(b_attn_out_ + peer_h_off, p_s0 * hidden,
                          mla_w0 * hidden, &q_attn0, prof_attn0.data());

            if (p_s1 > 0u) {
              RunAttnWoRows(
                  l, p_s1,
                  peer_gate_f16 +
                      static_cast<std::size_t>(mla_w0) * layer_v_dim,
                  b_attn_out_ +
                      static_cast<std::size_t>(peer_row0 + mla_w0) * hidden,
                  layer_v_dim, hidden, -1);
            }
            (void)ProjectAttnGateOnly(l, own_rows, own_v_off, own_heads_off,
                                      hidden, layer_v_dim, v_head, own_norm_f16,
                                      /*allow_wv_f16=*/true,
                                      /*heads_is_half=*/true);
            if (o_s0 > 0u) {
              RunAttnWoRows(l, o_s0, own_gate_f16, b_attn_out_ + own_h_off,
                            layer_v_dim, hidden, -1);
            }

            sp2_wait(q_attn0, prof_attn0.data());
            if (o_s0 > 0u) {
              CheckKernel(
                  hy4_hc_step_fused_f16(
                      b_hc_state_ + own_hc_off, b_attn_out_ + own_h_off,
                      q_attn0.peer, 1, l.attn_post_norm.as<float>(),
                      b_hc_post_ + own_pre_off, l.hc_ffn_fn.as<float>(),
                      l.hc_ffn_scale.as<float>(), l.hc_ffn_base.as<float>(),
                      l.ffn_norm.as<float>(), b_hc_state_ + own_hc_off, nullptr,
                      b_hc_post_ + own_pre_off, /*out_norm_f32=*/nullptr,
                      own_norm_f16, hc, hidden, o_s0, config_.rms_eps,
                      config_.hc_magnitude, config_.hc_eps),
                  "sp2 hc post attn fused mla s0");
            }
            sp2_close_prof(prof_attn0.data(), kArAttnOut, mla_w0 * hidden);

            Communicator::QueuedPartial q_attn1{};
            std::array<hipEvent_t, 4> prof_attn1{};
            prof_attn1.fill(nullptr);
            sp2_start_f16(
                b_attn_out_ +
                    static_cast<std::size_t>(peer_row0 + mla_w0) * hidden,
                p_s1 * hidden, mla_w1 * hidden, &q_attn1, prof_attn1.data());

            if (o_s1 > 0u) {
              RunAttnWoRows(
                  l, o_s1,
                  own_gate_f16 + static_cast<std::size_t>(mla_w0) * layer_v_dim,
                  b_attn_out_ +
                      static_cast<std::size_t>(own_row0 + mla_w0) * hidden,
                  layer_v_dim, hidden, 0);
            }
            if (!l.dense_ffn && o_s0 > 0u) {
              run_moe_prep_slice(0u, o_s0);
              partial_moe_prep = o_s0;
            }

            sp2_wait(q_attn1, prof_attn1.data());
            if (o_s1 > 0u) {
              const std::size_t s_hc =
                  own_hc_off + static_cast<std::size_t>(o_s0) * hc * hidden;
              const std::size_t s_h =
                  own_h_off + static_cast<std::size_t>(o_s0) * hidden;
              const std::size_t s_pre =
                  own_pre_off + static_cast<std::size_t>(o_s0) * hc;
              CheckKernel(
                  hy4_hc_step_fused_f16(
                      b_hc_state_ + s_hc, b_attn_out_ + s_h, q_attn1.peer, 1,
                      l.attn_post_norm.as<float>(), b_hc_post_ + s_pre,
                      l.hc_ffn_fn.as<float>(), l.hc_ffn_scale.as<float>(),
                      l.hc_ffn_base.as<float>(), l.ffn_norm.as<float>(),
                      b_hc_state_ + s_hc, nullptr, b_hc_post_ + s_pre,
                      /*out_norm_f32=*/nullptr,
                      own_norm_f16 + static_cast<std::size_t>(o_s0) * hidden,
                      hc, hidden, o_s1, config_.rms_eps, config_.hc_magnitude,
                      config_.hc_eps),
                  "sp2 hc post attn fused mla s1");
            }
            sp2_close_prof(prof_attn1.data(), kArAttnOut, mla_w1 * hidden);
          } else {
            ProjectAttnOutRows(l, peer_rows, peer_h_off, peer_v_off,
                               peer_heads_off, hidden, layer_v_dim, v_head,
                               nullptr, nullptr, peer_norm_f16,
                               /*allow_wv_f16=*/true, /*heads_is_half=*/true,
                               /*npu_wo_slot=*/1);

            Communicator::QueuedPartial q_attn{};
            std::array<hipEvent_t, 4> prof_attn{};
            prof_attn.fill(nullptr);
            int attn_peer_mode = 2;
            if (sp2_f16_rs && attn_ar_f16) {
              sp2_start_f16(b_attn_out_ + peer_h_off, peer_rows * hidden,
                            T0 * hidden, &q_attn, prof_attn.data());
              attn_peer_mode = 1;
            } else {
              sp2_start_bytes(
                  b_attn_out_ + peer_h_off,
                  static_cast<std::size_t>(peer_rows) * hidden * sizeof(float),
                  static_cast<std::size_t>(T0) * hidden * sizeof(float), &q_attn,
                  prof_attn.data());
              attn_peer_mode = attn_ar_f16 ? (rank_ == 0u ? 4 : 3) : 2;
            }

            ProjectAttnOutRows(l, own_rows, own_h_off, own_v_off, own_heads_off,
                               hidden, layer_v_dim, v_head, nullptr, nullptr,
                               own_norm_f16, /*allow_wv_f16=*/true,
                               /*heads_is_half=*/true, /*npu_wo_slot=*/0);

            sp2_wait(q_attn, prof_attn.data());
            CheckKernel(
                hy4_hc_step_fused_f16(
                    b_hc_state_ + own_hc_off, b_attn_out_ + own_h_off,
                    q_attn.peer, attn_peer_mode, l.attn_post_norm.as<float>(),
                    b_hc_post_ + own_pre_off, l.hc_ffn_fn.as<float>(),
                    l.hc_ffn_scale.as<float>(), l.hc_ffn_base.as<float>(),
                    l.ffn_norm.as<float>(), b_hc_state_ + own_hc_off, nullptr,
                    b_hc_post_ + own_pre_off, /*out_norm_f32=*/nullptr,
                    own_norm_f16, hc, hidden, own_rows, config_.rms_eps,
                    config_.hc_magnitude, config_.hc_eps),
                "sp2 hc post attn fused");
            sp2_close_prof(prof_attn.data(), kArAttnOut, T0 * hidden);
          }
        }

        if (prefill_timing) {
          Check(hipDeviceSynchronize(), "sp2 attn sync");
          Check(hipEventRecord(pf_ev[4]), "sp2 pf ev 4");
          pf_attn_ms += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - pf_attn0)
                            .count();
        }

        // Step 8: Sequence-parallel Dense FFN / MoE Router + Shared + RoutedUp
        // with full-T TP2 64-slot Coalesced Experts + Async Cross-Layer Engram!
        const auto pf_ffn0 = std::chrono::steady_clock::now();
        if (prefill_timing) {
          Check(hipEventRecord(pf_ev[5]), "sp2 pf ev 5");
        }
        float* ffn_post_src = b_ffn_out_ + own_h_off;
        const bool next_has_engram =
            (il + 1u < run_layers_) && layers_[il + 1u].engram_index >= 0 &&
            std::getenv("HY4_NO_ENGRAM") == nullptr;
        std::uint32_t partial_post_ffn_hc = 0u;
        const auto run_post_ffn_hc = [&](const float* post_base,
                                         std::uint32_t sub_off,
                                         std::uint32_t sub_rows) {
          if (sub_rows == 0u) return;
          const std::size_t s_hc =
              own_hc_off + static_cast<std::size_t>(sub_off) * hc * hidden;
          const std::size_t s_pre =
              own_pre_off + static_cast<std::size_t>(sub_off) * hc;
          const std::size_t s_h = static_cast<std::size_t>(sub_off) * hidden;
          if (il + 1u < run_layers_ && !next_has_engram) {
            const DeviceLayer& nl = layers_[il + 1u];
            const bool nl_has_idx =
                nl.owns_indexer && std::getenv("HY4_NO_INDEXER") == nullptr;
            CheckKernel(
                hy4_hc_step_fused_f16(
                    b_hc_state_ + s_hc, post_base + s_h, nullptr, 0,
                    l.ffn_post_norm.as<float>(), b_hc_post_ + s_pre,
                    nl.hc_attn_fn.as<float>(), nl.hc_attn_scale.as<float>(),
                    nl.hc_attn_base.as<float>(), nl.attn_norm.as<float>(),
                    b_hc_state_ + s_hc, nullptr, b_hc_post_ + s_pre,
                    nl_has_idx ? (b_norm_ + own_h_off + s_h) : nullptr,
                    own_norm_f16 + s_h, hc, hidden, sub_rows, config_.rms_eps,
                    config_.hc_magnitude, config_.hc_eps),
                "sp2 hc post ffn + next attn fused");
          } else {
            CheckKernel(
                hy4_hc_step_fused_f16(
                    b_hc_state_ + s_hc, post_base + s_h, nullptr, 0,
                    l.ffn_post_norm.as<float>(), b_hc_post_ + s_pre, nullptr,
                    nullptr, nullptr, nullptr, b_hc_state_ + s_hc, nullptr,
                    nullptr, nullptr, nullptr, hc, hidden, sub_rows,
                    config_.rms_eps, config_.hc_magnitude, config_.hc_eps),
                "sp2 hc post ffn fused");
          }
        };

        if (l.dense_ffn) {
          const auto run_dense_bg_eng_step = [&](std::uint32_t slice_cap,
                                                 auto&& compute_fn) {
            const bool step_bg = sp2_eng.active && sp2_eng.off < T0;
            std::uint32_t bg_off = 0u, bg_w = 0u, bg_own = 0u, bg_peer = 0u;
            int bg_mode = 2;
            Communicator::QueuedPartial q_bg_eng{};
            std::array<hipEvent_t, 4> prof_bg_eng{};
            prof_bg_eng.fill(nullptr);
            if (step_bg) {
              bg_off = sp2_eng.off;
              bg_w = std::min(slice_cap, T0 - bg_off);
              sp2_eng.off += bg_w;
              bg_own =
                  bg_off < own_rows ? std::min(bg_w, own_rows - bg_off) : 0u;
              bg_peer =
                  bg_off < peer_rows ? std::min(bg_w, peer_rows - bg_off) : 0u;
              const bool eng_f16 = UseArF16(
                  kArEngram,
                  static_cast<std::uint32_t>(std::min<std::size_t>(
                      static_cast<std::size_t>(bg_w) * eng_out_w,
                      std::size_t(1) << 20)));
              const DeviceLayer& tl = layers_[sp2_eng.target_il];
              if (bg_peer > 0u) {
                DenseMatmulN(
                    tl.engram_kv,
                    b_engram_rows_ +
                        static_cast<std::size_t>(peer_row0 + bg_off) * eng_in_w,
                    b_engram_kv_ +
                        static_cast<std::size_t>(peer_row0 + bg_off) *
                            eng_out_w,
                    eng_out_w, bg_peer, eng_in_w);
              }
              float* peer_src =
                  b_engram_kv_ +
                  static_cast<std::size_t>(peer_row0 + bg_off) * eng_out_w;
              if (sp2_f16_rs && eng_f16) {
                sp2_start_f16(peer_src, bg_peer * eng_out_w, bg_w * eng_out_w,
                              &q_bg_eng, prof_bg_eng.data());
                bg_mode = 1;
              } else {
                sp2_start_bytes(
                    peer_src,
                    static_cast<std::size_t>(bg_peer) * eng_out_w *
                        sizeof(float),
                    static_cast<std::size_t>(bg_w) * eng_out_w * sizeof(float),
                    &q_bg_eng, prof_bg_eng.data());
                bg_mode = eng_f16 ? (rank_ == 0u ? 4 : 3) : 2;
              }
            }
            compute_fn();
            if (step_bg) {
              const DeviceLayer& tl = layers_[sp2_eng.target_il];
              if (bg_own > 0u) {
                DenseMatmulN(
                    tl.engram_kv,
                    b_engram_rows_ +
                        static_cast<std::size_t>(own_row0 + bg_off) * eng_in_w,
                    b_engram_kv_ +
                        static_cast<std::size_t>(own_row0 + bg_off) * eng_out_w,
                    eng_out_w, bg_own, eng_in_w);
              }
              sp2_wait(q_bg_eng, prof_bg_eng.data());
              if (bg_own > 0u) {
                CheckKernel(
                    hy4_sp2_finish_rs(
                        b_engram_kv_ +
                            static_cast<std::size_t>(own_row0 + bg_off) *
                                eng_out_w,
                        q_bg_eng.peer, bg_own * eng_out_w, bg_mode),
                    "sp2 bg dense engram rs");
              }
              sp2_close_prof(prof_bg_eng.data(), kArEngram, bg_w * eng_out_w);
            }
          };

          float* d_mid =
              b_dense_mid_ +
              static_cast<std::size_t>(own_row0) * config_.dense_ff;
          bool did_dual_dense = false;
          const bool dense_eng_in_rs =
              sp2_eng_in_mode && sp2_eng.active &&
              sp2_eng.phase == Sp2EngState::Phase::kNeedInputRs;
          Communicator::QueuedPartial q_dense_eng_in{};
          std::array<hipEvent_t, 4> prof_dense_eng_in{};
          prof_dense_eng_in.fill(nullptr);
          int dense_eng_in_mode = 2;
          if (dense_eng_in_rs) {
            sp2_eng_in_start_rs(&q_dense_eng_in, prof_dense_eng_in.data(),
                                &dense_eng_in_mode);
          }
          const auto run_dense_gate_up = [&]() {
            if (!Hy4FileExists("/tmp/hy4-no-dual-swiglu") &&
                gufo::hip::TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
                    l.dense_gate.type, l.dense_up.type, l.dense_gate.data,
                    l.dense_up.data, own_norm_f16, d_mid, own_rows,
                    config_.dense_ff, hidden, nullptr)) {
              did_dual_dense = true;
            } else {
              DenseMatmulN(l.dense_gate, nullptr, b_dense_gate_,
                           config_.dense_ff, own_rows, hidden, nullptr,
                           own_norm_f16);
              DenseMatmulN(l.dense_up, nullptr, b_dense_up_, config_.dense_ff,
                           own_rows, hidden, nullptr, own_norm_f16);
              CheckKernel(
                  hy4_swiglu_clamp(b_dense_gate_, b_dense_up_, d_mid,
                                   own_rows * config_.dense_ff,
                                   std::numeric_limits<float>::infinity()),
                  "sp2 dense swiglu");
            }
          };
          if (sp2_eng_in_mode) {
            run_dense_gate_up();
            if (dense_eng_in_rs) {
              sp2_eng_in_finish_rs(q_dense_eng_in, prof_dense_eng_in.data(),
                                   dense_eng_in_mode);
              sp2_eng_in_enqueue_npu();
            }
          } else {
            run_dense_bg_eng_step(eng_dense_slice, run_dense_gate_up);
          }
          const auto run_dense_down = [&]() {
            if (did_dual_dense) {
              gufo::hip::LaunchBatchedQuantGEMMFp16(
                  l.dense_down.type, l.dense_down.data, d_mid, ffn_post_src,
                  own_rows, hidden, config_.dense_ff, nullptr);
            } else {
              DenseMatmulN(l.dense_down, d_mid, ffn_post_src, hidden, own_rows,
                           config_.dense_ff);
            }
          };
          if (!sp2_eng_in_mode && sp2_eng_f16_wide && sp2_eng.active &&
              sp2_eng.off < T0) {
            run_dense_bg_eng_step(eng_dense_slice, run_dense_down);
          } else {
            run_dense_down();
          }
        } else {
          if (sp2_eng_in_mode && sp2_eng.active &&
              sp2_eng.phase == Sp2EngState::Phase::kNeedKvGemm) {
            sp2_eng_in_enqueue_npu();
          }
          std::int32_t* own_sel =
              b_selected_ + static_cast<std::size_t>(own_row0) * used;
          float* own_rw =
              b_router_weights_ + static_cast<std::size_t>(own_row0) * used;
          __half* own_xh =
              moe_x_half_ + static_cast<std::size_t>(own_row0) * latent;

          if (partial_moe_prep < own_rows) {
            run_moe_prep_slice(partial_moe_prep, own_rows - partial_moe_prep);
          }
          CheckKernel(hy4_sp2_pack_moe(own_xh, own_sel, own_rw, sp2_pack_buf_,
                                       own_rows, T0, latent, used),
                      "sp2 pack moe");

          Communicator::QueuedPartial q_moe_in{};
          std::array<hipEvent_t, 4> prof_moe_in{};
          prof_moe_in.fill(nullptr);
          sp2_start_bytes(sp2_pack_buf_, moe_pack_bytes, moe_pack_bytes,
                          &q_moe_in, prof_moe_in.data());

          // Overlap BOTH gate_shexp + up_shexp AND down_shexp (~1.6 ms total)
          // under q_moe_in (~2.2 ms RDMA), freeing q_lat to overlap wsum +
          // bg_engram + 2-slice routed_up!
          float* sh_mid =
              b_shared_mid_ +
              static_cast<std::size_t>(own_row0) * config_.expert_ff;
          float* sh_out = b_shared_out_ + own_h_off;
          const bool dual_shexp =
              !Hy4FileExists("/tmp/hy4-no-dual-swiglu") &&
              gufo::hip::TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
                  l.gate_shexp.type, l.up_shexp.type, l.gate_shexp.data,
                  l.up_shexp.data, own_norm_f16, sh_mid, own_rows,
                  config_.expert_ff, hidden, nullptr);
          if (!dual_shexp) {
            DenseMatmulN(l.gate_shexp, nullptr, b_shared_gate_,
                         config_.expert_ff, own_rows, hidden, nullptr,
                         own_norm_f16);
            DenseMatmulN(l.up_shexp, nullptr, b_shared_up_, config_.expert_ff,
                         own_rows, hidden, nullptr, own_norm_f16);
            CheckKernel(hy4_swiglu_clamp(b_shared_gate_, b_shared_up_, sh_mid,
                                         own_rows * config_.expert_ff,
                                         std::numeric_limits<float>::infinity()),
                        "sp2 shared swiglu");
          }
          if (dual_shexp) {
            gufo::hip::LaunchBatchedQuantGEMMFp16(
                l.down_shexp.type, l.down_shexp.data, sh_mid, sh_out, own_rows,
                hidden, config_.expert_ff, nullptr);
          } else {
            DenseMatmulN(l.down_shexp, sh_mid, sh_out, hidden, own_rows,
                         config_.expert_ff);
          }

          const bool do_bg_eng =
              !sp2_eng_in_mode && sp2_eng.active && sp2_eng.off < T0;
          const bool do_eng_in_rs =
              sp2_eng_in_mode && sp2_eng.active &&
              sp2_eng.phase == Sp2EngState::Phase::kNeedInputRs;
          std::uint32_t bg_off = 0u, bg_w = 0u, bg_own = 0u, bg_peer = 0u;
          bool bg_eng_f16 = false;
          int bg_mode = 2;
          Communicator::QueuedPartial q_bg_eng{};
          std::array<hipEvent_t, 4> prof_bg_eng{};
          prof_bg_eng.fill(nullptr);
          Communicator::QueuedPartial q_eng_in{};
          std::array<hipEvent_t, 4> prof_eng_in{};
          prof_eng_in.fill(nullptr);
          int eng_in_mode = 2;
          if (do_bg_eng) {
            bg_off = sp2_eng.off;
            bg_w = std::min(eng_moe_slice, T0 - bg_off);
            sp2_eng.off += bg_w;
            bg_own = bg_off < own_rows ? std::min(bg_w, own_rows - bg_off) : 0u;
            bg_peer =
                bg_off < peer_rows ? std::min(bg_w, peer_rows - bg_off) : 0u;
            bg_eng_f16 = UseArF16(
                kArEngram,
                static_cast<std::uint32_t>(std::min<std::size_t>(
                    static_cast<std::size_t>(bg_w) * eng_out_w,
                    std::size_t(1) << 20)));
            const DeviceLayer& tl = layers_[sp2_eng.target_il];
            if (bg_peer > 0u) {
              DenseMatmulN(
                  tl.engram_kv,
                  b_engram_rows_ +
                      static_cast<std::size_t>(peer_row0 + bg_off) * eng_in_w,
                  b_engram_kv_ +
                      static_cast<std::size_t>(peer_row0 + bg_off) * eng_out_w,
                  eng_out_w, bg_peer, eng_in_w);
            }
          }

          sp2_wait(q_moe_in, prof_moe_in.data());
          CheckKernel(
              hy4_sp2_unpack_moe(q_moe_in.peer, moe_x_half_, b_selected_,
                                 b_router_weights_, peer_row0, peer_rows, T0,
                                 latent, used),
              "sp2 unpack moe");
          sp2_close_prof(prof_moe_in.data(), kArLatent,
                         static_cast<std::uint32_t>(moe_pack_bytes / 4u));

          // Window B: Fly 1 Cross-Layer Engram RS slice under Full-T Coalesced
          // Experts (~16 ms pure GPU compute)!
          if (do_eng_in_rs) {
            sp2_eng_in_start_rs(&q_eng_in, prof_eng_in.data(), &eng_in_mode);
          } else if (do_bg_eng) {
            float* peer_src =
                b_engram_kv_ +
                static_cast<std::size_t>(peer_row0 + bg_off) * eng_out_w;
            if (sp2_f16_rs && bg_eng_f16) {
              sp2_start_f16(peer_src, bg_peer * eng_out_w, bg_w * eng_out_w,
                            &q_bg_eng, prof_bg_eng.data());
              bg_mode = 1;
            } else {
              sp2_start_bytes(
                  peer_src,
                  static_cast<std::size_t>(bg_peer) * eng_out_w * sizeof(float),
                  static_cast<std::size_t>(bg_w) * eng_out_w * sizeof(float),
                  &q_bg_eng, prof_bg_eng.data());
              bg_mode = bg_eng_f16 ? (rank_ == 0u ? 4 : 3) : 2;
            }
          }

          // Asymmetric Full-T TP2 coalesced experts: 160-slot 1024-thread for
          // Q4_K gate+up + 128-slot or 160-slot 2-WG (vgpr<=192) for Q6_K down!
          const std::size_t slots = static_cast<std::size_t>(T) * used;
          const std::uint32_t gpu_max_tiles_128 = static_cast<std::uint32_t>(
              std::min<std::size_t>(
                  slots, static_cast<std::size_t>(config_.num_experts) +
                             slots / 128u));
          const std::uint32_t gpu_max_tiles_160 = static_cast<std::uint32_t>(
              std::min<std::size_t>(
                  slots, static_cast<std::size_t>(config_.num_experts) +
                             slots / 160u));
          qrocm::ExpertCounts(b_selected_, moe_counts_, T, config_.num_experts,
                              used, nullptr);
          qrocm::RoutedCompact(b_selected_, moe_counts_, moe_pad_bounds_,
                               moe_cursors_, moe_rows_token_, moe_rows_slot_, T,
                               used, config_.num_experts, nullptr);
          const std::uint64_t expert_bytes_gu =
              static_cast<std::uint64_t>(latent / 256u) * 144u * local_ff;
          const std::uint64_t down_block_bytes =
              l.down_exps.type == GgmlType::kQ6_K ? 210u : 144u;
          const std::uint64_t expert_bytes_dn =
              static_cast<std::uint64_t>(local_ff / 256u) * down_block_bytes *
              latent;
          const float clamp =
              il < config_.swiglu_clamp_exp.size()
                  ? config_.swiglu_clamp_exp[il]
                  : 0.0F;
          const bool swap_gu160 =
              !Hy4FileExists("/tmp/hy4-no-moe-gu160-swap");
          const bool gu_wide160 = sp2_moe_wide1024 && swap_gu160;
          const bool dn_wide160 =
              sp2_moe_wide1024 &&
              (!swap_gu160 ||
               (!NoStep12() && !Hy4FileExists("/tmp/hy4-no-moe-dn160")));
          if (gu_wide160) {
            if (hy4_f16_routed_tiles_gpu_sized(moe_counts_, config_.num_experts,
                                               160u, moe_tiles_,
                                               gpu_max_tiles_160,
                                               nullptr) != 0 ||
                hy4_f16_routed_coalesced_wide1024(
                    static_cast<int>(l.gate_exps.type), l.gate_exps.data,
                    l.up_exps.data, expert_bytes_gu, moe_x_half_, used,
                    moe_rows_slot_, moe_pad_bounds_, moe_tiles_,
                    gpu_max_tiles_160, nullptr, clamp > 1e-6F ? clamp : 0.0F,
                    moe_up_half_, local_ff, latent, /*out_half=*/1,
                    nullptr) != 0) {
              throw std::runtime_error("sp2 routed f16 gu 160 failed");
            }
          } else {
            if (hy4_f16_routed_tiles_gpu_sized(moe_counts_, config_.num_experts,
                                               128u, moe_tiles_,
                                               gpu_max_tiles_128,
                                               nullptr) != 0 ||
                hy4_f16_routed_coalesced(
                    static_cast<int>(l.gate_exps.type), l.gate_exps.data,
                    l.up_exps.data, expert_bytes_gu, moe_x_half_, used,
                    moe_rows_slot_, moe_pad_bounds_, moe_tiles_,
                    gpu_max_tiles_128, nullptr, clamp > 1e-6F ? clamp : 0.0F,
                    moe_up_half_, local_ff, latent, /*out_half=*/1,
                    nullptr) != 0) {
              throw std::runtime_error("sp2 routed f16 gu coalesced failed");
            }
          }
          if (dn_wide160) {
            if (!gu_wide160 &&
                hy4_f16_routed_tiles_gpu_sized(moe_counts_, config_.num_experts,
                                               160u, moe_tiles_,
                                               gpu_max_tiles_160,
                                               nullptr) != 0) {
              throw std::runtime_error("sp2 routed f16 dn 160 tiles failed");
            }
            if (hy4_f16_routed_coalesced_wide1024(
                    static_cast<int>(l.down_exps.type), l.down_exps.data,
                    nullptr, expert_bytes_dn, moe_up_half_, 1u, moe_rows_slot_,
                    moe_pad_bounds_, moe_tiles_, gpu_max_tiles_160, nullptr,
                    0.0F, b_expert_down_, latent, local_ff, /*out_half=*/1,
                    nullptr) != 0) {
              throw std::runtime_error("sp2 routed f16 dn 160 failed");
            }
          } else {
            if (gu_wide160 &&
                hy4_f16_routed_tiles_gpu_sized(moe_counts_, config_.num_experts,
                                               128u, moe_tiles_,
                                               gpu_max_tiles_128,
                                               nullptr) != 0) {
              throw std::runtime_error("sp2 routed f16 dn 128 tiles failed");
            }
            if (hy4_f16_routed_coalesced(
                    static_cast<int>(l.down_exps.type), l.down_exps.data,
                    nullptr, expert_bytes_dn, moe_up_half_, 1u, moe_rows_slot_,
                    moe_pad_bounds_, moe_tiles_, gpu_max_tiles_128, nullptr,
                    0.0F, b_expert_down_, latent, local_ff, /*out_half=*/1,
                    nullptr) != 0) {
              throw std::runtime_error("sp2 routed f16 dn 128 failed");
            }
          }

          if (do_eng_in_rs) {
            sp2_eng_in_finish_rs(q_eng_in, prof_eng_in.data(), eng_in_mode);
          }

          const auto run_wsum_slice = [&](std::uint32_t r0,
                                          std::uint32_t rcnt) {
            if (rcnt == 0u) return;
            CheckKernel(
                hy4_moe_weighted_sum_f16(
                    reinterpret_cast<const __half*>(b_expert_down_) +
                        static_cast<std::size_t>(r0) * used * latent,
                    b_router_weights_ + static_cast<std::size_t>(r0) * used,
                    b_moe_latent_ + static_cast<std::size_t>(r0) * latent, rcnt,
                    used, latent),
                "sp2 moe wsum f16 slice");
          };

          const std::uint32_t lat_h0 =
              (T0 >= 1536u && sp2_f16_rs && lat_ar_f16 &&
               !Hy4FileExists("/tmp/hy4-no-sp2-lat-2slice"))
                  ? (((T0 / 2u) + 255u) & ~255u)
                  : T0;
          if (lat_h0 > 0u && lat_h0 < T0) {
            const std::uint32_t lat_h1 = T0 - lat_h0;
            const std::uint32_t p_s0 = std::min(lat_h0, peer_rows);
            const std::uint32_t p_s1 =
                peer_rows > lat_h0 ? (peer_rows - lat_h0) : 0u;
            const std::uint32_t o_s0 = std::min(lat_h0, own_rows);
            const std::uint32_t o_s1 =
                own_rows > lat_h0 ? (own_rows - lat_h0) : 0u;

            // Ensure previous q_bg_eng wire transfer has landed before starting
            // q_lat0 so strictly at most 1 RDMA exchange is ever in flight!
            if (do_bg_eng) {
              sp2_wait(q_bg_eng, prof_bg_eng.data());
            }

            run_wsum_slice(peer_row0, p_s0);
            Communicator::QueuedPartial q_lat0{};
            std::array<hipEvent_t, 4> prof_lat0{};
            prof_lat0.fill(nullptr);
            sp2_start_f16(
                b_moe_latent_ + static_cast<std::size_t>(peer_row0) * latent,
                p_s0 * latent, lat_h0 * latent, &q_lat0, prof_lat0.data());

            // Overlap peer_h1 + own wsum + bg_own engram_kv under q_lat0!
            run_wsum_slice(peer_row0 + lat_h0, p_s1);
            run_wsum_slice(own_row0, own_rows);
            if (do_bg_eng) {
              const DeviceLayer& tl = layers_[sp2_eng.target_il];
              if (bg_own > 0u) {
                DenseMatmulN(
                    tl.engram_kv,
                    b_engram_rows_ +
                        static_cast<std::size_t>(own_row0 + bg_off) * eng_in_w,
                    b_engram_kv_ +
                        static_cast<std::size_t>(own_row0 + bg_off) * eng_out_w,
                    eng_out_w, bg_own, eng_in_w);
                CheckKernel(
                    hy4_sp2_finish_rs(
                        b_engram_kv_ +
                            static_cast<std::size_t>(own_row0 + bg_off) *
                                eng_out_w,
                        q_bg_eng.peer, bg_own * eng_out_w, bg_mode),
                    "sp2 bg moe engram rs 2s");
              }
              sp2_close_prof(prof_bg_eng.data(), kArEngram, bg_w * eng_out_w);
            }

            sp2_wait(q_lat0, prof_lat0.data());
            if (o_s0 > 0u) {
              CheckKernel(
                  hy4_sp2_finish_rs(
                      b_moe_latent_ +
                          static_cast<std::size_t>(own_row0) * latent,
                      q_lat0.peer, o_s0 * latent, 1, dense_x_f16_),
                  "sp2 latent rs0 f16");
            }
            sp2_close_prof(prof_lat0.data(), kArLatent, lat_h0 * latent);

            Communicator::QueuedPartial q_lat1{};
            std::array<hipEvent_t, 4> prof_lat1{};
            prof_lat1.fill(nullptr);
            sp2_start_f16(b_moe_latent_ +
                              static_cast<std::size_t>(peer_row0 + lat_h0) *
                                  latent,
                          p_s1 * latent, lat_h1 * latent, &q_lat1,
                          prof_lat1.data());

            // Overlap routed_up(o_s0) + hc_step_fused_f16(o_s0) (~1.75 ms total
            // compute) under q_lat1 (~1.45 ms RDMA wire)!
            if (o_s0 > 0u) {
              gufo::hip::LaunchBatchedQuantGEMMResidualFp16(
                  l.routed_up.type, l.routed_up.data, dense_x_f16_, sh_out,
                  o_s0, hidden, latent, nullptr);
              if (!Hy4FileExists("/tmp/hy4-no-hc-lat-overlap")) {
                run_post_ffn_hc(sh_out, 0u, o_s0);
                partial_post_ffn_hc = o_s0;
              }
            }

            sp2_wait(q_lat1, prof_lat1.data());
            __half* dx_h1 =
                static_cast<__half*>(dense_x_f16_) +
                static_cast<std::size_t>(o_s0) * latent;
            if (o_s1 > 0u) {
              CheckKernel(
                  hy4_sp2_finish_rs(
                      b_moe_latent_ +
                          static_cast<std::size_t>(own_row0 + lat_h0) * latent,
                      q_lat1.peer, o_s1 * latent, 1, dx_h1),
                  "sp2 latent rs1 f16");
              gufo::hip::LaunchBatchedQuantGEMMResidualFp16(
                  l.routed_up.type, l.routed_up.data, dx_h1,
                  sh_out + static_cast<std::size_t>(o_s0) * hidden, o_s1,
                  hidden, latent, nullptr);
            }
            sp2_close_prof(prof_lat1.data(), kArLatent, lat_h1 * latent);
            ffn_post_src = sh_out;
          } else {
            if (do_bg_eng) {
              sp2_wait(q_bg_eng, prof_bg_eng.data());
            }
            run_wsum_slice(peer_row0, peer_rows);
            Communicator::QueuedPartial q_lat{};
            std::array<hipEvent_t, 4> prof_lat{};
            prof_lat.fill(nullptr);
            float* peer_lat =
                b_moe_latent_ + static_cast<std::size_t>(peer_row0) * latent;
            float* own_lat =
                b_moe_latent_ + static_cast<std::size_t>(own_row0) * latent;
            int lat_peer_mode = 2;
            if (sp2_f16_rs && lat_ar_f16) {
              sp2_start_f16(peer_lat, peer_rows * latent, T0 * latent, &q_lat,
                            prof_lat.data());
              lat_peer_mode = 1;
            } else {
              sp2_start_bytes(
                  peer_lat,
                  static_cast<std::size_t>(peer_rows) * latent * sizeof(float),
                  static_cast<std::size_t>(T0) * latent * sizeof(float), &q_lat,
                  prof_lat.data());
              lat_peer_mode = lat_ar_f16 ? (rank_ == 0u ? 4 : 3) : 2;
            }
            // Overlap own wsum + bg_own engram_kv under q_lat!
            run_wsum_slice(own_row0, own_rows);
            if (do_bg_eng) {
              const DeviceLayer& tl = layers_[sp2_eng.target_il];
              if (bg_own > 0u) {
                DenseMatmulN(
                    tl.engram_kv,
                    b_engram_rows_ +
                        static_cast<std::size_t>(own_row0 + bg_off) * eng_in_w,
                    b_engram_kv_ +
                        static_cast<std::size_t>(own_row0 + bg_off) * eng_out_w,
                    eng_out_w, bg_own, eng_in_w);
                CheckKernel(
                    hy4_sp2_finish_rs(
                        b_engram_kv_ +
                            static_cast<std::size_t>(own_row0 + bg_off) *
                                eng_out_w,
                        q_bg_eng.peer, bg_own * eng_out_w, bg_mode),
                    "sp2 bg moe engram rs 1s");
              }
              sp2_close_prof(prof_bg_eng.data(), kArEngram, bg_w * eng_out_w);
            }

            sp2_wait(q_lat, prof_lat.data());
            CheckKernel(
                hy4_sp2_finish_rs(own_lat, q_lat.peer, own_rows * latent,
                                  lat_peer_mode, dense_x_f16_),
                "sp2 latent rs f16");
            sp2_close_prof(prof_lat.data(), kArLatent, T0 * latent);

            gufo::hip::LaunchBatchedQuantGEMMResidualFp16(
                l.routed_up.type, l.routed_up.data, dense_x_f16_, sh_out,
                own_rows, hidden, latent, nullptr);
            ffn_post_src = sh_out;
          }
          if (sp2_eng_in_mode && sp2_eng.active && il != sp2_eng.start_il &&
              (sp2_eng.phase == Sp2EngState::Phase::kNpuInFlight ||
               sp2_eng.phase == Sp2EngState::Phase::kNeedKvGemm)) {
            sp2_eng_in_finish_kv(layers_[sp2_eng.target_il]);
          }
        }
        if (prefill_timing) {
          Check(hipEventRecord(pf_ev[6]), "sp2 pf ev 6");
        }

        // Step 9: Post-FFN 1-launch fused HC transition (+ next layer's
        // attention input norm when next layer has no Engram)!
        if (partial_post_ffn_hc < own_rows) {
          run_post_ffn_hc(ffn_post_src, partial_post_ffn_hc,
                          own_rows - partial_post_ffn_hc);
        }
        own_attn_norm_ready = (il + 1u < run_layers_ && !next_has_engram);

        if (prefill_timing) {
          Check(hipDeviceSynchronize(), "sp2 ffn sync");
          pf_ffn_ms += std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - pf_ffn0)
                           .count();
          Check(hipEventRecord(pf_ev[7]), "sp2 pf ev 7");
          Check(hipDeviceSynchronize(), "sp2 pf ev sync");
          float ms[7] = {};
          for (int e = 0; e < 7; ++e) {
            Check(hipEventElapsedTime(&ms[e], pf_ev[e], pf_ev[e + 1]),
                  "sp2 pf ev elapsed");
          }
          pf_proj_ms += ms[1];
          pf_core_ms += ms[2];
          pf_out_ms += ms[3];
          pf_experts_ms += ms[5];
          for (auto& ev : pf_ev) Check(hipEventDestroy(ev), "sp2 pf ev free");
        }
      }

      // Broadcast final token's HC state (row T - 1, owned by Rank 1) to Rank 0
      // when OutputHead or HY4_DUMP_LAST needs it.
      if (want_logits || std::getenv("HY4_DUMP_LAST") != nullptr) {
        const std::size_t last_off =
            static_cast<std::size_t>(T - 1u) * hc * hidden;
        const std::size_t last_bytes =
            static_cast<std::size_t>(hc) * hidden * sizeof(float);
        Communicator::QueuedPartial q_last{};
        const float* stage_src =
            (rank_ == 1u) ? (b_hc_state_ + last_off) : b_hc_state_;
        sp2_start_bytes(stage_src, last_bytes, last_bytes, &q_last, nullptr);
        sp2_wait(q_last, nullptr);
        if (rank_ == 0u) {
          Check(hipMemcpyAsync(b_hc_state_ + last_off, q_last.peer, last_bytes,
                               hipMemcpyDeviceToDevice, nullptr),
                "sp2 copy last hc state");
        }
      }
    } else if (use_dual_wave) {
      const std::uint32_t T0 = dw_T0;
      const std::uint32_t T1 = dw_T1;
      EnsureFp16Buf(&b_norm_f16_, &b_norm_f16_cap_,
                    static_cast<std::size_t>(T) * hidden);
      EnsureFp16Buf(&b_qr_norm_f16_, &b_qr_norm_f16_cap_,
                    static_cast<std::size_t>(T) * config_.q_lora_rank);
      EnsureFp16Buf(&dense_x_f16_, &dense_x_f16_cap_,
                    static_cast<std::size_t>(T) * config_.expert_latent);
      for (std::uint32_t il_s = 0; il_s < run_layers_; ++il_s) {
        if (layers_[il_s].owns_indexer) {
          const std::uint32_t est_pools =
              current_->indexers[il_s].pool_count +
              (T + config_.indexer_kpool - 1u) / config_.indexer_kpool + 8u;
          idx_alloc_ms += EnsureIndexerScores(
              static_cast<std::size_t>(std::max(T0, T1)) *
              ((est_pools + 7u) & ~7u) * sizeof(float));
          break;
        }
      }
      if (!NoStep7Proj()) {
        for (std::uint32_t il_r = 0; il_r < run_layers_; ++il_r) {
          if (!layers_[il_r].dense_ffn) {
            (void)MaybeMirrorF32AsQ8(RouterFor(layers_[il_r], T0),
                                     config_.num_experts, T0, hidden);
          }
        }
      }

      const std::size_t hc1_stride = static_cast<std::size_t>(T0) * hc * hidden;
      float* hc_cur[2] = {b_hc_state_, b_hc_state_ + hc1_stride};
      float* hc_nxt[2] = {b_hc_next_, b_hc_next_ + hc1_stride};
      bool half_attn_mixes_ready[2] = {false, false};
      const float mla_scale =
          1.0F / std::sqrt(static_cast<float>(config_.key_length_mla));
      const std::uint32_t latent = config_.expert_latent;
      const std::uint32_t used = config_.experts_used;
      const std::uint32_t local_ff = plan_.experts.ff_count;

      const auto run_engram_sync = [&](std::uint32_t il_e) {
        const DeviceLayer& le = layers_[il_e];
        const auto e0 = std::chrono::steady_clock::now();
        if (eng_async.active && il_e == eng_async.target_il) {
          finish_eng_target(le);
        } else if (le.engram_index >= 0 &&
                   std::getenv("HY4_NO_ENGRAM") == nullptr) {
          AddEngramBatch(le, il_e, tokens, start_pos);
        }
        half_attn_mixes_ready[0] = false;
        half_attn_mixes_ready[1] = false;
        if (prefill_timing) {
          pf_engram_ms += std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - e0)
                              .count();
        }
      };

      const auto run_attn_half = [&](std::uint32_t il_a, int w) {
        const DeviceLayer& la = layers_[il_a];
        const std::uint32_t row0 = (w == 0) ? 0u : T0;
        const std::uint32_t rows = (w == 0) ? T0 : T1;
        const std::uint32_t p0 = start_pos + row0;
        const std::uint32_t rope_p0 = text_rope_pos0 + row0;
        const std::uint32_t l_q_dim = la.heads * config_.key_length_mla;
        const std::uint32_t l_v_dim = la.heads * v_head;
        const std::size_t h_off = static_cast<std::size_t>(row0) * hidden;
        const std::size_t mix_off = static_cast<std::size_t>(row0) * 2u * hc;
        const std::size_t hc_off = static_cast<std::size_t>(row0) * hc;
        void* nf16 = static_cast<__half*>(b_norm_f16_) + h_off;

        if (half_attn_mixes_ready[w]) {
          half_attn_mixes_ready[w] = false;
        } else {
          CheckKernel(hy4_hc_norm_mix(hc_cur[w], la.hc_attn_fn.as<float>(),
                                      b_hc_mixes_ + mix_off, rows, hc * hidden,
                                      2u * hc, config_.rms_eps),
                      "dw hc attn norm mix");
        }
        CheckKernel(hy4_hc_mix_batch(b_hc_mixes_ + mix_off,
                                     la.hc_attn_scale.as<float>(),
                                     la.hc_attn_base.as<float>(), hc, rows,
                                     config_.hc_magnitude, config_.hc_eps,
                                     b_hc_pre_ + hc_off, b_hc_post_ + hc_off),
                    "dw hc attn mix");
        if (!NoStep7Proj()) {
          CheckKernel(
              hy4_hc_reduce_norm_f16(hc_cur[w], b_hc_pre_ + hc_off,
                                     la.attn_norm.as<float>(), b_norm_ + h_off,
                                     nf16, hc, hidden, rows, config_.rms_eps),
              "dw hc attn reduce norm f16");
        } else {
          CheckKernel(hy4_hc_reduce_norm(hc_cur[w], b_hc_pre_ + hc_off,
                                         la.attn_norm.as<float>(),
                                         b_norm_ + h_off, hc, hidden, rows,
                                         config_.rms_eps),
                      "dw hc attn reduce norm");
          gufo::hip::LaunchFloatToFp16(
              b_norm_ + h_off, nf16, static_cast<std::size_t>(rows) * hidden,
              nullptr);
        }
        npu_chunk_.TryEnqueue(il_a, w, /*is_peer=*/(w == 1), nf16, rows);

        DenseMatmulN(la.wq_a, b_norm_ + h_off, b_qr_, config_.q_lora_rank, rows,
                     hidden, nullptr, nf16);
        if (!NoStep7Proj()) {
          CheckKernel(
              hy4_rms_norm_f16(b_qr_, la.q_a_norm.as<float>(), b_qr_norm_,
                               b_qr_norm_f16_, rows, config_.q_lora_rank,
                               config_.rms_eps),
              "dw q_a norm f16");
        } else {
          CheckKernel(hy4_rms_norm(b_qr_, la.q_a_norm.as<float>(), b_qr_norm_,
                                   rows, config_.q_lora_rank, config_.rms_eps),
                      "dw q_a norm");
          gufo::hip::LaunchFloatToFp16(
              b_qr_norm_, b_qr_norm_f16_,
              static_cast<std::size_t>(rows) * config_.q_lora_rank, nullptr);
        }
        DenseMatmulN(la.wq_b, b_qr_norm_, b_q_, l_q_dim, rows,
                     config_.q_lora_rank, nullptr, b_qr_norm_f16_);

        bool f16_abs = false;
        if (!NoStep7Proj() && la.wk_b.type == GgmlType::kQ8_0 &&
            hy4_proj_gemm_tiled(rows) != 0) {
          f16_abs =
              hy4_absorb_q_packed_pos0_f16_tiled(
                  b_q_, la.wk_b.data, rows, la.heads, nope,
                  config_.kv_lora_rank, rot, rope_p0,
                  config_.RopeThetaFor(il_a), b_q_abs_half_, nullptr) != 0;
        }
        if (!f16_abs) {
          CheckKernel(hy4_split_q(b_q_, b_q_nope_, b_q_pe_, rows, la.heads,
                                  config_.key_length_mla, nope, rot),
                      "dw split q");
          ApplyRopePairs(*current_, b_q_pe_, rows, la.heads, rot, p0,
                         config_.RopeThetaFor(il_a), "dw q rope");
          CheckKernel(hy4_absorb_q_f16(b_q_nope_, b_q_pe_, la.wk_b.data, rows,
                                       la.heads, nope, config_.kv_lora_rank,
                                       rot, b_q_abs_half_),
                      "dw absorb q f16");
        }

        DenseMatmulN(la.wkv_a_mqa, b_norm_ + h_off, b_kv_, kv_width, rows,
                     hidden, nullptr, nf16);
        const std::uint32_t cache_rows = la.is_swa ? SwaRows() : context_;
        StoreKvRingF16(*current_, b_kv_, la.kv_a_norm.as<float>(),
                       current_->kv_cache[il_a], rows, kv_width,
                       config_.kv_lora_rank, rot, p0, p0,
                       la.is_swa ? cache_rows : 0u, config_.RopeThetaFor(il_a),
                       config_.rms_eps, "dw kv store");

        if (la.owns_indexer && std::getenv("HY4_NO_INDEXER") == nullptr) {
          const std::uint32_t width = config_.indexer_head_dim;
          const std::uint32_t indexer_heads = config_.indexer_heads;
          const std::uint32_t kpool = config_.indexer_kpool;
          const float theta = config_.RopeThetaFor(il_a);
          IndexerState& st = current_->indexers[il_a];
          DenseMatmulN(la.indexer_attn_k, b_norm_ + h_off, b_idx_ik_, width,
                       rows, hidden, nullptr, nf16);
          CheckKernel(hy4_rms_norm(b_idx_ik_, la.indexer_k_norm.as<float>(),
                                   b_idx_ik_, rows, width, config_.rms_eps),
                      "dw indexer k norm");
          DenseMatmulN(la.indexer_kpool_value, b_idx_ik_, b_idx_iv_, width,
                       rows, width);
          DenseMatmulN(la.indexer_kpool_gate, b_idx_ik_, b_idx_ig_, width, rows,
                       width);
          DenseMatmulN(la.indexer_attn_q_b, b_qr_norm_, b_idx_iq_,
                       indexer_heads * width, rows, config_.q_lora_rank,
                       nullptr, b_qr_norm_f16_);
          DenseMatmulN(la.indexer_proj, b_norm_ + h_off, b_idx_weights_,
                       indexer_heads, rows, hidden, nullptr, nf16);
          const std::uint32_t max_pools = std::max<std::uint32_t>(
              1u, config_.indexer_top_k / kpool -
                      (config_.indexer_select_tail ? 1u : 0u));
          const std::uint32_t mask_cells = max_pools * kpool + kpool;
          const std::uint32_t full_keys = max_pools * kpool;
          std::uint32_t fast = 0u;
          if (p0 < full_keys) {
            fast = std::min<std::uint32_t>(rows, full_keys - p0);
          }
          const std::uint32_t first_end =
              p0 + (kpool - 1u - p0 % kpool) % kpool;
          const std::uint32_t pools =
              first_end < p0 + rows
                  ? (p0 + rows - 1u - first_end) / kpool + 1u
                  : 0u;
          CheckKernel(hy4_indexer_store_chunk(b_idx_iv_, b_idx_ig_, st.iv,
                                              st.ig, rows, width, p0,
                                              IndexerRingRows()),
                      "dw indexer store");
          if (pools > 0u) {
            if (current_->HasVisionRope()) {
              CheckKernel(
                  hy4_indexer_pool_batch_mrope(
                      st.iv, st.ig, la.indexer_kpool_ape.as<float>(),
                      la.indexer_kpool_norm.as<float>(),
                      st.pool + static_cast<std::size_t>(st.pool_count) * width,
                      first_end + 1u - kpool, pools, kpool, width, rot,
                      current_->DeviceRope(), theta, config_.rms_eps,
                      IndexerRingRows()),
                  "dw indexer pool");
            } else {
              CheckKernel(
                  hy4_indexer_pool_batch(
                      st.iv, st.ig, la.indexer_kpool_ape.as<float>(),
                      la.indexer_kpool_norm.as<float>(),
                      st.pool + static_cast<std::size_t>(st.pool_count) * width,
                      first_end + 1u - kpool, pools, kpool, width, rot, theta,
                      config_.rms_eps, IndexerRingRows()),
                  "dw indexer pool");
            }
            st.pool_count += pools;
          }
          if (fast < rows && st.pool_count > 0u) {
            const std::uint32_t sparse = rows - fast;
            CheckKernel(hy4_indexer_fill_pool_counts(
                            b_idx_pool_counts_, p0 + fast, sparse,
                            st.pool_count, kpool),
                        "dw indexer pool counts");
            idx_alloc_ms += EnsureIndexerScores(
                static_cast<std::size_t>(sparse) * st.pool_count *
                sizeof(float));
            RopeTailTokens(
                *current_,
                b_idx_iq_ +
                    static_cast<std::size_t>(fast) * indexer_heads * width,
                sparse, indexer_heads, width, rot, p0 + fast, theta,
                "dw indexer q rope");
            const bool use_f16pool = step5b_idx_f16pool_ && width == 128u &&
                                     st.pool_f16 != nullptr &&
                                     st.pool_norm != nullptr;
            const float idx_wscale =
                1.0F / std::sqrt(static_cast<float>(width * indexer_heads));
            if (use_f16pool) {
              SyncIndexerPoolF16(st, st.pool_count, width);
              CheckKernel(
                  hy4_indexer_select_batch_f16pool(
                      b_idx_iq_ + static_cast<std::size_t>(fast) *
                                      indexer_heads * width,
                      b_idx_weights_ +
                          static_cast<std::size_t>(fast) * indexer_heads,
                      st.pool, st.pool_f16, st.pool_norm, b_idx_pool_counts_,
                      sparse, st.pool_count, indexer_heads, width, idx_wscale,
                      max_pools, config_.indexer_top_k, kpool, p0 + fast,
                      mask_cells, b_idx_scores_batch_, b_idx_selected_batch_,
                      b_mask_cells_ +
                          static_cast<std::size_t>(fast) * mask_cells),
                  "dw indexer selection");
            } else {
              CheckKernel(
                  hy4_indexer_select_batch(
                      b_idx_iq_ + static_cast<std::size_t>(fast) *
                                      indexer_heads * width,
                      b_idx_weights_ +
                          static_cast<std::size_t>(fast) * indexer_heads,
                      st.pool, b_idx_pool_counts_, sparse, st.pool_count,
                      indexer_heads, width, idx_wscale, max_pools,
                      config_.indexer_top_k, kpool, p0 + fast, mask_cells,
                      b_idx_scores_batch_, b_idx_selected_batch_,
                      b_mask_cells_ +
                          static_cast<std::size_t>(fast) * mask_cells),
                  "dw indexer selection");
            }
          }
          if (w == 1) {
            if (fast < rows) {
              CaptureDflyBatchSelections(*current_, il_a, rows, fast,
                                         b_mask_cells_, mask_cells, true);
              current_->dfly_tap_base += T0;
            } else {
              current_->dfly_tap_rows = 0;
            }
          }
          CheckKernel(
              hy4_mla_prefill_f16(
                  b_q_abs_half_, current_->kv_cache[il_a], context_, 0,
                  static_cast<std::int32_t>(p0), 0,
                  fast < rows ? b_mask_cells_ : nullptr, mask_cells,
                  la.attn_sinks.as<float>(), mla_scale, b_attn_heads_, rows,
                  la.heads, kv_width, config_.kv_lora_rank),
              "dw fused mla prefill");
        } else if (la.is_swa) {
          CheckKernel(
              hy4_mla_prefill_f16(
                  b_q_abs_half_, current_->kv_cache[il_a], cache_rows, 0,
                  static_cast<std::int32_t>(p0), config_.sliding_window,
                  nullptr, 0, la.attn_sinks.as<float>(), mla_scale,
                  b_attn_heads_, rows, la.heads, kv_width,
                  config_.kv_lora_rank),
              "dw fused swa prefill");
        } else {
          CheckKernel(
              hy4_mla_prefill_f16(
                  b_q_abs_half_, current_->kv_cache[il_a], cache_rows, 0,
                  static_cast<std::int32_t>(p0), 0, nullptr, 0,
                  la.attn_sinks.as<float>(), mla_scale, b_attn_heads_, rows,
                  la.heads, kv_width, config_.kv_lora_rank),
              "dw fused dense prefill");
        }

        ProjectAttnOutRows(la, rows, h_off, 0u, 0u, hidden, l_v_dim, v_head,
                           b_norm_, nullptr, nf16, true);
      };

      const auto run_post_attn_to_ffn_norm = [&](std::uint32_t il_f, int w) {
        const DeviceLayer& lf = layers_[il_f];
        const std::uint32_t row0 = (w == 0) ? 0u : T0;
        const std::uint32_t rows = (w == 0) ? T0 : T1;
        const std::size_t h_off = static_cast<std::size_t>(row0) * hidden;
        const std::size_t mix_off = static_cast<std::size_t>(row0) * 2u * hc;
        const std::size_t hc_off = static_cast<std::size_t>(row0) * hc;
        void* nf16 = static_cast<__half*>(b_norm_f16_) + h_off;
        CheckKernel(hy4_rms_norm(b_attn_out_ + h_off,
                                 lf.attn_post_norm.as<float>(),
                                 b_attn_out_ + h_off, rows, hidden,
                                 config_.rms_eps),
                    "dw attn post norm");
        CheckKernel(hy4_hc_post_norm_mix(
                        hc_cur[w], b_attn_out_ + h_off, b_hc_post_ + hc_off,
                        lf.hc_ffn_fn.as<float>(), hc_nxt[w],
                        b_hc_mixes_ + mix_off, hc, hidden, rows, 2u * hc,
                        config_.rms_eps),
                    "dw hc attn post mix");
        std::swap(hc_cur[w], hc_nxt[w]);
        CheckKernel(hy4_hc_mix_batch(b_hc_mixes_ + mix_off,
                                     lf.hc_ffn_scale.as<float>(),
                                     lf.hc_ffn_base.as<float>(), hc, rows,
                                     config_.hc_magnitude, config_.hc_eps,
                                     b_hc_pre_ + hc_off, b_hc_post_ + hc_off),
                    "dw hc ffn mix");
        if (!NoStep7Proj()) {
          CheckKernel(
              hy4_hc_reduce_norm_f16(hc_cur[w], b_hc_pre_ + hc_off,
                                     lf.ffn_norm.as<float>(), b_norm_ + h_off,
                                     nf16, hc, hidden, rows, config_.rms_eps),
              "dw hc ffn reduce norm f16");
        } else {
          CheckKernel(hy4_hc_reduce_norm(hc_cur[w], b_hc_pre_ + hc_off,
                                         lf.ffn_norm.as<float>(),
                                         b_norm_ + h_off, hc, hidden, rows,
                                         config_.rms_eps),
                      "dw hc ffn reduce norm");
          gufo::hip::LaunchFloatToFp16(
              b_norm_ + h_off, nf16, static_cast<std::size_t>(rows) * hidden,
              nullptr);
        }
      };

      const auto run_ffn_pre_ar_moe = [&](std::uint32_t il_f, int w) {
        run_post_attn_to_ffn_norm(il_f, w);
        const DeviceLayer& lf = layers_[il_f];
        const std::uint32_t row0 = (w == 0) ? 0u : T0;
        const std::uint32_t rows = (w == 0) ? T0 : T1;
        const std::size_t h_off = static_cast<std::size_t>(row0) * hidden;
        const void* nf16 = static_cast<const __half*>(b_norm_f16_) + h_off;
        const DeviceTensor& router_raw = RouterFor(lf, rows);
        const DeviceTensor router_eff =
            !NoStep7Proj()
                ? MaybeMirrorF32AsQ8(router_raw, config_.num_experts, rows,
                                     hidden)
                : router_raw;
        DenseMatmulN(router_eff, b_norm_ + h_off, b_router_logits_,
                     config_.num_experts, rows, hidden, nullptr, nf16);
        DenseMatmulN(lf.routed_down, b_norm_ + h_off, b_routed_in_, latent,
                     rows, hidden, nullptr, nf16);
        CheckKernel(
            hy4_router_topk(
                b_router_logits_,
                lf.router_bias.empty() ? nullptr : lf.router_bias.as<float>(),
                rows, config_.num_experts, used, config_.expert_weights_scale,
                b_selected_, b_router_weights_),
            "dw router");
        qrocm::NarrowActivations(b_routed_in_, moe_x_half_, false,
                                 static_cast<std::size_t>(rows) * latent,
                                 nullptr);
        const std::size_t slots = static_cast<std::size_t>(rows) * used;
        const std::uint32_t gpu_max_tiles = static_cast<std::uint32_t>(
            std::min<std::size_t>(slots,
                                  static_cast<std::size_t>(config_.num_experts) +
                                      slots / 128u));
        qrocm::ExpertCounts(b_selected_, moe_counts_, rows, config_.num_experts,
                            used, nullptr);
        if (hy4_f16_routed_tiles_gpu_sized(moe_counts_, config_.num_experts,
                                           128u, moe_tiles_, gpu_max_tiles,
                                           nullptr) != 0) {
          throw std::runtime_error("dw routed f16 gpu tiles failed");
        }
        qrocm::RoutedCompact(b_selected_, moe_counts_, moe_pad_bounds_,
                             moe_cursors_, moe_rows_token_, moe_rows_slot_,
                             rows, used, config_.num_experts, nullptr);
        const std::uint64_t expert_bytes_gu =
            static_cast<std::uint64_t>(latent / 256u) * 144u * local_ff;
        const std::uint64_t down_block_bytes =
            lf.down_exps.type == GgmlType::kQ6_K ? 210u : 144u;
        const std::uint64_t expert_bytes_dn =
            static_cast<std::uint64_t>(local_ff / 256u) * down_block_bytes *
            latent;
        const float clamp =
            il_f < config_.swiglu_clamp_exp.size()
                ? config_.swiglu_clamp_exp[il_f]
                : 0.0F;
        float* lat_out =
            b_moe_latent_ + static_cast<std::size_t>(row0) * latent;
        if (!NoStep7Moe()) {
          if (hy4_f16_routed_coalesced(
                  static_cast<int>(lf.gate_exps.type), lf.gate_exps.data,
                  lf.up_exps.data, expert_bytes_gu, moe_x_half_, used,
                  moe_rows_slot_, moe_pad_bounds_, moe_tiles_, gpu_max_tiles,
                  nullptr, clamp > 1e-6F ? clamp : 0.0F, moe_up_half_, local_ff,
                  latent, /*out_half=*/1, nullptr) != 0 ||
              hy4_f16_routed_coalesced(
                  static_cast<int>(lf.down_exps.type), lf.down_exps.data,
                  nullptr, expert_bytes_dn, moe_up_half_, 1u, moe_rows_slot_,
                  moe_pad_bounds_, moe_tiles_, gpu_max_tiles, nullptr, 0.0F,
                  b_expert_down_, latent, local_ff, /*out_half=*/1,
                  nullptr) != 0) {
            throw std::runtime_error("dw routed f16 coalesced failed");
          }
          CheckKernel(hy4_moe_weighted_sum_f16(b_expert_down_,
                                               b_router_weights_, lat_out, rows,
                                               used, latent),
                      "dw moe wsum f16");
        } else {
          if (hy4_f16_routed(
                  static_cast<int>(lf.gate_exps.type), lf.gate_exps.data,
                  lf.up_exps.data, expert_bytes_gu, moe_x_half_, used,
                  moe_rows_slot_, moe_pad_bounds_, moe_tiles_, gpu_max_tiles,
                  nullptr, clamp > 1e-6F ? clamp : 0.0F, moe_up_half_, local_ff,
                  latent, nullptr) != 0 ||
              hy4_f16_routed(
                  static_cast<int>(lf.down_exps.type), lf.down_exps.data,
                  nullptr, expert_bytes_dn, moe_up_half_, 1u, moe_rows_slot_,
                  moe_pad_bounds_, moe_tiles_, gpu_max_tiles, nullptr, 0.0F,
                  b_expert_down_, latent, local_ff, nullptr) != 0) {
            throw std::runtime_error("dw routed f16 fallback failed");
          }
          CheckKernel(hy4_moe_weighted_sum(b_expert_down_, b_router_weights_,
                                           lat_out, rows, used, latent),
                      "dw moe wsum");
        }
      };

      const auto run_shared_dw = [&](const DeviceLayer& lf, int w) {
        const std::uint32_t row0 = (w == 0) ? 0u : T0;
        const std::uint32_t rows = (w == 0) ? T0 : T1;
        const std::size_t h_off = static_cast<std::size_t>(row0) * hidden;
        const void* nf16 = static_cast<const __half*>(b_norm_f16_) + h_off;
        float* sh_mid =
            b_shared_mid_ + static_cast<std::size_t>(row0) * config_.expert_ff;
        float* sh_out = b_shared_out_ + h_off;
        if (lf.down_shexp.type == GgmlType::kQ8_0 &&
            config_.expert_ff % 256u == 0u &&
            !Hy4FileExists("/tmp/hy4-no-dual-swiglu") &&
            gufo::hip::TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
                lf.gate_shexp.type, lf.up_shexp.type, lf.gate_shexp.data,
                lf.up_shexp.data, nf16, sh_mid, rows, config_.expert_ff, hidden,
                nullptr)) {
          gufo::hip::LaunchBatchedQuantGEMMFp16(
              lf.down_shexp.type, lf.down_shexp.data, sh_mid, sh_out, rows,
              hidden, config_.expert_ff, nullptr);
        } else {
          float* sh_gate = b_shared_gate_ +
                           static_cast<std::size_t>(row0) * config_.expert_ff;
          float* sh_up =
              b_shared_up_ + static_cast<std::size_t>(row0) * config_.expert_ff;
          DenseMatmulN(lf.gate_shexp, b_norm_ + h_off, sh_gate,
                       config_.expert_ff, rows, hidden, nullptr, nf16);
          DenseMatmulN(lf.up_shexp, b_norm_ + h_off, sh_up, config_.expert_ff,
                       rows, hidden, nullptr, nf16);
          CheckKernel(hy4_swiglu_clamp(sh_gate, sh_up, sh_mid,
                                       rows * config_.expert_ff,
                                       std::numeric_limits<float>::infinity()),
                      "dw shared swiglu");
          DenseMatmulN(lf.down_shexp, sh_mid, sh_out, hidden, rows,
                       config_.expert_ff);
        }
      };

      const auto run_ffn_dense_half = [&](std::uint32_t il_f, int w) {
        run_post_attn_to_ffn_norm(il_f, w);
        const DeviceLayer& lf = layers_[il_f];
        const std::uint32_t row0 = (w == 0) ? 0u : T0;
        const std::uint32_t rows = (w == 0) ? T0 : T1;
        const std::size_t h_off = static_cast<std::size_t>(row0) * hidden;
        const void* nf16 = static_cast<const __half*>(b_norm_f16_) + h_off;
        float* d_mid =
            b_dense_mid_ + static_cast<std::size_t>(row0) * config_.dense_ff;
        float* d_out = b_ffn_out_ + h_off;
        if (!Hy4FileExists("/tmp/hy4-no-dual-swiglu") &&
            gufo::hip::TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
                lf.dense_gate.type, lf.dense_up.type, lf.dense_gate.data,
                lf.dense_up.data, nf16, d_mid, rows, config_.dense_ff, hidden,
                nullptr)) {
          gufo::hip::LaunchBatchedQuantGEMMFp16(
              lf.dense_down.type, lf.dense_down.data, d_mid, d_out, rows,
              hidden, config_.dense_ff, nullptr);
        } else {
          DenseMatmulN(lf.dense_gate, b_norm_ + h_off, b_dense_gate_,
                       config_.dense_ff, rows, hidden, nullptr, nf16);
          DenseMatmulN(lf.dense_up, b_norm_ + h_off, b_dense_up_,
                       config_.dense_ff, rows, hidden, nullptr, nf16);
          CheckKernel(hy4_swiglu_clamp(b_dense_gate_, b_dense_up_, d_mid,
                                       rows * config_.dense_ff,
                                       std::numeric_limits<float>::infinity()),
                      "dw dense swiglu");
          DenseMatmulN(lf.dense_down, d_mid, d_out, hidden, rows,
                       config_.dense_ff);
        }
      };

      const auto run_ffn_tail_half = [&](std::uint32_t il_f, int w,
                                         bool fuse_next_mix) {
        const DeviceLayer& lf = layers_[il_f];
        const std::uint32_t row0 = (w == 0) ? 0u : T0;
        const std::uint32_t rows = (w == 0) ? T0 : T1;
        const std::size_t h_off = static_cast<std::size_t>(row0) * hidden;
        const std::size_t mix_off = static_cast<std::size_t>(row0) * 2u * hc;
        const std::size_t hc_off = static_cast<std::size_t>(row0) * hc;
        float* ffn_post_src = b_ffn_out_ + h_off;
        if (!lf.dense_ffn) {
          float* lat_src =
              b_moe_latent_ + static_cast<std::size_t>(row0) * latent;
          if (!NoStep7Proj() &&
              (lf.routed_up.type == GgmlType::kQ8_0 ||
               lf.routed_up.type == GgmlType::kQ4_K ||
               lf.routed_up.type == GgmlType::kQ6_K)) {
            void* lat_f16 = static_cast<__half*>(dense_x_f16_) +
                            static_cast<std::size_t>(row0) * latent;
            gufo::hip::LaunchFloatToFp16(
                lat_src, lat_f16, static_cast<std::size_t>(rows) * latent,
                nullptr);
            gufo::hip::LaunchBatchedQuantGEMMResidualFp16(
                lf.routed_up.type, lf.routed_up.data, lat_f16,
                b_shared_out_ + h_off, rows, hidden, latent, nullptr);
            ffn_post_src = b_shared_out_ + h_off;
          } else {
            DenseMatmulN(lf.routed_up, lat_src, ffn_post_src, hidden, rows,
                         latent);
            CheckKernel(hy4_add_rows(ffn_post_src, b_shared_out_ + h_off,
                                     rows * hidden),
                        "dw shared add");
          }
        }
        CheckKernel(hy4_rms_norm(ffn_post_src, lf.ffn_post_norm.as<float>(),
                                 b_norm_ + h_off, rows, hidden,
                                 config_.rms_eps),
                    "dw ffn post norm");
        if (fuse_next_mix) {
          CheckKernel(
              hy4_hc_post_norm_mix(
                  hc_cur[w], b_norm_ + h_off, b_hc_post_ + hc_off,
                  layers_[il_f + 1u].hc_attn_fn.as<float>(), hc_nxt[w],
                  b_hc_mixes_ + mix_off, hc, hidden, rows, 2u * hc,
                  config_.rms_eps),
              "dw hc ffn post mix");
          half_attn_mixes_ready[w] = true;
        } else {
          CheckKernel(hy4_hc_post_batch(hc_cur[w], b_norm_ + h_off,
                                        b_hc_post_ + hc_off, hc, hidden, rows,
                                        hc_nxt[w]),
                      "dw hc ffn post");
          half_attn_mixes_ready[w] = false;
        }
        std::swap(hc_cur[w], hc_nxt[w]);
      };

      const bool half_attn0 = UseArF16(
          kArAttnOut,
          static_cast<std::uint32_t>(std::min<std::size_t>(
              static_cast<std::size_t>(T0) * hidden, std::size_t(1) << 20)));
      const bool half_attn1 = UseArF16(
          kArAttnOut,
          static_cast<std::uint32_t>(std::min<std::size_t>(
              static_cast<std::size_t>(T1) * hidden, std::size_t(1) << 20)));
      const bool half_lat0 = UseArF16(kArLatent, T0 * latent);
      const bool half_lat1 = UseArF16(kArLatent, T1 * latent);

      if (layers_[0].engram_index >= 0 &&
          std::getenv("HY4_NO_ENGRAM") == nullptr) {
        run_engram_sync(0u);
      }
      if (!eng_async.active && eng_async.job_cursor < eng_jobs.size() &&
          0u == eng_jobs[eng_async.job_cursor].start_il) {
        begin_eng_async(eng_jobs[eng_async.job_cursor].target_il);
      }
      advance_eng_window(2u);
      run_attn_half(0u, 0);
      drain_eng_window();

      for (std::uint32_t il = 0; il < run_layers_; ++il) {
        const DeviceLayer& l = layers_[il];
        ar_note_ = il * 128u;
        ArmArProfile();
        if (!ar_samples_.empty()) DrainArProfile();
        std::array<Communicator::QueuedPartial, 2> q_attn{};
        std::array<std::array<hipEvent_t, 4>, 2> prof_attn{};
        for (auto& p : prof_attn) p.fill(nullptr);

        // Step 1: H0 kArAttnOut (+ 1 Engram slice) overlapped with H1 Attention
        StartSliced(b_attn_out_, T0 * hidden, &q_attn[0], half_attn0,
                    prof_attn[0].data());
        advance_eng_window(1u);
        run_attn_half(il, 1);
        FinishSliced(q_attn[0], b_attn_out_, T0 * hidden, half_attn0,
                     kArAttnOut, prof_attn[0].data());
        drain_eng_window();

        // Step 2: H1 kArAttnOut overlapped with H0 FFN pre-AR
        const std::size_t h1_off = static_cast<std::size_t>(T0) * hidden;
        StartSliced(b_attn_out_ + h1_off, T1 * hidden, &q_attn[1], half_attn1,
                    prof_attn[1].data());
        if (!l.dense_ffn) {
          run_ffn_pre_ar_moe(il, 0);
        } else {
          run_ffn_dense_half(il, 0);
        }
        FinishSliced(q_attn[1], b_attn_out_ + h1_off, T1 * hidden, half_attn1,
                     kArAttnOut, prof_attn[1].data());

        const bool next_has_engram =
            (il + 1u < run_layers_) &&
            layers_[il + 1u].engram_index >= 0 &&
            std::getenv("HY4_NO_ENGRAM") == nullptr;
        const bool cross_next_h0 = (il + 1u < run_layers_) && !next_has_engram;

        if (!l.dense_ffn) {
          std::array<Communicator::QueuedPartial, 2> q_lat{};
          std::array<std::array<hipEvent_t, 4>, 2> prof_lat{};
          for (auto& p : prof_lat) p.fill(nullptr);

          // Step 3: H0 kArLatent (+ 1 Engram slice) overlapped with H0 shared +
          // H1 FFN pre-AR
          StartSliced(b_moe_latent_, T0 * latent, &q_lat[0], half_lat0,
                      prof_lat[0].data());
          advance_eng_window(1u);
          run_shared_dw(l, 0);
          run_ffn_pre_ar_moe(il, 1);
          FinishSliced(q_lat[0], b_moe_latent_, T0 * latent, half_lat0,
                       kArLatent, prof_lat[0].data());
          drain_eng_window();

          // Step 4: H1 kArLatent (+ 1 Engram slice) overlapped with H0 FFN
          // tail + H1 shared + H0 Layer(il+1) Attention!
          const std::size_t lat1_off = static_cast<std::size_t>(T0) * latent;
          StartSliced(b_moe_latent_ + lat1_off, T1 * latent, &q_lat[1],
                      half_lat1, prof_lat[1].data());
          if (cross_next_h0) {
            advance_eng_window(1u);
          }
          run_ffn_tail_half(il, 0, cross_next_h0);
          run_shared_dw(l, 1);
          if (cross_next_h0) {
            run_attn_half(il + 1u, 0);
          }
          FinishSliced(q_lat[1], b_moe_latent_ + lat1_off, T1 * latent,
                       half_lat1, kArLatent, prof_lat[1].data());
          drain_eng_window();
          run_ffn_tail_half(il, 1, cross_next_h0);
        } else {
          // Dense FFN layer (no kArLatent)
          advance_eng_window(2u);
          run_ffn_dense_half(il, 1);
          run_ffn_tail_half(il, 0, cross_next_h0);
          run_ffn_tail_half(il, 1, cross_next_h0);
          drain_eng_window();
          if (cross_next_h0) {
            advance_eng_window(2u);
            run_attn_half(il + 1u, 0);
            drain_eng_window();
          }
        }

        if (ltrace) {
          LogLayerTrace(
              "ltrace", "chunk", trace_u_pos, T, il,
              b_hc_state_ + static_cast<std::size_t>(trace_row) * hc * hidden,
              hc * hidden);
        }

        if (il + 1u < run_layers_) {
          if (next_has_engram) {
            run_engram_sync(il + 1u);
          }
          if (!eng_async.active && eng_async.job_cursor < eng_jobs.size() &&
              (il + 1u) == eng_jobs[eng_async.job_cursor].start_il) {
            begin_eng_async(eng_jobs[eng_async.job_cursor].target_il);
          }
          if (next_has_engram) {
            advance_eng_window(2u);
            run_attn_half(il + 1u, 0);
            drain_eng_window();
          }
        }
      }
    } else {
    const bool step15_mixed_opt = !NoStep15() && !NoStep15Mixed();
    const std::uint32_t min_slice_out_rows = step15_mixed_opt ? 1024u : 512u;
    const bool step9_hc_ok =
        !NoStep9() && !NoStep9Hc() && T <= 48u && hidden <= 4096u &&
        HcFused() && !nan_check && !ltrace && !Hy4DumpBatchLayers() &&
        !expert_timing && !prefill_timing;
    bool step9_norm_ready = false;
    std::uint32_t tree_idx_ord = 0u;
    for (std::uint32_t il = 0; il < run_layers_; ++il) {
      const DeviceLayer& l = layers_[il];
      const std::uint32_t idx_ord = l.owns_indexer ? tree_idx_ord++ : 0u;
      ar_note_ = il * 128;
      if (Hy4DumpBatchLayers()) {
        Check(hipDeviceSynchronize(), "batch top dump sync");
        char path[128];
        std::snprintf(path, sizeof(path), "/tmp/hy4-batch-top%u.bin", il);
        FILE* fd = std::fopen(path, "wb");
        if (fd != nullptr) {
          std::fwrite(b_hc_state_, sizeof(float),
                      static_cast<std::size_t>(T) * hc * hidden, fd);
          std::fclose(fd);
        }
      }
      const std::uint32_t layer_q_dim = l.heads * config_.key_length_mla;
      const std::uint32_t layer_v_dim = l.heads * v_head;
      // This layer's normalized activations, converted once for the dense GEMM
      // projections that read them (ConvertFp16Once / QuantizeOnce).
      const void* norm_q8 = nullptr;
      const void* qr_norm_q8 = nullptr;
      const void* norm_f16 = nullptr;
      const void* qr_norm_f16 = nullptr;
      hipEvent_t pf_ev[8] = {};
      if (prefill_timing) {
        for (auto& ev : pf_ev) {
          Check(hipEventCreate(&ev), "prefill timing event");
        }
        Check(hipEventRecord(pf_ev[0]), "prefill event 0");
      }
      const auto pf_engram0 = std::chrono::steady_clock::now();
      if (eng_async.active && il == eng_async.target_il) {
        finish_eng_target(l);
      } else if (l.engram_index >= 0 && std::getenv("HY4_NO_ENGRAM") == nullptr) {
        std::shared_ptr<EngramPrefetch> pf =
            il < engram_prefetch_.size() ? engram_prefetch_[il] : nullptr;
        if (batch_mode && (pf == nullptr || pf->hashes.size() != T)) {
          std::vector<hy4::EngramHash> hashes;
          HashEngramRuns(l, tokens, tok_state, tok_pos, &hashes);
          ApplyEngramHashes(l, il, hashes, T);
        } else if (batch_mode) {
          // Gathered since the pass began, under the layers before this one.
          const auto bt0 = std::chrono::steady_clock::now();
          pf->ready_future.get();
          const auto bt1 = std::chrono::steady_clock::now();
          ApplyEngramPrefetch(l, il, *pf, T);
          if (std::getenv("HY4_DETAIL_TIMING") != nullptr ||
              Hy4FileExists("/tmp/hy4-detail-timing")) {
            const auto bt2 = std::chrono::steady_clock::now();
            const auto ms = [](auto a, auto b) {
              return std::chrono::duration<double, std::milli>(b - a).count();
            };
            std::fprintf(
                stderr,
                "[hy4] engram batch: il=%u io=%.1f wait=%.1f total=%.1f ms "
                "rows=%llu/%llu hits=%llu/%llu reads=%llu bytes=%llu\n",
                il, pf->gather_ms, ms(bt0, bt1), ms(bt0, bt2),
                static_cast<unsigned long long>(pf->stats.unique_rows),
                static_cast<unsigned long long>(pf->stats.requested_rows),
                static_cast<unsigned long long>(pf->stats.cache_hits),
                static_cast<unsigned long long>(pf->stats.unique_rows),
                static_cast<unsigned long long>(pf->stats.read_ops),
                static_cast<unsigned long long>(pf->stats.bytes_read));
          }
          engram_prefetch_[il].reset();
        } else {
          AddEngramBatch(l, il, tokens, start_pos, tree);
          if (ltrace) {
            LogLayerTrace("ltrace-eng", "chunk", trace_u_pos, T, il,
                          b_hc_state_ +
                              static_cast<std::size_t>(trace_row) * hc * hidden,
                          hc * hidden);
          }
        }
      }
      if (!eng_async.active && eng_async.job_cursor < eng_jobs.size() &&
          il == eng_jobs[eng_async.job_cursor].start_il &&
          !eng_jobs[eng_async.job_cursor].start_w2) {
        begin_eng_async(eng_jobs[eng_async.job_cursor].target_il);
      }
      if (prefill_timing) {
        Check(hipDeviceSynchronize(), "prefill engram timing sync");
        pf_engram_ms += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - pf_engram0)
                            .count();
        Check(hipEventRecord(pf_ev[1]), "prefill event 1");
      }

      // Window W1: stage up to 2 slices of the upcoming Engram layer to fly
      // across USB4 RDMA while this layer's Attention executes on the GPU.
      advance_eng_window(2u);

      // Attention hyper-connection.
      const auto pf_attn0 = std::chrono::steady_clock::now();
      const bool hc_fused =
          HcFused() && l.hc_attn_fn.type == GgmlType::kF32 &&
          l.hc_ffn_fn.type == GgmlType::kF32;
      const bool fused_rn_f16 =
          hc_reduce_norm_fused && !NoStep7() && !NoStep7Proj() &&
          up16_enabled_ &&
          (T >= 64u || (!NoStep9() && !NoStep9Hc() && T >= 9u && T <= 48u)) &&
          hidden % 256u == 0u;
      // The mixes of this block came with the previous block's post update.
      if (step9_norm_ready) {
        step9_norm_ready = false;
        attn_mixes_ready = false;
        norm_f16 = (T >= 9u && up16_enabled_ && hidden % 256u == 0u)
                       ? b_norm_f16_
                       : nullptr;
      } else {
        if (attn_mixes_ready) {
          attn_mixes_ready = false;
        } else if (hc_fused) {
          CheckKernel(hy4_hc_norm_mix(b_hc_state_, l.hc_attn_fn.as<float>(),
                                      b_hc_mixes_, T, hc * hidden, 2 * hc,
                                      config_.rms_eps),
                      "batch hc attn norm mix");
        } else {
          CheckKernel(hy4_rms_norm(b_hc_state_, nullptr, b_flat_, T, hc * hidden,
                                   config_.rms_eps),
                      "batch hc attn norm");
          DenseMatmulN(l.hc_attn_fn, b_flat_, b_hc_mixes_, 2 * hc, T,
                       hc * hidden);
        }
        CheckKernel(hy4_hc_mix_batch(b_hc_mixes_, l.hc_attn_scale.as<float>(),
                                     l.hc_attn_base.as<float>(), hc, T,
                                     config_.hc_magnitude, config_.hc_eps,
                                     b_hc_pre_, b_hc_post_),
                    "batch hc attn mix");
        if (fused_rn_f16) {
          norm_f16 = EnsureFp16Buf(&b_norm_f16_, &b_norm_f16_cap_,
                                   static_cast<std::size_t>(T) * hidden);
          CheckKernel(hy4_hc_reduce_norm_f16(b_hc_state_, b_hc_pre_,
                                             l.attn_norm.as<float>(), b_norm_,
                                             b_norm_f16_, hc, hidden, T,
                                             config_.rms_eps),
                      "batch hc attn reduce norm f16");
        } else {
          if (hc_reduce_norm_fused) {
            CheckKernel(hy4_hc_reduce_norm(b_hc_state_, b_hc_pre_,
                                           l.attn_norm.as<float>(), b_norm_, hc,
                                           hidden, T, config_.rms_eps),
                        "batch hc attn reduce norm");
          } else {
            CheckKernel(hy4_hc_reduce_batch(b_hc_state_, b_hc_pre_, hc, hidden, T,
                                            b_cur_),
                        "batch hc attn reduce");
            CheckKernel(hy4_rms_norm(b_cur_, l.attn_norm.as<float>(), b_norm_, T,
                                     hidden, config_.rms_eps),
                        "batch attn norm");
          }
          norm_f16 =
              ConvertFp16Once(b_norm_, &b_norm_f16_, &b_norm_f16_cap_, T, hidden);
        }
      }
      if (npu_chunk_.policy.enabled && norm_f16 != nullptr &&
          (!batch_mode || (step15_mixed_opt && T >= 512u))) {
        const std::uint32_t npu_v_dim = l.heads * v_head;
        const std::uint32_t pipe_chunk_rows =
            ArChunkFloats() % hidden == 0 ? ArChunkFloats() / hidden : 0u;
        const bool will_half_pipe =
            !batch_mode && step7_pipe && !l.dense_ffn && up16_enabled_ &&
            hc_reduce_norm_fused && hc_post_mix_fused && hc_fused &&
            pipe_chunk_rows >= 1024u && T >= 1024u &&
            T <= 2u * pipe_chunk_rows && hidden % 256u == 0u &&
            npu_v_dim % 256u == 0u && l.attn_gate.type == GgmlType::kQ8_0 &&
            l.wo.type == GgmlType::kQ8_0 &&
            l.gate_exps.type == GgmlType::kQ4_K &&
            l.up_exps.type == GgmlType::kQ4_K &&
            (l.down_exps.type == GgmlType::kQ6_K ||
             l.down_exps.type == GgmlType::kQ4_K) &&
            use_wmma && use_f16_experts &&
            std::getenv("HY4_DUMP_BATCH_EXPERT") == nullptr &&
            std::getenv("HY4_DUMP_BATCH_MOE") == nullptr;
        if (will_half_pipe) {
          const std::uint32_t half_t0 = std::min<std::uint32_t>(
              pipe_chunk_rows, ((T + 1u) / 2u + 127u) & ~127u);
          const std::uint32_t half_t1 = T - half_t0;
          npu_chunk_.TryEnqueue(il, 0, /*is_peer=*/false, norm_f16, half_t0);
          npu_chunk_.TryEnqueue(
              il, 1, /*is_peer=*/true,
              static_cast<const __half*>(norm_f16) +
                  static_cast<std::size_t>(half_t0) * hidden,
              half_t1);
        } else if (!SlicedExchangeEligible(T, min_slice_out_rows) &&
                   !nan_check && up16_enabled_ && T >= 128u &&
                   npu_v_dim % 256u == 0u && hidden % 256u == 0u &&
                   l.attn_gate.type == GgmlType::kQ8_0 &&
                   l.wo.type == GgmlType::kQ8_0 &&
                   !Hy4FileExists("/tmp/hy4-no-fused-attn-gate")) {
          const std::uint32_t npu_max_rows =
              (T > 512u && T < 768u) ? 512u : 0u;
          npu_chunk_.TryEnqueue(il, 0, /*is_peer=*/false, norm_f16, T,
                                npu_max_rows);
        }
      }
      norm_q8 = up16_enabled_ ? nullptr
                              : QuantizeOnce(b_norm_, &b_norm_q8t_,
                                             &b_norm_q8t_cap_, T, hidden);

      // Q / KV projections for all T tokens.
      const auto p_q0 = std::chrono::steady_clock::now();
      bool wkv_fused = false;
      bool idx_ik_fused = false;
      const bool can_fuse_idx =
          !NoStep14() && !NoStep14Proj() && l.owns_indexer &&
          std::getenv("HY4_NO_INDEXER") == nullptr;
      const std::uint32_t idx_width = config_.indexer_head_dim;
      if (!expert_timing && T <= 8 && l.wq_a.type == GgmlType::kQ8_0 &&
          l.wkv_a_mqa.type == GgmlType::kQ8_0 &&
          std::getenv("HY4_NO_GEMV_DENSE") == nullptr &&
          !Hy4FileExists("/tmp/hy4-no-gemv-dense")) {
        if (can_fuse_idx && l.indexer_attn_k.type == GgmlType::kQ8_0 &&
            hy4_gemv_triple(static_cast<int>(l.wq_a.type), l.wq_a.data, b_qr_,
                            config_.q_lora_rank, l.wkv_a_mqa.data, b_kv_,
                            kv_width, l.indexer_attn_k.data, b_idx_ik_,
                            idx_width, b_norm_, hidden, T, gemv_scratch_,
                            nullptr) == 0) {
          wkv_fused = true;
          idx_ik_fused = true;
        } else if (hy4_gemv_pair(static_cast<int>(l.wq_a.type), l.wq_a.data,
                                 b_qr_, config_.q_lora_rank, l.wkv_a_mqa.data,
                                 b_kv_, kv_width, b_norm_, hidden, T,
                                 gemv_scratch_, nullptr) == 0) {
          wkv_fused = true;
        }
      }
      if (!wkv_fused && !expert_timing && T >= 9 && T <= 128 &&
          norm_f16 != nullptr && l.wq_a.type == l.wkv_a_mqa.type &&
          (l.wq_a.type == GgmlType::kQ8_0 ||
           l.wq_a.type == GgmlType::kQ4_K ||
           l.wq_a.type == GgmlType::kQ6_K) &&
          config_.q_lora_rank % 16 == 0 && kv_width % 16 == 0 &&
          hidden % 256 == 0 &&
          std::getenv("HY4_NO_F16_DENSE") == nullptr &&
          !Hy4FileExists("/tmp/hy4-no-f16-dense-mid")) {
        const std::uint32_t triple_min_t =
            (!NoStep16() && !NoStep16Triple9()) ? 9u : 17u;
        if (can_fuse_idx && T >= triple_min_t && T <= 64 &&
            l.indexer_attn_k.type == l.wq_a.type &&
            config_.q_lora_rank % 64 == 0 && kv_width % 64 == 0 &&
            idx_width % 64 == 0 &&
            hy4_f16_dense_triple(
                static_cast<int>(l.wq_a.type), l.wq_a.data, b_qr_,
                config_.q_lora_rank, l.wkv_a_mqa.data, b_kv_, kv_width,
                l.indexer_attn_k.data, b_idx_ik_, idx_width, norm_f16, T,
                hidden, 1u, nullptr) == 0) {
          wkv_fused = true;
          idx_ik_fused = true;
        } else if (hy4_f16_dense_pair(
                       static_cast<int>(l.wq_a.type), l.wq_a.data, b_qr_,
                       config_.q_lora_rank, l.wkv_a_mqa.data, b_kv_, kv_width,
                       norm_f16, T, hidden, 1u, nullptr) == 0) {
          wkv_fused = true;
        }
      }
      if (!wkv_fused) {
        DenseMatmulN(l.wq_a, b_norm_, b_qr_, config_.q_lora_rank, T, hidden,
                     norm_q8, norm_f16);
      }
      if (expert_timing) {
        ex_sync("proj timing sync");
        p_wqa_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - p_q0)
                        .count();
      }
      const auto p_qb0 = std::chrono::steady_clock::now();
      if (!NoStep7() && !NoStep7Proj() && up16_enabled_ &&
          (T >= 64u || (!NoStep9() && !NoStep9Hc() && T >= 9u && T <= 48u)) &&
          config_.q_lora_rank % 256u == 0u) {
        qr_norm_f16 = EnsureFp16Buf(
            &b_qr_norm_f16_, &b_qr_norm_f16_cap_,
            static_cast<std::size_t>(T) * config_.q_lora_rank);
        CheckKernel(hy4_rms_norm_f16(b_qr_, l.q_a_norm.as<float>(), b_qr_norm_,
                                     b_qr_norm_f16_, T, config_.q_lora_rank,
                                     config_.rms_eps),
                    "batch q_a norm f16");
      } else {
        CheckKernel(hy4_rms_norm(b_qr_, l.q_a_norm.as<float>(), b_qr_norm_, T,
                                 config_.q_lora_rank, config_.rms_eps),
                    "batch q_a norm");
        qr_norm_f16 =
            ConvertFp16Once(b_qr_norm_, &b_qr_norm_f16_, &b_qr_norm_f16_cap_, T,
                            config_.q_lora_rank);
      }
      // Only the indexer's second projection shares this one under W8A8.
      if (!up16_enabled_ && l.owns_indexer) {
        qr_norm_q8 = QuantizeOnce(b_qr_norm_, &b_qr_norm_q8t_,
                                  &b_qr_norm_q8t_cap_, T, config_.q_lora_rank);
      }
      bool idx_iq_fused = false;
      const std::uint32_t idx_q_dim =
          config_.indexer_heads * config_.indexer_head_dim;
      if (can_fuse_idx && !expert_timing && T <= 8 &&
          l.wq_b.type == GgmlType::kQ8_0 &&
          l.indexer_attn_q_b.type == GgmlType::kQ8_0 &&
          layer_q_dim % 32 == 0 &&
          std::getenv("HY4_NO_GEMV_DENSE") == nullptr &&
          !Hy4FileExists("/tmp/hy4-no-gemv-dense") &&
          hy4_gemv_pair(static_cast<int>(l.wq_b.type), l.wq_b.data, b_q_,
                        layer_q_dim, l.indexer_attn_q_b.data, b_idx_iq_,
                        idx_q_dim, b_qr_norm_, config_.q_lora_rank, T,
                        gemv_scratch_, nullptr) == 0) {
        idx_iq_fused = true;
      } else if (can_fuse_idx && !expert_timing && T >= 9 && T <= 64 &&
                 qr_norm_f16 != nullptr &&
                 l.wq_b.type == l.indexer_attn_q_b.type &&
                 (l.wq_b.type == GgmlType::kQ8_0 ||
                  l.wq_b.type == GgmlType::kQ4_K ||
                  l.wq_b.type == GgmlType::kQ6_K) &&
                 layer_q_dim % 64 == 0 && idx_q_dim % 64 == 0 &&
                 config_.q_lora_rank % 256 == 0 &&
                 std::getenv("HY4_NO_F16_DENSE") == nullptr &&
                 !Hy4FileExists("/tmp/hy4-no-f16-dense-mid") &&
                 hy4_f16_dense_pair(
                     static_cast<int>(l.wq_b.type), l.wq_b.data, b_q_,
                     layer_q_dim, l.indexer_attn_q_b.data, b_idx_iq_, idx_q_dim,
                     qr_norm_f16, T, config_.q_lora_rank, 1u, nullptr) == 0) {
        idx_iq_fused = true;
      } else {
        DenseMatmulN(l.wq_b, b_qr_norm_, b_q_, layer_q_dim, T,
                     config_.q_lora_rank, qr_norm_q8, qr_norm_f16);
      }
      const bool can_f16_absorb =
          use_f16_absorb && T >= 1 && (T <= 64 || step7_absorb_wide) &&
          l.wk_b.type == GgmlType::kQ8_0 && (nope == 128 || nope == 192) &&
          config_.kv_lora_rank % 64 == 0 && rot > 0 && rot <= 64 &&
          rot % 8 == 0 && config_.key_length_mla == nope + rot;
      const bool fused_packed_absorb =
          can_f16_absorb && (all_text_rope || text_rope_pos0_ok);
      if (!fused_packed_absorb) {
        CheckKernel(hy4_split_q(b_q_, b_q_nope_, b_q_pe_, T, l.heads,
                                config_.key_length_mla, nope, rot),
                    "batch split q");
      }
      if (expert_timing) {
        ex_sync("proj timing sync");
        p_wqb_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - p_qb0)
                        .count();
      }
      const auto p_abs0 = std::chrono::steady_clock::now();
      bool f16_absorb = false;
      if (fused_packed_absorb) {
        if (text_rope_pos0_ok && T > 64u && rot == 64u &&
            hy4_proj_gemm_tiled(T) != 0) {
          f16_absorb =
              hy4_absorb_q_packed_pos0_f16_tiled(
                  b_q_, l.wk_b.data, T, l.heads, nope, config_.kv_lora_rank,
                  rot, text_rope_pos0, config_.RopeThetaFor(il), b_q_abs_half_,
                  nullptr) != 0;
        } else if (text_rope_pos0_ok) {
          f16_absorb =
              hy4_f16_absorb_q_packed_pos0_f16(
                  b_q_, l.wk_b.data, T, l.heads, nope, config_.kv_lora_rank,
                  rot, text_rope_pos0, config_.RopeThetaFor(il), b_q_abs_half_,
                  nullptr) == 0;
        } else {
          f16_absorb =
              hy4_f16_absorb_q_packed_f16(
                  b_q_, l.wk_b.data, T, l.heads, nope, config_.kv_lora_rank,
                  rot, b_rope_pos_, config_.RopeThetaFor(il), b_q_abs_half_,
                  nullptr) == 0;
        }
        if (!f16_absorb) {
          CheckKernel(hy4_split_q(b_q_, b_q_nope_, b_q_pe_, T, l.heads,
                                  config_.key_length_mla, nope, rot),
                      "batch split q");
        }
      }
      if (!f16_absorb) {
        if (tree_mode) {
          CheckKernel(hy4_rope_pairs_pos(b_q_pe_, b_rope_pos_, T, l.heads, rot,
                                         config_.RopeThetaFor(il)),
                      "tree q rope");
        } else if (batch_mode) {
          for (const auto& run : state_runs) {
            const std::uint32_t begin = run[0];
            const std::uint32_t rows = run[1] - begin;
            const State& s = *batch_states_[run[2]];
            ApplyRopePairs(
                s, b_q_pe_ + static_cast<std::size_t>(begin) * l.heads * rot,
                rows, l.heads, rot, tok_pos[begin], config_.RopeThetaFor(il),
                "batch q rope");
          }
        } else {
          ApplyRopePairs(*current_, b_q_pe_, T, l.heads, rot, start_pos,
                         config_.RopeThetaFor(il), "batch q rope");
        }
        f16_absorb =
            can_f16_absorb &&
            hy4_f16_absorb_q_f16(b_q_nope_, b_q_pe_, l.wk_b.data, T, l.heads,
                                 nope, config_.kv_lora_rank, rot,
                                 b_q_abs_half_, nullptr) == 0;
      }
      if (!f16_absorb) {
        if (use_fused_attn && hy4_proj_gemm_tiled(T) != 0) {
          // The fused attention reads the absorbed query as F16: the tiled
          // projection writes it as F16 itself.
          CheckKernel(hy4_absorb_q_f16(b_q_nope_, b_q_pe_, l.wk_b.data, T,
                                       l.heads, nope, config_.kv_lora_rank, rot,
                                       b_q_abs_half_),
                      "batch absorb q f16");
        } else {
          CheckKernel(hy4_absorb_q(b_q_nope_, b_q_pe_, l.wk_b.data, T, l.heads,
                                   nope, config_.kv_lora_rank, rot, b_q_abs_),
                      "batch absorb q");
        }
        if ((use_fused_attn && hy4_proj_gemm_tiled(T) == 0) ||
            (!use_fused_attn && (batch_mode || tree_mode))) {
          CheckKernel(hy4_f32_to_f16_flat(
                          b_q_abs_, b_q_abs_half_,
                          static_cast<std::uint64_t>(T) * l.heads * kv_width),
                      "batch q f16");
        }
      }
      if (nan_check) {
        const std::uint32_t rows = NanProbeRows(T, il, 13);
        const std::size_t first = static_cast<std::size_t>(T - rows);
        const std::size_t width = static_cast<std::size_t>(l.heads) * kv_width;
        if (use_fused_attn) {
          NanProbeHalf(il * kNanProbes + 13, b_q_abs_half_ + first * width,
                       static_cast<std::uint32_t>(rows * width));
          Check(hipMemcpyAsync(
                    row_q_ + static_cast<std::size_t>(il) * archive_heads_ *
                                  kv_width,
                    b_q_abs_half_ + static_cast<std::size_t>(T - 1) * width,
                    width * sizeof(__half),
                    hipMemcpyDeviceToDevice, nullptr),
                "row query archive");
        } else {
          NanProbe(il * kNanProbes + 13, b_q_abs_ + first * width,
                   static_cast<std::uint32_t>(rows * width));
        }
      }
      if (expert_timing) {
        ex_sync("proj timing sync");
        p_abs_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - p_abs0)
                        .count();
        p_q_ms += std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - p_q0)
                      .count();
      }
      const auto p_kv0 = std::chrono::steady_clock::now();
      if (!wkv_fused) {
        DenseMatmulN(l.wkv_a_mqa, b_norm_, b_kv_, kv_width, T, hidden, norm_q8,
                     norm_f16);
      }
      const std::uint32_t cache_rows = l.is_swa ? SwaRows() : context_;
      if (tree_mode) {
        CheckKernel(hy4_kv_store_ring_f16_pos(
                        b_kv_, l.kv_a_norm.as<float>(), b_rope_pos_,
                        current_->kv_cache[il], T, kv_width,
                        config_.kv_lora_rank, rot, start_pos,
                        l.is_swa ? cache_rows : 0, config_.RopeThetaFor(il),
                        config_.rms_eps),
                    "tree kv store");
      } else if (batch_mode) {
        if (batch_kv_dev != nullptr && all_text_rope) {
          CheckKernel(hy4_kv_store_ring_f16_multi(
                          b_kv_, l.kv_a_norm.as<float>(),
                          batch_kv_dev->kv_by_layer[il],
                          batch_kv_dev->tok_state, batch_kv_dev->q_pos,
                          batch_kv_dev->rope_pos, T, kv_width,
                          config_.kv_lora_rank, rot,
                          l.is_swa ? cache_rows : 0,
                          config_.RopeThetaFor(il), config_.rms_eps),
                      "batch kv store multi");
        } else {
          for (const auto& run : state_runs) {
            const std::uint32_t begin = run[0];
            const std::uint32_t rows = run[1] - begin;
            State& s = *batch_states_[run[2]];
            StoreKvRingF16(s, b_kv_ + static_cast<std::size_t>(begin) * kv_width,
                           l.kv_a_norm.as<float>(), s.kv_cache[il], rows,
                           kv_width, config_.kv_lora_rank, rot, tok_pos[begin],
                           tok_pos[begin], l.is_swa ? cache_rows : 0,
                           config_.RopeThetaFor(il), config_.rms_eps,
                           "batch kv store");
          }
        }
      } else {
        StoreKvRingF16(*current_, b_kv_, l.kv_a_norm.as<float>(),
                       current_->kv_cache[il], T, kv_width,
                       config_.kv_lora_rank, rot, start_pos, start_pos,
                       l.is_swa ? cache_rows : 0, config_.RopeThetaFor(il),
                       config_.rms_eps, "batch kv store");
      }
      if (expert_timing) {
        ex_sync("proj timing sync");
        p_kv_ms += std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - p_kv0)
                       .count();
      }
      if (prefill_timing) {
        Check(hipEventRecord(pf_ev[2]), "prefill event 2");
      }

      const auto p_attn0 = std::chrono::steady_clock::now();
      bool layer_heads_half = false;
      const bool decode_heads_half_eligible =
          !NoStep16() && !NoStep16HeadsF16() && !nan_check &&
          !Hy4DumpBatchLayers() && !SlicedExchangeEligible(T, min_slice_out_rows) &&
          use_fused_attn && T >= 2u && T <= 64u &&
          l.wv_b.type == GgmlType::kQ8_0 && v_head % 16u == 0u &&
          config_.kv_lora_rank % 256u == 0u &&
          std::getenv("HY4_NO_WV_Q8") == nullptr &&
          !Hy4FileExists("/tmp/hy4-no-wv-q8");
      if (nan_check) {
        const std::uint32_t norm_rows = NanProbeRows(T, il, 9);
        NanProbe(il * kNanProbes + 9,
                 b_norm_ + static_cast<std::size_t>(T - norm_rows) * hidden,
                 norm_rows * hidden);
        const std::uint32_t mix_rows = NanProbeRows(T, il, 14);
        NanProbe(il * kNanProbes + 14,
                 b_hc_mixes_ + static_cast<std::size_t>(T - mix_rows) * 2 * hc,
                 mix_rows * 2 * hc);
        Check(hipMemcpyAsync(row_norm_ + static_cast<std::size_t>(il) * hidden,
                             b_norm_ + static_cast<std::size_t>(T - 1) * hidden,
                             hidden * sizeof(float),
                             hipMemcpyDeviceToDevice, nullptr),
              "row norm archive");
      }
      if (l.owns_indexer && std::getenv("HY4_NO_INDEXER") == nullptr) {
        hipEvent_t idx_ev[4] = {};
        bool idx_ev_split = false;
        if (prefill_timing) {
          for (auto& ev : idx_ev) {
            Check(hipEventCreate(&ev), "indexer timing event");
          }
          Check(hipEventRecord(idx_ev[0]), "indexer timing event 0");
        }
        const std::uint32_t width = config_.indexer_head_dim;
        const std::uint32_t indexer_heads = config_.indexer_heads;
        const std::uint32_t kpool = config_.indexer_kpool;
        const float theta = config_.RopeThetaFor(il);
        IndexerState& st = current_->indexers[il];
        if (!idx_ik_fused) {
          DenseMatmulN(l.indexer_attn_k, b_norm_, b_idx_ik_, width, T, hidden,
                       norm_q8, norm_f16);
        }
        std::size_t tree_off = 0u;
        if (tree_mode) {
          if (idx_ord >= tree_idx_layers_) {
            throw std::runtime_error("tree indexer ordinal out of range");
          }
          tree_off =
              static_cast<std::size_t>(idx_ord) * kMaxTreeNodes * width;
        }
        const bool idx_kv_fused =
            !NoStep9() && !NoStep9Idx() && width == 128u &&
            l.indexer_kpool_value.type == GgmlType::kQ8_0 &&
            l.indexer_kpool_gate.type == GgmlType::kQ8_0;
        if (idx_kv_fused) {
          CheckKernel(hy4_indexer_kv_fused_q8(
                          b_idx_ik_, l.indexer_k_norm.as<float>(),
                          l.indexer_kpool_value.data, l.indexer_kpool_gate.data,
                          b_idx_iv_, b_idx_ig_,
                          tree_mode ? (tree_idx_iv_ + tree_off) : nullptr,
                          tree_mode ? (tree_idx_ig_ + tree_off) : nullptr, T,
                          width, config_.rms_eps),
                      "batch indexer kv fused q8");
        } else {
          CheckKernel(hy4_rms_norm(b_idx_ik_, l.indexer_k_norm.as<float>(),
                                   b_idx_ik_, T, width, config_.rms_eps),
                      "batch indexer k norm");
          DenseMatmulN(l.indexer_kpool_value, b_idx_ik_, b_idx_iv_, width, T,
                       width);
          DenseMatmulN(l.indexer_kpool_gate, b_idx_ik_, b_idx_ig_, width, T,
                       width);
        }
        if (!idx_iq_fused) {
          DenseMatmulN(l.indexer_attn_q_b, b_qr_norm_, b_idx_iq_,
                       indexer_heads * width, T, config_.q_lora_rank,
                       qr_norm_q8, qr_norm_f16);
        }
        DenseMatmulN(l.indexer_proj, b_norm_, b_idx_weights_, indexer_heads, T,
                     hidden, norm_q8, norm_f16);
        const std::uint32_t max_pools = std::max<std::uint32_t>(
            1, config_.indexer_top_k / kpool -
                   (config_.indexer_select_tail ? 1U : 0U));
        const std::uint32_t mask_cells =
            std::max<std::uint32_t>(1,
                                    config_.indexer_top_k / kpool -
                                        (config_.indexer_select_tail ? 1U : 0U)) *
                kpool +
            kpool;
        if (tree_mode) {
          if (!idx_kv_fused) {
            Check(hipMemcpyAsync(tree_idx_iv_ + tree_off, b_idx_iv_,
                                 static_cast<std::size_t>(T) * width *
                                     sizeof(float),
                                 hipMemcpyDeviceToDevice, nullptr),
                  "tree idx iv copy");
            Check(hipMemcpyAsync(tree_idx_ig_ + tree_off, b_idx_ig_,
                                 static_cast<std::size_t>(T) * width *
                                     sizeof(float),
                                 hipMemcpyDeviceToDevice, nullptr),
                  "tree idx ig copy");
          }
          if (st.pool_count != tree_old_pool_count) {
            throw std::runtime_error("tree indexer pool_count mismatch");
          }
          bool any_sparse = false;
          for (std::uint32_t u = 0u; u < T; ++u) {
            if (tree_meta_host.tok_pos[u] >= mask_cells) {
              any_sparse = true;
              break;
            }
          }
          if (any_sparse && st.pool_f16 != nullptr && st.pool_norm != nullptr &&
              width == 128u) {
            SyncIndexerPoolF16(st, tree_old_pool_count, width);
            CheckKernel(
                hy4_indexer_tree_prep(
                    b_idx_iv_, b_idx_ig_, b_idx_iq_,
                    l.indexer_kpool_ape.as<float>(),
                    l.indexer_kpool_norm.as<float>(), st.iv, st.ig,
                    st.pool +
                        static_cast<std::size_t>(tree_old_pool_count) * width,
                    st.pool_f16 +
                        static_cast<std::size_t>(tree_old_pool_count) * width,
                    st.pool_norm + tree_old_pool_count, tree_meta_dev_, T,
                    n_tree_pools, tree_old_pool_count, indexer_heads, kpool,
                    width, rot, theta, config_.rms_eps),
                "tree indexer prep");
            if (prefill_timing) {
              Check(hipEventRecord(idx_ev[1]), "indexer timing event 1");
            }
            const std::uint32_t total_pools =
                tree_old_pool_count + n_tree_pools;
            const std::uint32_t pool_stride = (total_pools + 7u) & ~7u;
            idx_alloc_ms += EnsureIndexerScores(
                static_cast<std::size_t>(T) * pool_stride * sizeof(float));
            CheckKernel(
                hy4_indexer_tree_select_f16pool(
                    b_idx_iq_, b_idx_weights_, st.pool, st.pool_f16,
                    st.pool_norm, tree_meta_dev_, T, tree_old_pool_count,
                    n_tree_pools, pool_stride, indexer_heads, width,
                    1.0F / std::sqrt(static_cast<float>(width * indexer_heads)),
                    max_pools, config_.indexer_top_k, kpool, mask_cells,
                    b_idx_scores_batch_, b_idx_selected_batch_, b_mask_cells_),
                "tree indexer select");
            if (prefill_timing) {
              Check(hipEventRecord(idx_ev[2]), "indexer timing event 2");
              idx_ev_split = true;
            }
            if (DflyTapSlot(il) >= 0 && !current_->dfly_taps.empty()) {
              bool all_sel = !NoStep9() && !NoStep9Idx() && T > 0u;
              if (all_sel) {
                for (std::uint32_t u = 0u; u < T; ++u) {
                  if (tree_meta_host.tok_pos[u] < mask_cells) {
                    all_sel = false;
                    break;
                  }
                }
              }
              if (all_sel) {
                CaptureDflySelectionRun(*current_, il, b_mask_cells_, mask_cells,
                                        0u, T);
              } else {
                for (std::uint32_t u = 0u; u < T; ++u) {
                  const bool has_sel = tree_meta_host.tok_pos[u] >= mask_cells;
                  CaptureDflySelectionRow(
                      *current_, il,
                      b_mask_cells_ + static_cast<std::size_t>(u) * mask_cells,
                      has_sel, u);
                }
              }
              current_->dfly_tap_base = 0u;
              current_->dfly_tap_rows = T;
              current_->dfly_tap_row = 0u;
            }
          } else {
            if (any_sparse) {
              throw std::runtime_error(
                  "tree indexer requires f16pool and width=128");
            }
            if (prefill_timing) {
              Check(hipEventRecord(idx_ev[1]), "indexer timing event 1");
              Check(hipEventRecord(idx_ev[2]), "indexer timing event 2");
              idx_ev_split = true;
            }
            current_->dfly_tap_rows = 0u;
          }
          const float mla_scale =
              1.0F / std::sqrt(static_cast<float>(config_.key_length_mla));
          if (decode_heads_half_eligible) {
            CheckKernel(
                hy4_mla_prefill_tree_f16_out_half(
                    b_q_abs_half_, current_->kv_cache[il], tree_q_pos_dev_,
                    tree_anc_dev_, static_cast<std::int32_t>(start_pos),
                    context_, 0, 0, any_sparse ? b_mask_cells_ : nullptr,
                    mask_cells, l.attn_sinks.as<float>(), mla_scale,
                    b_attn_heads_, T, l.heads, kv_width, config_.kv_lora_rank),
                "tree mla prefill out_half");
            layer_heads_half = true;
          } else {
            CheckKernel(
                hy4_mla_prefill_tree_f16(
                    b_q_abs_half_, current_->kv_cache[il], tree_q_pos_dev_,
                    tree_anc_dev_, static_cast<std::int32_t>(start_pos),
                    context_, 0, 0, any_sparse ? b_mask_cells_ : nullptr,
                    mask_cells, l.attn_sinks.as<float>(), mla_scale,
                    b_attn_heads_, T, l.heads, kv_width, config_.kv_lora_rank),
                "tree mla prefill");
          }
        } else if (batch_mode) {
          // Per-run indexer state and attention. The dense/MoE work above is
          // shared by the whole batch; only the session-local pool, selection
          // and KV read stay per state. A run of consecutive rows of one state
          // (a prompt slice in a mixed pass) runs those the way a plain prefill
          // chunk runs them: one store, one pool launch, one selection and one
          // fused attention over the run instead of one of each per row. Short
          // runs (a batched decode, a verify block) keep the per-token code, so
          // their arithmetic is untouched.
          const float mla_scale =
              1.0F / std::sqrt(static_cast<float>(config_.key_length_mla));
          const std::uint32_t ring_rows = IndexerRingRows();
          // A run takes the fused path at or above this many rows. The default
          // (8) was chosen for prompt slices; a verify block of a block-6
          // drafter has 6 rows and fell to the per-token code. HY4_LONG_RUN_ROWS
          // and /tmp/hy4-long-run-rows adjust it for measurement.
          if (long_run_rows_ == 0) {
            long_run_rows_ = 8;
            if (const char* v = std::getenv("HY4_LONG_RUN_ROWS")) {
              const int parsed = std::atoi(v);
              if (parsed >= 1 && parsed <= 64)
                long_run_rows_ = static_cast<std::uint32_t>(parsed);
            }
          }
          std::uint32_t long_run_rows = long_run_rows_;
          if (std::FILE* f = std::fopen("/tmp/hy4-long-run-rows", "r")) {
            unsigned value = 0;
            if (std::fscanf(f, "%u", &value) == 1 && value >= 1 && value <= 64)
              long_run_rows = value;
            std::fclose(f);
          }
          const auto long_run = [&](const std::array<std::uint32_t, 3>& run) {
            return use_fused_attn && run[1] - run[0] >= long_run_rows;
          };
          std::vector<std::uint32_t> batch_pool_counts;
          std::vector<std::uint32_t> batch_cell_counts;
          std::vector<std::uint32_t> tap_rows(batch_states_.size(), 0);
          bool can_multi_idx =
              use_idx_multi && state_runs.size() >= 2 &&
              state_runs.size() <= kBatchMetaMaxStates &&
              T <= kBatchMetaMaxTokens &&
              batch_states_.size() <= kBatchMetaMaxStates;
          if (can_multi_idx) {
            std::uint64_t seen_states = 0;
            for (const auto& run : state_runs) {
              const std::uint32_t sidx = run[2];
              const std::uint32_t begin = run[0];
              const std::uint32_t rows = run[1] - begin;
              if (sidx >= kBatchMetaMaxStates ||
                  ((seen_states >> sidx) & 1ull) != 0 || rows == 0 ||
                  rows > ring_rows || tok_pos[begin] < mask_cells ||
                  batch_states_[sidx]->indexers[il].pool_count == 0) {
                can_multi_idx = false;
                break;
              }
              seen_states |= (1ull << sidx);
            }
          }
          if (can_multi_idx) {
            EnsureBatchMeta();
            const std::size_t meta_idx =
                static_cast<std::size_t>(batch_meta_slot_) * run_layers_ + il;
            BatchLayerMeta& hmeta = batch_meta_host_[meta_idx];
            BatchLayerMeta* dmeta = &batch_meta_dev_[meta_idx];
            bool any_vision = false;
            bool all_have_f16pool = step5b_idx_f16pool_ && width == 128u;
            for (const auto& run : state_runs) {
              const State& s = *batch_states_[run[2]];
              if (s.HasVisionRope()) any_vision = true;
              const IndexerState& st = s.indexers[il];
              if (st.pool_f16 == nullptr || st.pool_norm == nullptr) {
                all_have_f16pool = false;
              }
            }
            const bool use_f16pool = all_have_f16pool;
            const bool batch_prep = step5b_idx_prep_opt_ && !any_vision;
            std::uint32_t max_pool_count = 0;
            std::uint32_t max_rows = 0;
            std::uint32_t max_new_pools = 0;
            for (std::uint32_t r = 0; r < state_runs.size(); ++r) {
              const std::uint32_t begin = state_runs[r][0];
              const std::uint32_t end = state_runs[r][1];
              const std::uint32_t sidx = state_runs[r][2];
              const std::uint32_t rows = end - begin;
              const std::uint32_t pos0 = tok_pos[begin];
              State& s = *batch_states_[sidx];
              IndexerState& st = s.indexers[il];
              const std::uint32_t old_pool_count = st.pool_count;
              const std::uint32_t first_end =
                  pos0 + (kpool - 1 - pos0 % kpool) % kpool;
              const std::uint32_t pools =
                  first_end < pos0 + rows
                      ? (pos0 + rows - 1 - first_end) / kpool + 1
                      : 0;
              if (use_f16pool) {
                SyncIndexerPoolF16(st, old_pool_count, width);
              }
              if (batch_prep) {
                hmeta.prep.dst_iv[r] = st.iv;
                hmeta.prep.dst_ig[r] = st.ig;
                hmeta.prep.pool_out[r] =
                    st.pool + static_cast<std::size_t>(old_pool_count) * width;
                hmeta.prep.pool_f16_out[r] =
                    use_f16pool
                        ? static_cast<void*>(
                              st.pool_f16 +
                              static_cast<std::size_t>(old_pool_count) * width)
                        : nullptr;
                hmeta.prep.pool_norm_out[r] =
                    use_f16pool ? (st.pool_norm + old_pool_count) : nullptr;
                hmeta.prep.run_begin[r] = begin;
                hmeta.prep.run_rows[r] = rows;
                hmeta.prep.run_pos0[r] = pos0;
                hmeta.prep.run_first_group[r] = first_end + 1 - kpool;
                hmeta.prep.run_pools[r] = pools;
                st.pool_count += pools;
                if (use_f16pool) st.pool_f16_synced = st.pool_count;
                max_rows = std::max(max_rows, rows);
                max_new_pools = std::max(max_new_pools, pools);
              } else {
                CheckKernel(hy4_indexer_store_chunk(
                                b_idx_iv_ +
                                    static_cast<std::size_t>(begin) * width,
                                b_idx_ig_ +
                                    static_cast<std::size_t>(begin) * width,
                                st.iv, st.ig, rows, width, pos0, ring_rows),
                            "batch indexer store");
                if (pools > 0) {
                  if (s.HasVisionRope()) {
                    CheckKernel(hy4_indexer_pool_batch_mrope(
                                    st.iv, st.ig,
                                    l.indexer_kpool_ape.as<float>(),
                                    l.indexer_kpool_norm.as<float>(),
                                    st.pool +
                                        static_cast<std::size_t>(st.pool_count) *
                                            width,
                                    first_end + 1 - kpool, pools, kpool, width,
                                    rot, s.DeviceRope(), theta, config_.rms_eps,
                                    ring_rows),
                                "batch indexer pool");
                  } else {
                    CheckKernel(hy4_indexer_pool_batch(
                                    st.iv, st.ig,
                                    l.indexer_kpool_ape.as<float>(),
                                    l.indexer_kpool_norm.as<float>(),
                                    st.pool +
                                        static_cast<std::size_t>(st.pool_count) *
                                            width,
                                    first_end + 1 - kpool, pools, kpool, width,
                                    rot, theta, config_.rms_eps, ring_rows),
                                "batch indexer pool");
                  }
                  st.pool_count += pools;
                }
                if (use_f16pool) {
                  SyncIndexerPoolF16(st, st.pool_count, width);
                }
                RopeTailTokens(s,
                               b_idx_iq_ + static_cast<std::size_t>(begin) *
                                               indexer_heads * width,
                               rows, indexer_heads, width, rot, pos0, theta,
                               "batch indexer q rope");
              }
              hmeta.idx.run_pools[r] = st.pool;
              hmeta.idx.run_pools_f16[r] = use_f16pool ? st.pool_f16 : nullptr;
              hmeta.idx.run_pool_norms[r] =
                  use_f16pool ? st.pool_norm : nullptr;
              hmeta.idx.run_begin[r] = begin;
              hmeta.idx.run_end[r] = end;
              hmeta.idx.run_pool_count[r] = st.pool_count;
              max_pool_count = std::max(max_pool_count, st.pool_count);
              hmeta.kv_by_state[sidx] = s.kv_cache[il];
              for (std::uint32_t t = begin; t < end; ++t) {
                const std::uint32_t pos = tok_pos[t];
                hmeta.idx.tok_run[t] = r;
                hmeta.idx.tok_pos[t] = pos;
                hmeta.idx.tok_n_pool[t] = std::min<std::uint32_t>(
                    st.pool_count, (pos + 1) / kpool);
                hmeta.tok_state[t] = sidx;
                hmeta.q_pos[t] = static_cast<std::int32_t>(pos);
              }
            }
            const std::uint32_t pool_stride = (max_pool_count + 7u) & ~7u;
            idx_alloc_ms += EnsureIndexerScores(
                static_cast<std::size_t>(T) * pool_stride * sizeof(float));
            Check(hipMemcpyAsync(dmeta, &hmeta, sizeof(BatchLayerMeta),
                                 hipMemcpyHostToDevice, nullptr),
                  "batch meta upload");
            if (batch_prep) {
              CheckKernel(
                  hy4_indexer_prep_batch_multi(
                      b_idx_iv_, b_idx_ig_, b_idx_iq_,
                      l.indexer_kpool_ape.as<float>(),
                      l.indexer_kpool_norm.as<float>(), &dmeta->prep,
                      static_cast<std::uint32_t>(state_runs.size()), max_rows,
                      max_new_pools, indexer_heads, kpool, width, rot, theta,
                      config_.rms_eps, ring_rows),
                  "batch multi indexer prep");
            }
            if (prefill_timing) {
              Check(hipEventRecord(idx_ev[1]), "indexer timing event 1");
            }
            CheckKernel(
                (use_f16pool ? hy4_indexer_select_batch_multi_f16pool
                             : hy4_indexer_select_batch_multi)(
                    b_idx_iq_, b_idx_weights_, &dmeta->idx,
                    static_cast<std::uint32_t>(state_runs.size()), T,
                    max_pool_count, pool_stride, indexer_heads, width,
                    1.0F /
                        std::sqrt(static_cast<float>(width * indexer_heads)),
                    max_pools, config_.indexer_top_k, kpool, mask_cells,
                    b_idx_scores_batch_, b_idx_selected_batch_, b_mask_cells_),
                "batch multi indexer selection");
            for (const auto& run : state_runs) {
              const std::uint32_t begin = run[0];
              const std::uint32_t rows = run[1] - begin;
              CaptureDflySelectionRun(
                  *batch_states_[run[2]], il,
                  b_mask_cells_ + static_cast<std::size_t>(begin) * mask_cells,
                  mask_cells, tap_rows[run[2]], rows);
              tap_rows[run[2]] += rows;
            }
            if (prefill_timing) {
              Check(hipEventRecord(idx_ev[2]), "indexer timing event 2");
              idx_ev_split = true;
            }
            if (use_mla_multi) {
              if (decode_heads_half_eligible) {
                CheckKernel(
                    hy4_mla_prefill_f16_multi_out_half(
                        b_q_abs_half_, dmeta->kv_by_state, dmeta->tok_state,
                        dmeta->q_pos, context_, 0, 0, b_mask_cells_, mask_cells,
                        l.attn_sinks.as<float>(), mla_scale, b_attn_heads_, T,
                        l.heads, kv_width, config_.kv_lora_rank, mask_cells),
                    "batch fused mla prefill multi out_half");
                layer_heads_half = true;
              } else {
                CheckKernel(
                    hy4_mla_prefill_f16_multi(
                        b_q_abs_half_, dmeta->kv_by_state, dmeta->tok_state,
                        dmeta->q_pos, context_, 0, 0, b_mask_cells_, mask_cells,
                        l.attn_sinks.as<float>(), mla_scale, b_attn_heads_, T,
                        l.heads, kv_width, config_.kv_lora_rank, mask_cells),
                    "batch fused mla prefill multi");
              }
            } else {
              for (const auto& run : state_runs) {
                const std::uint32_t begin = run[0];
                const std::uint32_t rows = run[1] - begin;
                State& s = *batch_states_[run[2]];
                CheckKernel(
                    hy4_mla_prefill_f16(
                        b_q_abs_half_ +
                            static_cast<std::size_t>(begin) * l.heads *
                                kv_width,
                        s.kv_cache[il], context_, 0,
                        static_cast<std::int32_t>(tok_pos[begin]), 0,
                        b_mask_cells_ +
                            static_cast<std::size_t>(begin) * mask_cells,
                        mask_cells, l.attn_sinks.as<float>(), mla_scale,
                        b_attn_heads_ +
                            static_cast<std::size_t>(begin) * l.heads *
                                config_.kv_lora_rank,
                        rows, l.heads, kv_width, config_.kv_lora_rank),
                    "batch fused mla prefill");
              }
            }
          } else {
          const bool defer_mla_multi =
              use_mla_multi && state_runs.size() >= 2 &&
              T <= kBatchMetaMaxTokens &&
              batch_states_.size() <= kBatchMetaMaxStates;
          for (const auto& run : state_runs) {
            const std::uint32_t begin = run[0];
            const std::uint32_t end = run[1];
            const std::uint32_t rows = end - begin;
            State& s = *batch_states_[run[2]];
            IndexerState& st = s.indexers[il];
            if (!long_run(run)) {
              // A few rows at one state's frontier, one launch each.
              const bool bulk_store = rows <= ring_rows;
              if (bulk_store) {
                CheckKernel(hy4_indexer_store_chunk(
                                b_idx_iv_ + static_cast<std::size_t>(begin) *
                                                width,
                                b_idx_ig_ + static_cast<std::size_t>(begin) *
                                                width,
                                st.iv, st.ig, rows, width, tok_pos[begin],
                                ring_rows),
                            "batch indexer store");
              }
              for (std::uint32_t t = begin; t < end; ++t) {
                const std::uint32_t pos = tok_pos[t];
                const std::uint32_t group_start = pos - (pos % kpool);
                if (!bulk_store) {
                  CheckKernel(hy4_indexer_store_chunk(
                                  b_idx_iv_ + static_cast<std::size_t>(t) * width,
                                  b_idx_ig_ + static_cast<std::size_t>(t) * width,
                                  st.iv, st.ig, 1, width, pos, ring_rows),
                              "batch indexer store");
                }
                if ((pos % kpool) == kpool - 1) {
                  const std::uint32_t pool_row = st.pool_count;
                  IndexerPoolOne(
                      s, st.iv + RingRow(group_start) * width,
                      st.ig + RingRow(group_start) * width,
                      l.indexer_kpool_ape.as<float>(),
                      l.indexer_kpool_norm.as<float>(),
                      st.pool + static_cast<std::size_t>(pool_row) * width,
                      group_start, kpool, width, rot, theta, config_.rms_eps,
                      "batch indexer pool");
                  ++st.pool_count;
                }
                if (pos >= mask_cells) {
                  RopeTailTokens(
                      s,
                      b_idx_iq_ +
                          static_cast<std::size_t>(t) * indexer_heads * width,
                      1, indexer_heads, width, rot, pos, theta,
                      "batch indexer q rope");
                  const std::uint32_t n_pool = std::min<std::uint32_t>(
                      st.pool_count, (pos + 1) / kpool);
                  const std::uint32_t n_top = std::min(n_pool, max_pools);
                  if (n_pool > 0) {
                    CheckKernel(hy4_indexer_scores(
                                    b_idx_iq_ + static_cast<std::size_t>(t) *
                                                    indexer_heads * width,
                                    b_idx_weights_ +
                                        static_cast<std::size_t>(t) *
                                            indexer_heads,
                                    st.pool, n_pool, indexer_heads, width,
                                    1.0F / std::sqrt(static_cast<float>(
                                               width * indexer_heads)),
                                    idx_scores_),
                                "batch indexer scores");
                    CheckKernel(hy4_indexer_topk(idx_scores_, idx_used_,
                                                 idx_selected_, n_pool, n_top),
                                "batch indexer topk");
                  }
                  const std::uint32_t group_cells = pos - group_start + 1;
                  const std::uint32_t n_cells = std::min<std::uint32_t>(
                      n_top * kpool + group_cells, config_.indexer_top_k);
                  CheckKernel(hy4_indexer_cells_strided(
                                  idx_selected_, n_top, kpool, group_start, pos,
                                  b_mask_cells_ +
                                      static_cast<std::size_t>(t) * mask_cells,
                                  n_cells, mask_cells),
                              "batch indexer cells");
                }
              }
              continue;
            }
            // A long run: the plain chunk's shape, at the run's own positions.
            const std::uint32_t pos0 = tok_pos[begin];
            if (rows <= ring_rows) {
              CheckKernel(hy4_indexer_store_chunk(
                              b_idx_iv_ + static_cast<std::size_t>(begin) * width,
                              b_idx_ig_ + static_cast<std::size_t>(begin) * width,
                              st.iv, st.ig, rows, width, pos0, ring_rows),
                          "batch indexer store");
            } else {
              for (std::uint32_t t = begin; t < end; ++t) {
                CheckKernel(hy4_indexer_store_chunk(
                                b_idx_iv_ + static_cast<std::size_t>(t) * width,
                                b_idx_ig_ + static_cast<std::size_t>(t) * width,
                                st.iv, st.ig, 1, width, tok_pos[t], ring_rows),
                            "batch indexer store");
              }
            }
            // The pools this run completes, in one launch.
            const std::uint32_t first_end =
                pos0 + (kpool - 1 - pos0 % kpool) % kpool;
            const std::uint32_t pools =
                first_end < pos0 + rows ? (pos0 + rows - 1 - first_end) / kpool + 1
                                        : 0;
            if (pools > 0) {
              if (s.HasVisionRope()) {
                CheckKernel(hy4_indexer_pool_batch_mrope(
                                st.iv, st.ig, l.indexer_kpool_ape.as<float>(),
                                l.indexer_kpool_norm.as<float>(),
                                st.pool + static_cast<std::size_t>(st.pool_count) *
                                              width,
                                first_end + 1 - kpool, pools, kpool, width, rot,
                                s.DeviceRope(), theta, config_.rms_eps,
                                ring_rows),
                            "batch indexer pool");
              } else {
                CheckKernel(hy4_indexer_pool_batch(
                                st.iv, st.ig, l.indexer_kpool_ape.as<float>(),
                                l.indexer_kpool_norm.as<float>(),
                                st.pool + static_cast<std::size_t>(st.pool_count) *
                                              width,
                                first_end + 1 - kpool, pools, kpool, width, rot,
                                theta, config_.rms_eps, ring_rows),
                            "batch indexer pool");
              }
              st.pool_count += pools;
            }
            // Rows below the selection window attend the whole prefix: no
            // cells for them, one dense call for that prefix of the run.
            std::uint32_t fast = 0;
            while (fast < rows && pos0 + fast < mask_cells) ++fast;
            if (fast > 0 && !defer_mla_multi) {
              CheckKernel(hy4_mla_prefill_f16(
                              b_q_abs_half_ +
                                  static_cast<std::size_t>(begin) * l.heads *
                                      kv_width,
                              s.kv_cache[il], context_, 0,
                              static_cast<std::int32_t>(pos0), 0, nullptr, 0,
                              l.attn_sinks.as<float>(), mla_scale,
                              b_attn_heads_ +
                                  static_cast<std::size_t>(begin) * l.heads *
                                      config_.kv_lora_rank,
                              fast, l.heads, kv_width, config_.kv_lora_rank),
                          "batch fused mla prefill");
            }
            if (fast < rows) {
              const std::uint32_t sparse = rows - fast;
              const std::uint32_t first = begin + fast;
              if (!NoStep7() && !Hy4FileExists("/tmp/hy4-no-step7-idx")) {
                CheckKernel(hy4_indexer_fill_pool_counts(
                                b_idx_pool_counts_, pos0 + fast, sparse,
                                st.pool_count, kpool),
                            "indexer pool counts");
              } else {
                batch_pool_counts.resize(sparse);
                batch_cell_counts.resize(sparse);
                for (std::uint32_t i = 0; i < sparse; ++i) {
                  const std::uint32_t pos = pos0 + fast + i;
                  const std::uint32_t n_pool =
                      std::min<std::uint32_t>(st.pool_count, (pos + 1) / kpool);
                  const std::uint32_t n_top = std::min(n_pool, max_pools);
                  const std::uint32_t group_start = pos - (pos % kpool);
                  const std::uint32_t group_cells = pos - group_start + 1;
                  batch_pool_counts[i] = n_pool;
                  batch_cell_counts[i] = std::min(
                      n_top * kpool + group_cells, config_.indexer_top_k);
                }
                Check(hipMemcpy(b_idx_pool_counts_, batch_pool_counts.data(),
                                static_cast<std::size_t>(sparse) *
                                    sizeof(std::uint32_t),
                                hipMemcpyHostToDevice),
                      "indexer pool counts upload");
              }
              idx_alloc_ms += EnsureIndexerScores(
                  static_cast<std::size_t>(sparse) * st.pool_count *
                  sizeof(float));
              RopeTailTokens(
                  s,
                  b_idx_iq_ + static_cast<std::size_t>(first) *
                                  indexer_heads * width,
                  sparse, indexer_heads, width, rot, pos0 + fast, theta,
                  "batch indexer q rope");
              const bool use_f16pool = step5b_idx_f16pool_ && width == 128u &&
                                       st.pool_f16 != nullptr &&
                                       st.pool_norm != nullptr;
              const float idx_wscale =
                  1.0F / std::sqrt(static_cast<float>(width * indexer_heads));
              if (use_f16pool) {
                SyncIndexerPoolF16(st, st.pool_count, width);
                CheckKernel(
                    hy4_indexer_select_batch_f16pool(
                        b_idx_iq_ + static_cast<std::size_t>(first) *
                                        indexer_heads * width,
                        b_idx_weights_ + static_cast<std::size_t>(first) *
                                             indexer_heads,
                        st.pool, st.pool_f16, st.pool_norm, b_idx_pool_counts_,
                        sparse, st.pool_count, indexer_heads, width, idx_wscale,
                        max_pools, config_.indexer_top_k, kpool, pos0 + fast,
                        mask_cells, b_idx_scores_batch_, b_idx_selected_batch_,
                        b_mask_cells_ + static_cast<std::size_t>(first) *
                                            mask_cells),
                    "batch indexer selection");
              } else {
                CheckKernel(
                    hy4_indexer_select_batch(
                        b_idx_iq_ + static_cast<std::size_t>(first) *
                                        indexer_heads * width,
                        b_idx_weights_ + static_cast<std::size_t>(first) *
                                             indexer_heads,
                        st.pool, b_idx_pool_counts_, sparse, st.pool_count,
                        indexer_heads, width, idx_wscale, max_pools,
                        config_.indexer_top_k, kpool, pos0 + fast, mask_cells,
                        b_idx_scores_batch_, b_idx_selected_batch_,
                        b_mask_cells_ + static_cast<std::size_t>(first) *
                                            mask_cells),
                    "batch indexer selection");
              }
              if (!defer_mla_multi) {
                CheckKernel(hy4_mla_prefill_f16(
                                b_q_abs_half_ +
                                    static_cast<std::size_t>(first) * l.heads *
                                        kv_width,
                                s.kv_cache[il], context_, 0,
                                static_cast<std::int32_t>(pos0 + fast), 0,
                                b_mask_cells_ +
                                    static_cast<std::size_t>(first) * mask_cells,
                                mask_cells, l.attn_sinks.as<float>(), mla_scale,
                                b_attn_heads_ +
                                    static_cast<std::size_t>(first) * l.heads *
                                        config_.kv_lora_rank,
                                sparse, l.heads, kv_width,
                                config_.kv_lora_rank),
                            "batch fused mla prefill");
              }
            }
            // The drafter taps one row per state, in row order.
            for (std::uint32_t t = begin; t < end; ++t) {
              const std::uint32_t pos = tok_pos[t];
              const std::int32_t* sel =
                  pos >= mask_cells
                      ? b_mask_cells_ + static_cast<std::size_t>(t) * mask_cells
                      : nullptr;
              CaptureDflySelectionRow(s, il, sel, sel != nullptr,
                                      tap_rows[run[2]]++);
            }
          }
          if (defer_mla_multi) {
            for (const auto& run : state_runs) {
              if (long_run(run)) continue;
              const std::uint32_t begin = run[0];
              const std::uint32_t end = run[1];
              State& s = *batch_states_[run[2]];
              for (std::uint32_t t = begin; t < end; ++t) {
                const std::uint32_t pos = tok_pos[t];
                const std::int32_t* sel =
                    pos >= mask_cells
                        ? b_mask_cells_ +
                              static_cast<std::size_t>(t) * mask_cells
                        : nullptr;
                CaptureDflySelectionRow(s, il, sel, sel != nullptr,
                                        tap_rows[run[2]]++);
              }
            }
            const void* const* mla_kv_ptrs = nullptr;
            const std::uint32_t* mla_tok_state = nullptr;
            const std::int32_t* mla_q_pos = nullptr;
            std::uint32_t max_pos = 0;
            if (batch_kv_dev != nullptr) {
              mla_kv_ptrs =
                  const_cast<const void* const*>(batch_kv_dev->kv_by_layer[il]);
              mla_tok_state = batch_kv_dev->tok_state;
              mla_q_pos = batch_kv_dev->q_pos;
              max_pos = batch_kv_max_pos;
            } else {
              BatchLayerMeta* dmeta =
                  UploadMlaBatchMeta(il, tok_state, tok_pos, &max_pos);
              mla_kv_ptrs = dmeta->kv_by_state;
              mla_tok_state = dmeta->tok_state;
              mla_q_pos = dmeta->q_pos;
            }
            const std::uint32_t keys_hint =
                max_pos >= mask_cells
                    ? mask_cells
                    : std::min<std::uint32_t>(mask_cells, max_pos + 1);
            if (decode_heads_half_eligible) {
              CheckKernel(
                  hy4_mla_prefill_f16_multi_out_half(
                      b_q_abs_half_, mla_kv_ptrs, mla_tok_state, mla_q_pos,
                      context_, 0, 0,
                      max_pos >= mask_cells ? b_mask_cells_ : nullptr,
                      mask_cells, l.attn_sinks.as<float>(), mla_scale,
                      b_attn_heads_, T, l.heads, kv_width,
                      config_.kv_lora_rank, keys_hint),
                  "batch fused mla prefill multi out_half");
              layer_heads_half = true;
            } else {
              CheckKernel(
                  hy4_mla_prefill_f16_multi(
                      b_q_abs_half_, mla_kv_ptrs, mla_tok_state, mla_q_pos,
                      context_, 0, 0,
                      max_pos >= mask_cells ? b_mask_cells_ : nullptr,
                      mask_cells, l.attn_sinks.as<float>(), mla_scale,
                      b_attn_heads_, T, l.heads, kv_width,
                      config_.kv_lora_rank, keys_hint),
                  "batch fused mla prefill multi");
            }
          } else {
            // Attention for the short runs, exactly as before.
            const std::uint32_t full_keys = max_pools * kpool;
            bool all_short = true;
            for (std::uint32_t t = 0; t < T; ++t) {
              if (tok_pos[t] + 1 > full_keys) all_short = false;
            }
            for (const auto& run : state_runs) {
              if (long_run(run)) continue;  // its attention ran with its rows
              const std::uint32_t begin = run[0];
              const std::uint32_t end = run[1];
              const std::uint32_t rows = end - begin;
              State& s = *batch_states_[run[2]];
              if (all_short && use_fused_attn) {
                CheckKernel(hy4_mla_prefill_f16(
                                b_q_abs_half_ +
                                    static_cast<std::size_t>(begin) * l.heads *
                                        kv_width,
                                s.kv_cache[il], context_, 0,
                                static_cast<std::int32_t>(tok_pos[begin]), 0,
                                nullptr, 0, l.attn_sinks.as<float>(), mla_scale,
                                b_attn_heads_ +
                                    static_cast<std::size_t>(begin) * l.heads *
                                        config_.kv_lora_rank,
                                rows, l.heads, kv_width, config_.kv_lora_rank),
                            "batch fused mla prefill");
                for (std::uint32_t t = begin; t < end; ++t) {
                  const std::uint32_t pos = tok_pos[t];
                  const std::int32_t* sel =
                      pos >= mask_cells
                          ? b_mask_cells_ +
                                static_cast<std::size_t>(t) * mask_cells
                          : nullptr;
                  CaptureDflySelectionRow(s, il, sel, sel != nullptr,
                                          tap_rows[run[2]]++);
                }
                continue;
              }
              for (std::uint32_t t = begin; t < end; ++t) {
                const std::uint32_t pos = tok_pos[t];
                const std::int32_t* sel =
                    pos >= mask_cells
                        ? b_mask_cells_ +
                              static_cast<std::size_t>(t) * mask_cells
                        : nullptr;
                CaptureDflySelectionRow(s, il, sel, sel != nullptr,
                                        tap_rows[run[2]]++);
                CheckKernel(hy4_mla_prefill_f16(
                                b_q_abs_half_ + static_cast<std::size_t>(t) *
                                                    l.heads * kv_width,
                                s.kv_cache[il], context_, 0,
                                static_cast<std::int32_t>(pos), 0, sel,
                                mask_cells, l.attn_sinks.as<float>(), mla_scale,
                                b_attn_heads_ + static_cast<std::size_t>(t) *
                                                    l.heads *
                                                    config_.kv_lora_rank,
                                1, l.heads, kv_width, config_.kv_lora_rank),
                            "batch fused mla prefill");
              }
            }
          }
          }
        } else {
          // While every pool is still inside the top-k window the cell set is
          // the whole prefix, so a batched dense causal pass is equivalent (and
          // avoids one launch per token).
          const std::uint32_t full_keys = max_pools * kpool;
          std::uint32_t fast = 0;
          if (start_pos < full_keys) {
            fast = std::min<std::uint32_t>(T, full_keys - start_pos);
          }
        const bool sparse_batch =
            std::getenv("HY4_NO_SPARSE_BATCH") == nullptr &&
            !Hy4FileExists("/tmp/hy4-no-sparse");
        std::uint32_t masked_limit = kMaskedKeyLimit;
        if (const char* v = std::getenv("HY4_MASKED_LIMIT")) {
          masked_limit = static_cast<std::uint32_t>(std::atoi(v));
        }
        const bool masked_tail =
            fast < T && (static_cast<std::uint64_t>(start_pos) + T) <=
                            static_cast<std::uint64_t>(masked_limit);
        const std::uint32_t first_end =
            start_pos + (kpool - 1 - start_pos % kpool) % kpool;
        const std::uint32_t pools =
            first_end < start_pos + T
                ? (start_pos + T - 1 - first_end) / kpool + 1
                : 0;
        std::vector<std::uint32_t> batch_pool_counts;
        std::vector<std::uint32_t> batch_cell_counts;
        const bool single_fused_idx =
            !NoStep6() && use_fused_attn && sparse_batch && fast == 0u &&
            T <= kBatchMetaMaxTokens && T <= IndexerRingRows() &&
            !current_->HasVisionRope() && step5b_idx_prep_opt_ &&
            step5b_idx_f16pool_ && width == 128u && st.pool_f16 != nullptr &&
            st.pool_norm != nullptr && (st.pool_count + pools) > 0u &&
            std::getenv("HY4_DUMP_CELLS") == nullptr &&
            !Hy4FileExists("/tmp/hy4-dump-idx-inputs");
        if (single_fused_idx) {
          EnsureBatchMeta();
          const std::size_t meta_idx =
              static_cast<std::size_t>(batch_meta_slot_) * run_layers_ + il;
          BatchLayerMeta& hmeta = batch_meta_host_[meta_idx];
          BatchLayerMeta* dmeta = &batch_meta_dev_[meta_idx];
          const std::uint32_t old_pool_count = st.pool_count;
          SyncIndexerPoolF16(st, old_pool_count, width);
          hmeta.prep.dst_iv[0] = st.iv;
          hmeta.prep.dst_ig[0] = st.ig;
          hmeta.prep.pool_out[0] =
              st.pool + static_cast<std::size_t>(old_pool_count) * width;
          hmeta.prep.pool_f16_out[0] =
              st.pool_f16 + static_cast<std::size_t>(old_pool_count) * width;
          hmeta.prep.pool_norm_out[0] = st.pool_norm + old_pool_count;
          hmeta.prep.run_begin[0] = 0u;
          hmeta.prep.run_rows[0] = T;
          hmeta.prep.run_pos0[0] = start_pos;
          hmeta.prep.run_first_group[0] = first_end + 1u - kpool;
          hmeta.prep.run_pools[0] = pools;
          st.pool_count += pools;
          st.pool_f16_synced = st.pool_count;

          hmeta.idx.run_pools[0] = st.pool;
          hmeta.idx.run_pools_f16[0] = st.pool_f16;
          hmeta.idx.run_pool_norms[0] = st.pool_norm;
          hmeta.idx.run_begin[0] = 0u;
          hmeta.idx.run_end[0] = T;
          hmeta.idx.run_pool_count[0] = st.pool_count;
          for (std::uint32_t t = 0; t < T; ++t) {
            const std::uint32_t pos = start_pos + t;
            hmeta.idx.tok_run[t] = 0u;
            hmeta.idx.tok_pos[t] = pos;
            hmeta.idx.tok_n_pool[t] =
                std::min<std::uint32_t>(st.pool_count, (pos + 1u) / kpool);
          }
          const std::uint32_t pool_stride = (st.pool_count + 7u) & ~7u;
          idx_alloc_ms += EnsureIndexerScores(
              static_cast<std::size_t>(T) * pool_stride * sizeof(float));
          Check(hipMemcpyAsync(dmeta, &hmeta,
                               offsetof(BatchLayerMeta, kv_by_state),
                               hipMemcpyHostToDevice, nullptr),
                "single idx meta upload");
          CheckKernel(
              hy4_indexer_prep_batch_multi(
                  b_idx_iv_, b_idx_ig_, b_idx_iq_,
                  l.indexer_kpool_ape.as<float>(),
                  l.indexer_kpool_norm.as<float>(), &dmeta->prep, 1u, T, pools,
                  indexer_heads, kpool, width, rot, theta, config_.rms_eps,
                  IndexerRingRows()),
              "single fused indexer prep");
          if (prefill_timing) {
            Check(hipEventRecord(idx_ev[1]), "indexer timing event 1");
          }
          CheckKernel(
              hy4_indexer_select_batch_multi_f16pool(
                  b_idx_iq_, b_idx_weights_, &dmeta->idx, 1u, T, st.pool_count,
                  pool_stride, indexer_heads, width,
                  1.0F / std::sqrt(static_cast<float>(width * indexer_heads)),
                  max_pools, config_.indexer_top_k, kpool, mask_cells,
                  b_idx_scores_batch_, b_idx_selected_batch_, b_mask_cells_),
              "single fused indexer selection");
          if (layer_probes_) {
            Check(hipMemcpyAsync(
                      row_cells_ + static_cast<std::size_t>(il) * archive_cells_,
                      b_mask_cells_ + static_cast<std::size_t>(T - 1) * mask_cells,
                      mask_cells * sizeof(std::int32_t),
                      hipMemcpyDeviceToDevice, nullptr),
                  "row cells archive");
          }
        } else {
        // The rows this chunk adds stay in the ring until pooled: the ring
        // holds a whole chunk and the rows of one open group.
        CheckKernel(hy4_indexer_store_chunk(b_idx_iv_, b_idx_ig_, st.iv, st.ig,
                                            T, width, start_pos,
                                            IndexerRingRows()),
                    "batch indexer store");
        // The pools this chunk completes, in one launch. A pool ends at
        // every kpool-th position, at kpool - 1: the first such position
        // from start_pos on, then every kpool-th after it.
        if (pools > 0) {
          if (current_->HasVisionRope()) {
            CheckKernel(hy4_indexer_pool_batch_mrope(
                            st.iv, st.ig, l.indexer_kpool_ape.as<float>(),
                            l.indexer_kpool_norm.as<float>(),
                            st.pool + static_cast<std::size_t>(st.pool_count) *
                                          width,
                            first_end + 1 - kpool, pools, kpool, width, rot,
                            current_->DeviceRope(), theta, config_.rms_eps,
                            IndexerRingRows()),
                        "batch indexer pool");
          } else {
            CheckKernel(hy4_indexer_pool_batch(
                            st.iv, st.ig, l.indexer_kpool_ape.as<float>(),
                            l.indexer_kpool_norm.as<float>(),
                            st.pool + static_cast<std::size_t>(st.pool_count) *
                                          width,
                            first_end + 1 - kpool, pools, kpool, width, rot,
                            theta, config_.rms_eps, IndexerRingRows()),
                        "batch indexer pool");
          }
          st.pool_count += pools;
        }
        if (prefill_timing) {
          Check(hipEventRecord(idx_ev[1]), "indexer timing event 1");
        }
        if (sparse_batch) {
          // Every indexer stage runs once for the whole token chunk.
          if (fast < T && st.pool_count > 0) {
            const std::uint32_t sparse = T - fast;
            const bool gpu_idx_counts =
                use_fused_attn && !NoStep7() &&
                !Hy4FileExists("/tmp/hy4-no-step7-idx") &&
                std::getenv("HY4_DUMP_CELLS") == nullptr;
            if (gpu_idx_counts) {
              CheckKernel(hy4_indexer_fill_pool_counts(
                              b_idx_pool_counts_, start_pos + fast, sparse,
                              st.pool_count, kpool),
                          "indexer pool counts");
            } else {
              batch_pool_counts.resize(sparse);
              batch_cell_counts.resize(sparse);
              for (std::uint32_t i = 0; i < sparse; ++i) {
                const std::uint32_t pos = start_pos + fast + i;
                const std::uint32_t n_pool =
                    std::min<std::uint32_t>(st.pool_count, (pos + 1) / kpool);
                const std::uint32_t n_top = std::min(n_pool, max_pools);
                const std::uint32_t group_start = pos - (pos % kpool);
                const std::uint32_t group_cells = pos - group_start + 1;
                batch_pool_counts[i] = n_pool;
                batch_cell_counts[i] =
                    std::min(n_top * kpool + group_cells,
                             config_.indexer_top_k);
              }
              Check(hipMemcpy(b_idx_pool_counts_, batch_pool_counts.data(),
                              static_cast<std::size_t>(sparse) *
                                  sizeof(std::uint32_t),
                              hipMemcpyHostToDevice),
                    "indexer pool counts upload");
            }
            idx_alloc_ms += EnsureIndexerScores(
                static_cast<std::size_t>(sparse) * st.pool_count *
                sizeof(float));
            RopeTailTokens(
                *current_,
                b_idx_iq_ +
                    static_cast<std::size_t>(fast) * indexer_heads * width,
                sparse, indexer_heads, width, rot, start_pos + fast, theta,
                "batch indexer q rope");
            // A file /tmp/hy4-dump-idx-inputs holding <layer>:<chunk> makes
            // this chunk's selection on that layer write its inputs (the
            // queries, their weights and the pool rows) under
            // ~/gufo-ops/hy4/dump: for a study of how the scores lie over the
            // pools. The file is removed once read; a failure is a log line.
            if (std::FILE* f = std::fopen("/tmp/hy4-dump-idx-inputs", "r")) {
              unsigned dump_layer = 0, dump_chunk = 0;
              const bool read =
                  std::fscanf(f, "%u:%u", &dump_layer, &dump_chunk) == 2;
              std::fclose(f);
              if (read && dump_layer == il && dump_chunk != 0 &&
                  start_pos == dump_chunk * T) {
                std::remove("/tmp/hy4-dump-idx-inputs");
                try {
                  const std::string dir =
                      std::string(std::getenv("HOME") ? std::getenv("HOME")
                                                      : ".") +
                      "/gufo-ops/hy4/dump";
                  DumpBuffer(dir + "/idx-iq.bin",
                             b_idx_iq_ + static_cast<std::size_t>(fast) *
                                              indexer_heads * width,
                             static_cast<std::size_t>(sparse) * indexer_heads *
                                 width);
                  DumpBuffer(dir + "/idx-w.bin",
                             b_idx_weights_ + static_cast<std::size_t>(fast) *
                                                   indexer_heads,
                             static_cast<std::size_t>(sparse) * indexer_heads);
                  DumpBuffer(dir + "/idx-pool.bin", st.pool,
                             static_cast<std::size_t>(st.pool_count) * width);
                  if (std::FILE* m =
                          std::fopen((dir + "/idx-meta.txt").c_str(), "w")) {
                    std::fprintf(m,
                                 "layer %u\nstart_pos %u\nsparse %u\nheads "
                                 "%u\nwidth %u\npool_count %u\nkpool "
                                 "%u\nmax_pools %u\ntop_k %u\nweight_scale "
                                 "%.17g\n",
                                 il, start_pos + fast, sparse, indexer_heads,
                                 width, st.pool_count, kpool, max_pools,
                                 config_.indexer_top_k,
                                 1.0 / std::sqrt(static_cast<double>(
                                          width * indexer_heads)));
                    std::fclose(m);
                  }
                  std::fprintf(stderr,
                               "[idx-dump] layer %u, chunk %u: %u queries, %u "
                               "pool rows written\n",
                               il, dump_chunk, sparse, st.pool_count);
                } catch (const std::exception& error) {
                  std::fprintf(stderr, "idx dump failed: %s\n", error.what());
                }
              }
            }
            const bool use_f16pool = step5b_idx_f16pool_ && width == 128u &&
                                     st.pool_f16 != nullptr &&
                                     st.pool_norm != nullptr;
            const float idx_wscale =
                1.0F / std::sqrt(static_cast<float>(width * indexer_heads));
            if (use_f16pool) {
              SyncIndexerPoolF16(st, st.pool_count, width);
              CheckKernel(
                  hy4_indexer_select_batch_f16pool(
                      b_idx_iq_ + static_cast<std::size_t>(fast) *
                                      indexer_heads * width,
                      b_idx_weights_ +
                          static_cast<std::size_t>(fast) * indexer_heads,
                      st.pool, st.pool_f16, st.pool_norm, b_idx_pool_counts_,
                      sparse, st.pool_count, indexer_heads, width, idx_wscale,
                      max_pools, config_.indexer_top_k, kpool, start_pos + fast,
                      mask_cells, b_idx_scores_batch_, b_idx_selected_batch_,
                      b_mask_cells_ +
                          static_cast<std::size_t>(fast) * mask_cells),
                  "batch indexer selection");
            } else {
              CheckKernel(
                  hy4_indexer_select_batch(
                      b_idx_iq_ + static_cast<std::size_t>(fast) *
                                      indexer_heads * width,
                      b_idx_weights_ +
                          static_cast<std::size_t>(fast) * indexer_heads,
                      st.pool, b_idx_pool_counts_, sparse, st.pool_count,
                      indexer_heads, width, idx_wscale, max_pools,
                      config_.indexer_top_k, kpool, start_pos + fast,
                      mask_cells, b_idx_scores_batch_, b_idx_selected_batch_,
                      b_mask_cells_ +
                          static_cast<std::size_t>(fast) * mask_cells),
                  "batch indexer selection");
            }
            // HY4_DUMP_CELLS=<layer> writes the cells every sparse token of
            // the chunk's first pass selected, to measure how much
            // neighbouring tokens share. A failure here is only a log line:
            // nothing may throw into the pair's exchange sequence.
            if (const char* dump_cells = std::getenv("HY4_DUMP_CELLS")) {
              try {
                if (static_cast<std::uint32_t>(std::atoi(dump_cells)) == il &&
                    start_pos == 0 && sparse_batch && fast < T &&
                    batch_cell_counts.size() == T - fast) {
                  const std::uint32_t rows = T - fast;
                  std::vector<std::int32_t> cells(
                      static_cast<std::size_t>(rows) * mask_cells);
                  Check(hipMemcpy(cells.data(),
                                  b_mask_cells_ + static_cast<std::size_t>(fast) * mask_cells,
                                  cells.size() * sizeof(std::int32_t),
                                  hipMemcpyDeviceToHost),
                        "cells dump copy");
                  char path[160];
                  std::snprintf(path, sizeof(path),
                                "%s/gufo-ops/hy4/cells-L%u.bin",
                                std::getenv("HOME") ? std::getenv("HOME") : ".",
                                il);
                  if (std::FILE* fd = std::fopen(path, "wb")) {
                    const std::uint32_t header[3] = {rows, mask_cells,
                                                     kpool};
                    std::fwrite(header, sizeof(header), 1, fd);
                    std::fwrite(batch_cell_counts.data(),
                                sizeof(std::uint32_t), rows, fd);
                    std::fwrite(cells.data(), sizeof(std::int32_t),
                                cells.size(), fd);
                    std::fclose(fd);
                    std::fprintf(stderr, "[cells] layer %u: %u rows, %u cells each, first position %u\n", il, rows, mask_cells, start_pos + fast);
                  }
                }
              } catch (const std::exception& error) {
                std::fprintf(stderr, "[cells] dump failed: %s\n", error.what());
              } catch (...) {
                std::fprintf(stderr, "[cells] dump failed\n");
              }
            }
            if (layer_probes_) {
              Check(hipMemcpyAsync(
                        row_cells_ + static_cast<std::size_t>(il) * archive_cells_,
                        b_mask_cells_ + static_cast<std::size_t>(T - 1) * mask_cells,
                        mask_cells * sizeof(std::int32_t),
                        hipMemcpyDeviceToDevice, nullptr),
                    "row cells archive");
            }
          }
        } else {
          for (std::uint32_t t = 0; t < T; ++t) {
            const std::uint32_t pos = start_pos + t;
            const std::uint32_t group_start = pos - (pos % kpool);
            if (t < fast) continue;
            RopeTailTokens(*current_,
                           b_idx_iq_ + static_cast<std::size_t>(t) *
                                           indexer_heads * width,
                           1, indexer_heads, width, rot, pos, theta,
                           "batch indexer q rope");
            const std::uint32_t n_pool =
                std::min<std::uint32_t>(st.pool_count, (pos + 1) / kpool);
            std::uint32_t n_top = 0;
            if (n_pool > 0) {
              n_top = std::min(n_pool, max_pools);
              CheckKernel(
                  hy4_indexer_scores(
                      b_idx_iq_ + static_cast<std::size_t>(t) *
                                      indexer_heads * width,
                      b_idx_weights_ + static_cast<std::size_t>(t) *
                                           indexer_heads,
                      st.pool, n_pool, indexer_heads, width,
                      1.0F / std::sqrt(static_cast<float>(width *
                                                        indexer_heads)),
                      idx_scores_),
                  "batch indexer scores");
              CheckKernel(hy4_indexer_topk(idx_scores_, idx_used_,
                                           idx_selected_, n_pool, n_top),
                          "batch indexer topk");
            }
            const std::uint32_t group_cells = pos - group_start + 1;
            const std::uint32_t n_cells = std::min<std::uint32_t>(
                n_top * kpool + group_cells, config_.indexer_top_k);
            if (masked_tail) {
              CheckKernel(
                  hy4_indexer_cells_strided(
                      idx_selected_, n_top, kpool, group_start, pos,
                      b_mask_cells_ +
                          static_cast<std::size_t>(t - fast) * mask_cells,
                      n_cells, mask_cells),
                  "batch indexer cells");
            } else {
              CheckKernel(hy4_indexer_cells(idx_selected_, n_top, kpool,
                                            group_start, pos, idx_cells_,
                                            n_cells),
                          "batch indexer cells");
              CheckKernel(
                  hy4_mla_attention_cells_f16_buf(
                      b_q_abs_ + static_cast<std::size_t>(t) * l.heads *
                                      kv_width,
                      current_->kv_cache[il], l.attn_sinks.as<float>(), 1,
                      n_cells, idx_cells_, l.heads, kv_width,
                      config_.kv_lora_rank,
                      1.0F / std::sqrt(static_cast<float>(
                                 config_.key_length_mla)),
                      b_attn_heads_ + static_cast<std::size_t>(t) * l.heads *
                                          config_.kv_lora_rank,
                      scores_),
                  "batch indexed mla attention");
            }
          }
        }
        }
        if (prefill_timing) {
          Check(hipEventRecord(idx_ev[2]), "indexer timing event 2");
          idx_ev_split = true;
        }
        if (fast < T && (sparse_batch || masked_tail)) {
          CaptureDflyBatchSelections(*current_, il, T, fast, b_mask_cells_,
                                     mask_cells, sparse_batch);
        } else {
          // No selection exists: the drafter uses its full-prefix fallback.
          current_->dfly_tap_rows = 0;
        }
        const bool fused_attn =
            use_fused_attn && (sparse_batch || fast == T);
        const bool out_half_ok =
            !batch_mode && !nan_check && !Hy4DumpBatchLayers() &&
            !SlicedExchangeEligible(T, min_slice_out_rows) && up16_enabled_ &&
            T >= 128u && !NoStep7() && !NoStep7Proj() &&
            !Hy4FileExists("/tmp/hy4-no-wv-f16") &&
            !Hy4FileExists("/tmp/hy4-no-fused-attn-gate") &&
            l.wv_b.type == GgmlType::kQ8_0 &&
            l.attn_gate.type == GgmlType::kQ8_0 &&
            l.wo.type == GgmlType::kQ8_0 && layer_v_dim % 256u == 0u &&
            hidden % 256u == 0u;
        if (fused_attn) {
          // One fused kernel walks each token's own causal, windowed or
          // selected keys with FP32 online softmax; no score matrix is
          // materialised.  Tokens below the selection window ignore `sel`.
          if (out_half_ok || decode_heads_half_eligible) {
            CheckKernel(hy4_mla_prefill_f16_out_half(
                            b_q_abs_half_, current_->kv_cache[il], context_, 0,
                            static_cast<std::int32_t>(start_pos), 0,
                            fast < T ? b_mask_cells_ : nullptr, mask_cells,
                            l.attn_sinks.as<float>(),
                            1.0F / std::sqrt(static_cast<float>(
                                       config_.key_length_mla)),
                            b_attn_heads_, T, l.heads, kv_width,
                            config_.kv_lora_rank),
                        "fused mla prefill out_half");
            layer_heads_half = true;
          } else {
            CheckKernel(hy4_mla_prefill_f16(
                            b_q_abs_half_, current_->kv_cache[il], context_, 0,
                            static_cast<std::int32_t>(start_pos), 0,
                            fast < T ? b_mask_cells_ : nullptr, mask_cells,
                            l.attn_sinks.as<float>(),
                            1.0F / std::sqrt(static_cast<float>(
                                       config_.key_length_mla)),
                            b_attn_heads_, T, l.heads, kv_width,
                            config_.kv_lora_rank),
                        "fused mla prefill");
          }
        }
        if (!fused_attn && fast > 0) {
          batched_causal_attention(il, l, b_attn_heads_, fast, start_pos);
        }
        if (!fused_attn && sparse_batch && fast < T && !masked_tail) {
          const std::uint32_t sparse = T - fast;
          Check(hipMemcpy(b_cell_counts_, batch_cell_counts.data(),
                          static_cast<std::size_t>(sparse) *
                              sizeof(std::uint32_t),
                          hipMemcpyHostToDevice),
                "cell counts upload");
          // The sparse score scratch holds kScoreTokens rows; split the tail
          // so a large chunk never overruns it.
          const std::uint32_t score_cap =
              std::max<std::uint32_t>(config_.sliding_window, 2048);
          const std::uint64_t budget =
              static_cast<std::uint64_t>(kScoreTokens) * max_heads * score_cap;
          const float sparse_scale =
              1.0F / std::sqrt(static_cast<float>(config_.key_length_mla));
          std::uint32_t sdone = 0;
          while (sdone < sparse) {
            std::uint32_t len = sparse - sdone;
            while (len > 1) {
              const std::uint64_t need =
                  static_cast<std::uint64_t>(len) * l.heads * mask_cells;
              if (need <= budget) break;
              const std::uint32_t next = static_cast<std::uint32_t>(
                  budget / (static_cast<std::uint64_t>(l.heads) * mask_cells));
              len = (next >= 1 && next < len) ? next : 1;
            }
            const std::size_t off = static_cast<std::size_t>(fast + sdone);
            CheckKernel(
                hy4_mla_attention_cells_batch_f16_buf(
                    b_q_abs_ + off * l.heads * kv_width,
                    current_->kv_cache[il], l.attn_sinks.as<float>(), len,
                    mask_cells, b_mask_cells_ + off * mask_cells,
                    b_cell_counts_ + sdone, l.heads, kv_width,
                    config_.kv_lora_rank, sparse_scale,
                    b_attn_heads_ + off * l.heads * config_.kv_lora_rank,
                    b_scores_),
                "batch sparse mla attention");
            sdone += len;
          }
        }
        if (!fused_attn && masked_tail) {
          const std::uint32_t tail = T - fast;
          const std::uint32_t n_raw = start_pos + T;
          const std::int32_t* tail_cells =
              sparse_batch
                  ? b_mask_cells_ + static_cast<std::size_t>(fast) * mask_cells
                  : b_mask_cells_;
          CheckKernel(hy4_indexer_build_mask(tail_cells, tail, mask_cells,
                                             n_raw, b_key_mask_),
                      "batch indexer mask");
          // The scores scratch holds B*max_heads*max(sw,2048) floats; split the
          // tail so a long context never exceeds it.
          const std::uint32_t score_cap =
              std::max<std::uint32_t>(config_.sliding_window, 2048);
          const std::uint64_t budget =
              static_cast<std::uint64_t>(kScoreTokens) * max_heads *
              score_cap;
          const float masked_scale =
              1.0F / std::sqrt(static_cast<float>(config_.key_length_mla));
          std::uint32_t mdone = 0;
          while (mdone < tail) {
            std::uint32_t len = tail - mdone;
            while (len > 1) {
              const std::uint64_t need =
                  static_cast<std::uint64_t>(len) * l.heads * n_raw;
              if (need <= budget) break;
              const std::uint32_t next = static_cast<std::uint32_t>(
                  budget / (static_cast<std::uint64_t>(l.heads) * n_raw));
              len = (next >= 1 && next < len) ? next : 1;
            }
            const std::size_t off = static_cast<std::size_t>(fast + mdone);
            CheckKernel(hy4_attn_prefill_masked(
                            b_q_abs_ + off * l.heads * kv_width,
                            current_->kv_cache[il], l.attn_sinks.as<float>(),
                            len, n_raw, start_pos + fast + mdone,
                            b_key_mask_ + static_cast<std::size_t>(mdone) * n_raw,
                            l.heads, kv_width, config_.kv_lora_rank,
                            masked_scale, b_scores_,
                            b_attn_heads_ + off * l.heads *
                                                config_.kv_lora_rank,
                            nullptr),
                        "batch masked mla attention");
            mdone += len;
          }
        }
        }
        if (prefill_timing) {
          Check(hipEventRecord(idx_ev[3]), "indexer timing event 3");
          if (idx_ev_split) {
            indexer_events.push_back(
                {idx_ev[0], idx_ev[1], idx_ev[2], idx_ev[3]});
          } else {
            // A batched pass selects per token: no split to keep.
            for (const hipEvent_t ev : idx_ev) {
              if (ev != nullptr) {
                Check(hipEventDestroy(ev), "indexer event free");
              }
            }
          }
        }
        if (expert_timing) {
          ex_sync("attention timing sync");
          p_idx_ms += std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - p_attn0)
                          .count();
        }
      } else if (l.is_swa) {
        // Sliding-window layers run in 128-token query blocks.  Each block
        // sees one window plus its own span; the score scratch stays small
        // and the first tokens of a chunk keep their full lookback instead
        // of being masked out by a bare 512-row ring.
        constexpr std::uint32_t kSwaQueryBlock = 128;
        const std::uint32_t window = config_.sliding_window;
        const float mla_scale =
            1.0F / std::sqrt(static_cast<float>(config_.key_length_mla));
        if (tree_mode) {
          if (decode_heads_half_eligible) {
            CheckKernel(
                hy4_mla_prefill_tree_f16_out_half(
                    b_q_abs_half_, current_->kv_cache[il], tree_q_pos_dev_,
                    tree_anc_dev_, static_cast<std::int32_t>(start_pos),
                    cache_rows, 0, window, nullptr, 0,
                    l.attn_sinks.as<float>(), mla_scale, b_attn_heads_, T,
                    l.heads, kv_width, config_.kv_lora_rank),
                "tree swa prefill out_half");
            layer_heads_half = true;
          } else {
            CheckKernel(
                hy4_mla_prefill_tree_f16(
                    b_q_abs_half_, current_->kv_cache[il], tree_q_pos_dev_,
                    tree_anc_dev_, static_cast<std::int32_t>(start_pos),
                    cache_rows, 0, window, nullptr, 0,
                    l.attn_sinks.as<float>(), mla_scale, b_attn_heads_, T,
                    l.heads, kv_width, config_.kv_lora_rank),
                "tree swa prefill");
          }
        } else if (batch_mode) {
          if (use_mla_multi && state_runs.size() >= 2 &&
              T <= kBatchMetaMaxTokens &&
              batch_states_.size() <= kBatchMetaMaxStates) {
            const void* const* swa_kv_ptrs = nullptr;
            const std::uint32_t* swa_tok_state = nullptr;
            const std::int32_t* swa_q_pos = nullptr;
            std::uint32_t max_pos = 0;
            if (batch_kv_dev != nullptr) {
              swa_kv_ptrs =
                  const_cast<const void* const*>(batch_kv_dev->kv_by_layer[il]);
              swa_tok_state = batch_kv_dev->tok_state;
              swa_q_pos = batch_kv_dev->q_pos;
              max_pos = batch_kv_max_pos;
            } else {
              BatchLayerMeta* dmeta =
                  UploadMlaBatchMeta(il, tok_state, tok_pos, &max_pos);
              swa_kv_ptrs = dmeta->kv_by_state;
              swa_tok_state = dmeta->tok_state;
              swa_q_pos = dmeta->q_pos;
            }
            const std::uint32_t max_keys_hint =
                std::min<std::uint32_t>(window, max_pos + 1);
            if (decode_heads_half_eligible) {
              CheckKernel(
                  hy4_mla_prefill_f16_multi_out_half(
                      b_q_abs_half_, swa_kv_ptrs, swa_tok_state, swa_q_pos,
                      cache_rows, 0, window, nullptr, 0,
                      l.attn_sinks.as<float>(), mla_scale, b_attn_heads_, T,
                      l.heads, kv_width, config_.kv_lora_rank, max_keys_hint),
                  "batch fused swa prefill multi out_half");
              layer_heads_half = true;
            } else {
              CheckKernel(
                  hy4_mla_prefill_f16_multi(
                      b_q_abs_half_, swa_kv_ptrs, swa_tok_state, swa_q_pos,
                      cache_rows, 0, window, nullptr, 0,
                      l.attn_sinks.as<float>(), mla_scale, b_attn_heads_, T,
                      l.heads, kv_width, config_.kv_lora_rank, max_keys_hint),
                  "batch fused swa prefill multi");
            }
          } else if (use_fused_attn) {
            for (const auto& run : state_runs) {
              const std::uint32_t begin = run[0];
              const std::uint32_t rows = run[1] - begin;
              State& s = *batch_states_[run[2]];
              CheckKernel(hy4_mla_prefill_f16(
                              b_q_abs_half_ +
                                  static_cast<std::size_t>(begin) * l.heads *
                                      kv_width,
                              s.kv_cache[il], cache_rows, 0,
                              static_cast<std::int32_t>(tok_pos[begin]), window,
                              nullptr, 0, l.attn_sinks.as<float>(), mla_scale,
                              b_attn_heads_ +
                                  static_cast<std::size_t>(begin) * l.heads *
                                      config_.kv_lora_rank,
                              rows, l.heads, kv_width, config_.kv_lora_rank),
                          "batch fused swa prefill");
            }
          } else {
            for (std::uint32_t t = 0; t < T; ++t) {
              State& s = *batch_states_[tok_state[t]];
              CheckKernel(hy4_mla_prefill_f16(
                              b_q_abs_half_ + static_cast<std::size_t>(t) *
                                                  l.heads * kv_width,
                              s.kv_cache[il], cache_rows, 0,
                              static_cast<std::int32_t>(tok_pos[t]), window,
                              nullptr, 0, l.attn_sinks.as<float>(), mla_scale,
                              b_attn_heads_ + static_cast<std::size_t>(t) *
                                                  l.heads *
                                                  config_.kv_lora_rank,
                              1, l.heads, kv_width, config_.kv_lora_rank),
                          "batch fused swa prefill");
            }
          }
        } else if (use_fused_attn) {
          const bool swa_out_half =
              !batch_mode && !nan_check && !Hy4DumpBatchLayers() &&
              !SlicedExchangeEligible(T, min_slice_out_rows) && up16_enabled_ &&
              T >= 128u && !NoStep7() && !NoStep7Proj() &&
              !Hy4FileExists("/tmp/hy4-no-wv-f16") &&
              !Hy4FileExists("/tmp/hy4-no-fused-attn-gate") &&
              l.wv_b.type == GgmlType::kQ8_0 &&
              l.attn_gate.type == GgmlType::kQ8_0 &&
              l.wo.type == GgmlType::kQ8_0 && layer_v_dim % 256u == 0u &&
              hidden % 256u == 0u;
          if (swa_out_half || decode_heads_half_eligible) {
            CheckKernel(hy4_mla_prefill_f16_out_half(
                            b_q_abs_half_, current_->kv_cache[il], cache_rows,
                            0, static_cast<std::int32_t>(start_pos), window,
                            nullptr, 0, l.attn_sinks.as<float>(), mla_scale,
                            b_attn_heads_, T, l.heads, kv_width,
                            config_.kv_lora_rank),
                        "fused swa prefill out_half");
            layer_heads_half = true;
          } else {
            CheckKernel(hy4_mla_prefill_f16(
                            b_q_abs_half_, current_->kv_cache[il], cache_rows,
                            0, static_cast<std::int32_t>(start_pos), window,
                            nullptr, 0, l.attn_sinks.as<float>(), mla_scale,
                            b_attn_heads_, T, l.heads, kv_width,
                            config_.kv_lora_rank),
                        "fused swa prefill");
          }
        } else {
          for (std::uint32_t s0 = 0; s0 < T; s0 += kSwaQueryBlock) {
            const std::uint32_t qt = std::min(kSwaQueryBlock, T - s0);
            const std::uint32_t n_all =
                std::min<std::uint32_t>(start_pos + s0 + qt, cache_rows);
            const std::uint32_t cs_all = start_pos + s0 + qt - n_all;
            const std::uint32_t q_first = start_pos + s0;
            const std::uint32_t lower =
                window != 0 && q_first + 1 > window ? q_first + 1 - window : 0;
            const std::uint32_t skip = lower > cs_all ? lower - cs_all : 0;
            CheckKernel(hy4_mla_attention_ring_f16_buf(
                            b_q_abs_ + static_cast<std::size_t>(s0) * l.heads *
                                            kv_width,
                            current_->kv_cache[il], l.attn_sinks.as<float>(),
                            qt, n_all - skip, q_first, cs_all + skip, l.heads,
                            kv_width, config_.kv_lora_rank, window, cache_rows,
                            mla_scale,
                            b_attn_heads_ + static_cast<std::size_t>(s0) *
                                                l.heads * config_.kv_lora_rank,
                            b_scores_),
                        "batch swa attention");
          }
        }
      } else {
        if (tree_mode) {
          CheckKernel(
              hy4_mla_prefill_tree_f16(
                  b_q_abs_half_, current_->kv_cache[il], tree_q_pos_dev_,
                  tree_anc_dev_, static_cast<std::int32_t>(start_pos), context_,
                  0, 0, nullptr, 0, l.attn_sinks.as<float>(),
                  1.0F / std::sqrt(static_cast<float>(config_.key_length_mla)),
                  b_attn_heads_, T, l.heads, kv_width, config_.kv_lora_rank),
              "tree dense prefill");
        } else if (batch_mode) {
          const float mla_scale =
              1.0F / std::sqrt(static_cast<float>(config_.key_length_mla));
          if (use_fused_attn) {
            for (const auto& run : state_runs) {
              const std::uint32_t begin = run[0];
              const std::uint32_t rows = run[1] - begin;
              State& s = *batch_states_[run[2]];
              CheckKernel(hy4_mla_prefill_f16(
                              b_q_abs_half_ +
                                  static_cast<std::size_t>(begin) * l.heads *
                                      kv_width,
                              s.kv_cache[il], cache_rows, 0,
                              static_cast<std::int32_t>(tok_pos[begin]), 0,
                              nullptr, 0, l.attn_sinks.as<float>(), mla_scale,
                              b_attn_heads_ +
                                  static_cast<std::size_t>(begin) * l.heads *
                                      config_.kv_lora_rank,
                              rows, l.heads, kv_width, config_.kv_lora_rank),
                          "batch fused dense prefill");
            }
          } else {
            for (std::uint32_t t = 0; t < T; ++t) {
              State& s = *batch_states_[tok_state[t]];
              CheckKernel(hy4_mla_prefill_f16(
                              b_q_abs_half_ + static_cast<std::size_t>(t) *
                                                  l.heads * kv_width,
                              s.kv_cache[il], cache_rows, 0,
                              static_cast<std::int32_t>(tok_pos[t]), 0,
                              nullptr, 0, l.attn_sinks.as<float>(), mla_scale,
                              b_attn_heads_ + static_cast<std::size_t>(t) *
                                                  l.heads *
                                                  config_.kv_lora_rank,
                              1, l.heads, kv_width, config_.kv_lora_rank),
                          "batch fused dense prefill");
            }
          }
        } else if (use_fused_attn) {
          CheckKernel(hy4_mla_prefill_f16(
                          b_q_abs_half_, current_->kv_cache[il], cache_rows, 0,
                          static_cast<std::int32_t>(start_pos), 0, nullptr, 0,
                          l.attn_sinks.as<float>(),
                          1.0F / std::sqrt(static_cast<float>(
                                     config_.key_length_mla)),
                          b_attn_heads_, T, l.heads, kv_width,
                          config_.kv_lora_rank),
                      "fused dense prefill");
        } else {
          batched_causal_attention(il, l, b_attn_heads_, T, start_pos);
        }
      }
      if (expert_timing) {
        ex_sync("attention timing sync");
        const double span = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - p_attn0)
                                .count();
        if (l.is_swa) {
          p_swa_ms += span;
        } else if (!l.owns_indexer) {
          p_dense_ms += span;
        }
      }

      if (prefill_timing) {
        Check(hipEventRecord(pf_ev[3]), "prefill event 3");
      }
      if (Hy4DumpBatchLayers()) {
        Check(hipDeviceSynchronize(), "batch attn heads sync");
        char path[128];
        std::snprintf(path, sizeof(path), "/tmp/hy4-batch-heads%u.bin", il);
        FILE* fd = std::fopen(path, "wb");
        if (fd != nullptr) {
          std::fwrite(b_attn_heads_, sizeof(float),
                      static_cast<std::size_t>(T) * l.heads *
                          config_.kv_lora_rank, fd);
          std::fclose(fd);
        }
      }
      if (nan_check) {
        const std::uint32_t rows = NanProbeRows(T, il, 10);
        const std::size_t first = static_cast<std::size_t>(T - rows);
        const std::size_t width = static_cast<std::size_t>(l.heads) *
                                  config_.kv_lora_rank;
        NanProbe(il * kNanProbes + 10, b_attn_heads_ + first * width,
                 static_cast<std::uint32_t>(rows * width));
        Check(hipMemcpyAsync(
                  row_heads_ + static_cast<std::size_t>(il) * archive_heads_ *
                                    config_.kv_lora_rank,
                  b_attn_heads_ + static_cast<std::size_t>(T - 1) * width,
                  width * sizeof(float),
                  hipMemcpyDeviceToDevice, nullptr),
              "row heads archive");
      }
      // End Window W1 before starting this layer's kArAttnOut exchange.
      drain_eng_window();

      float* ffn_post_in = b_ffn_out_;
      auto pf_ffn0 = std::chrono::steady_clock::now();
      const std::uint32_t pipe_chunk_rows =
          ArChunkFloats() % hidden == 0 ? ArChunkFloats() / hidden : 0u;
      const bool use_half_pipe =
          step7_pipe && !l.dense_ffn && up16_enabled_ && norm_f16 != nullptr &&
          hc_reduce_norm_fused && hc_post_mix_fused && hc_fused &&
          pipe_chunk_rows >= 1024u && T >= 1024u &&
          T <= 2u * pipe_chunk_rows && hidden % 256u == 0u &&
          layer_v_dim % 256u == 0u && l.attn_gate.type == GgmlType::kQ8_0 &&
          l.wo.type == GgmlType::kQ8_0 && l.gate_exps.type == GgmlType::kQ4_K &&
          l.up_exps.type == GgmlType::kQ4_K &&
          (l.down_exps.type == GgmlType::kQ6_K ||
           l.down_exps.type == GgmlType::kQ4_K) &&
          use_wmma && use_f16_experts &&
          std::getenv("HY4_DUMP_BATCH_EXPERT") == nullptr &&
          std::getenv("HY4_DUMP_BATCH_MOE") == nullptr;

      if (use_half_pipe) {
        const std::uint32_t T0 = std::min<std::uint32_t>(
            pipe_chunk_rows, ((T + 1u) / 2u + 127u) & ~127u);
        const std::uint32_t T1 = T - T0;
        const bool half0 = UseArF16(
            kArAttnOut,
            static_cast<std::uint32_t>(std::min<std::size_t>(
                static_cast<std::size_t>(T0) * hidden, std::size_t(1) << 20)));
        const bool half1 = UseArF16(
            kArAttnOut,
            static_cast<std::uint32_t>(std::min<std::size_t>(
                static_cast<std::size_t>(T1) * hidden, std::size_t(1) << 20)));
        ArmArProfile();
        if (!ar_samples_.empty()) DrainArProfile();
        std::array<Communicator::QueuedPartial, 2> q_attn{};
        std::array<std::array<hipEvent_t, 4>, 2> prof_attn{};
        for (auto& p : prof_attn) p.fill(nullptr);

        // H0 attn.out -> StartSliced(H0) -> H1 attn.out -> FinishSliced(H0) ->
        // StartSliced(H1).
        ProjectAttnOutRows(l, T0, 0u, 0u, 0u, hidden, layer_v_dim, v_head,
                           b_norm_, nullptr, norm_f16, true);
        StartSliced(b_attn_out_, T0 * hidden, &q_attn[0], half0,
                    prof_attn[0].data());

        const std::size_t h1_off = static_cast<std::size_t>(T0) * hidden;
        const std::size_t v1_off = static_cast<std::size_t>(T0) * layer_v_dim;
        const std::size_t heads1_off =
            static_cast<std::size_t>(T0) * l.heads * config_.kv_lora_rank;
        const void* attn_norm_f16_h1 =
            static_cast<const void*>(static_cast<const __half*>(norm_f16) +
                                     h1_off);
        ProjectAttnOutRows(l, T1, h1_off, v1_off, heads1_off, hidden,
                           layer_v_dim, v_head, b_norm_, nullptr,
                           attn_norm_f16_h1, true);
        FinishSliced(q_attn[0], b_attn_out_, T0 * hidden, half0, kArAttnOut,
                     prof_attn[0].data());
        StartSliced(b_attn_out_ + h1_off, T1 * hidden, &q_attn[1], half1,
                    prof_attn[1].data());

        const std::uint32_t latent = config_.expert_latent;
        const std::uint32_t used = config_.experts_used;
        const std::uint32_t local_ff = plan_.experts.ff_count;
        const float clamp =
            il < config_.swiglu_clamp_exp.size()
                ? config_.swiglu_clamp_exp[il]
                : 0.0F;
        const DeviceTensor router_eff =
            MaybeMirrorF32AsQ8(RouterFor(l, T), config_.num_experts, T, hidden);

        const auto run_router_rdown_slice = [&](std::uint32_t row0,
                                                std::uint32_t rows) {
          const void* nf16 = static_cast<const void*>(
              static_cast<const __half*>(b_norm_f16_) +
              static_cast<std::size_t>(row0) * hidden);
          float* r_logits = b_router_logits_ +
                            static_cast<std::size_t>(row0) * config_.num_experts;
          float* r_in = b_routed_in_ + static_cast<std::size_t>(row0) * latent;
          DenseMatmulN(router_eff,
                       b_norm_ + static_cast<std::size_t>(row0) * hidden,
                       r_logits, config_.num_experts, rows, hidden, nullptr,
                       nf16);
          DenseMatmulN(l.routed_down,
                       b_norm_ + static_cast<std::size_t>(row0) * hidden,
                       r_in, latent, rows, hidden, nullptr, nf16);
          CheckKernel(
              hy4_router_topk(
                  r_logits,
                  l.router_bias.empty() ? nullptr : l.router_bias.as<float>(),
                  rows, config_.num_experts, used, config_.expert_weights_scale,
                  b_selected_ + static_cast<std::size_t>(row0) * used,
                  b_router_weights_ + static_cast<std::size_t>(row0) * used),
              "batch router slice");
          qrocm::NarrowActivations(
              r_in, moe_x_half_ + static_cast<std::size_t>(row0) * latent,
              false, static_cast<std::size_t>(rows) * latent, nullptr);
        };

        const auto run_shared_slice = [&](std::uint32_t row0,
                                          std::uint32_t rows) {
          const void* nf16 = static_cast<const void*>(
              static_cast<const __half*>(b_norm_f16_) +
              static_cast<std::size_t>(row0) * hidden);
          float* sh_mid =
              b_shared_mid_ + static_cast<std::size_t>(row0) * config_.expert_ff;
          float* sh_out =
              b_shared_out_ + static_cast<std::size_t>(row0) * hidden;
          if (rows >= 128u && l.down_shexp.type == GgmlType::kQ8_0 &&
              config_.expert_ff % 256 == 0 &&
              !Hy4FileExists("/tmp/hy4-no-dual-swiglu") &&
              gufo::hip::TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
                  l.gate_shexp.type, l.up_shexp.type, l.gate_shexp.data,
                  l.up_shexp.data, nf16, sh_mid, rows, config_.expert_ff,
                  hidden, nullptr)) {
            gufo::hip::LaunchBatchedQuantGEMMFp16(
                l.down_shexp.type, l.down_shexp.data, sh_mid, sh_out, rows,
                hidden, config_.expert_ff, nullptr);
          } else {
            float* sh_gate = b_shared_gate_ +
                             static_cast<std::size_t>(row0) * config_.expert_ff;
            float* sh_up = b_shared_up_ +
                           static_cast<std::size_t>(row0) * config_.expert_ff;
            DenseMatmulN(l.gate_shexp,
                         b_norm_ + static_cast<std::size_t>(row0) * hidden,
                         sh_gate, config_.expert_ff, rows, hidden, nullptr,
                         nf16);
            DenseMatmulN(l.up_shexp,
                         b_norm_ + static_cast<std::size_t>(row0) * hidden,
                         sh_up, config_.expert_ff, rows, hidden, nullptr, nf16);
            CheckKernel(hy4_swiglu_clamp(
                            sh_gate, sh_up, sh_mid, rows * config_.expert_ff,
                            std::numeric_limits<float>::infinity()),
                        "batch shared swiglu slice");
            DenseMatmulN(l.down_shexp, sh_mid, sh_out, hidden, rows,
                         config_.expert_ff);
          }
        };

        // Overlap H0 post-attn norms + H0 router/rdown + H0 shared_expert under
        // H1's kArAttnOut RDMA wire transfer!
        CheckKernel(hy4_rms_norm(b_attn_out_, l.attn_post_norm.as<float>(),
                                 b_attn_out_, T0, hidden, config_.rms_eps),
                    "batch attn post norm h0");
        CheckKernel(hy4_hc_post_norm_mix(
                        b_hc_state_, b_attn_out_, b_hc_post_,
                        l.hc_ffn_fn.as<float>(), b_hc_next_, b_hc_mixes_, hc,
                        hidden, T0, 2 * hc, config_.rms_eps),
                    "batch hc attn post mix h0");
        CheckKernel(hy4_hc_mix_batch(b_hc_mixes_, l.hc_ffn_scale.as<float>(),
                                     l.hc_ffn_base.as<float>(), hc, T0,
                                     config_.hc_magnitude, config_.hc_eps,
                                     b_hc_pre_, b_hc_post_),
                    "batch hc ffn mix h0");
        CheckKernel(hy4_hc_reduce_norm(b_hc_next_, b_hc_pre_,
                                       l.ffn_norm.as<float>(), b_norm_, hc,
                                       hidden, T0, config_.rms_eps),
                    "batch hc ffn reduce norm h0");
        gufo::hip::LaunchFloatToFp16(
            b_norm_, b_norm_f16_, static_cast<std::size_t>(T0) * hidden,
            nullptr);
        run_router_rdown_slice(0u, T0);
        run_shared_slice(0u, T0);

        FinishSliced(q_attn[1], b_attn_out_ + h1_off, T1 * hidden, half1,
                     kArAttnOut, prof_attn[1].data());
        if (prefill_timing) {
          Check(hipEventRecord(pf_ev[4]), "prefill event 4");
          pf_attn_ms += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - pf_attn0)
                            .count();
        }
        pf_ffn0 = std::chrono::steady_clock::now();

        // Window W2: stage up to 2 slices of the upcoming Engram layer to fly
        // across USB4 RDMA during H1 norms/router and full-T Routed MoE!
        advance_eng_window(2u);

        const std::size_t hc1_off = static_cast<std::size_t>(T0) * hc * hidden;
        CheckKernel(hy4_rms_norm(b_attn_out_ + h1_off,
                                 l.attn_post_norm.as<float>(),
                                 b_attn_out_ + h1_off, T1, hidden,
                                 config_.rms_eps),
                    "batch attn post norm h1");
        CheckKernel(hy4_hc_post_norm_mix(
                        b_hc_state_ + hc1_off, b_attn_out_ + h1_off,
                        b_hc_post_ + static_cast<std::size_t>(T0) * hc,
                        l.hc_ffn_fn.as<float>(), b_hc_next_ + hc1_off,
                        b_hc_mixes_ + static_cast<std::size_t>(T0) * 2 * hc, hc,
                        hidden, T1, 2 * hc, config_.rms_eps),
                    "batch hc attn post mix h1");
        std::swap(b_hc_state_, b_hc_next_);
        CheckKernel(hy4_hc_mix_batch(
                        b_hc_mixes_ + static_cast<std::size_t>(T0) * 2 * hc,
                        l.hc_ffn_scale.as<float>(), l.hc_ffn_base.as<float>(),
                        hc, T1, config_.hc_magnitude, config_.hc_eps,
                        b_hc_pre_ + static_cast<std::size_t>(T0) * hc,
                        b_hc_post_ + static_cast<std::size_t>(T0) * hc),
                    "batch hc ffn mix h1");
        CheckKernel(hy4_hc_reduce_norm(
                        b_hc_state_ + hc1_off,
                        b_hc_pre_ + static_cast<std::size_t>(T0) * hc,
                        l.ffn_norm.as<float>(), b_norm_ + h1_off, hc, hidden,
                        T1, config_.rms_eps),
                    "batch hc ffn reduce norm h1");
        gufo::hip::LaunchFloatToFp16(
            b_norm_ + h1_off, static_cast<__half*>(b_norm_f16_) + h1_off,
            static_cast<std::size_t>(T1) * hidden, nullptr);
        run_router_rdown_slice(T0, T1);
        if (prefill_timing) {
          Check(hipEventRecord(pf_ev[5]), "prefill event 5");
        }

        const std::size_t slots = static_cast<std::size_t>(T) * used;
        const bool coal_moe =
            !NoStep7Moe() && !Hy4FileExists("/tmp/hy4-host-moe-tiles");
        const std::uint32_t tile_slots = 128u;
        const std::uint32_t gpu_max_tiles = static_cast<std::uint32_t>(
            std::min<std::size_t>(slots,
                                  static_cast<std::size_t>(config_.num_experts) +
                                      slots / tile_slots));
        qrocm::ExpertCounts(b_selected_, moe_counts_, T, config_.num_experts,
                            used, nullptr);
        if (hy4_f16_routed_tiles_gpu_sized(moe_counts_, config_.num_experts,
                                           tile_slots, moe_tiles_,
                                           gpu_max_tiles, nullptr) != 0) {
          throw std::runtime_error("routed f16 gpu tiles failed");
        }
        qrocm::RoutedCompact(b_selected_, moe_counts_, moe_pad_bounds_,
                             moe_cursors_, moe_rows_token_, moe_rows_slot_, T,
                             used, config_.num_experts, nullptr);
        const std::uint64_t expert_bytes_gu =
            static_cast<std::uint64_t>(latent / 256) * 144 * local_ff;
        const std::uint64_t down_block_bytes =
            l.down_exps.type == GgmlType::kQ6_K ? 210u : 144u;
        const std::uint64_t expert_bytes_dn =
            static_cast<std::uint64_t>(local_ff / 256) * down_block_bytes *
            latent;
        if (coal_moe) {
          if (hy4_f16_routed_coalesced(
                  static_cast<int>(l.gate_exps.type), l.gate_exps.data,
                  l.up_exps.data, expert_bytes_gu, moe_x_half_, used,
                  moe_rows_slot_, moe_pad_bounds_, moe_tiles_, gpu_max_tiles,
                  nullptr, clamp > 1e-6F ? clamp : 0.0F, moe_up_half_, local_ff,
                  latent, /*out_half=*/1, nullptr) != 0) {
            throw std::runtime_error("routed f16 coalesced pair failed");
          }
          if (hy4_f16_routed_coalesced(
                  static_cast<int>(l.down_exps.type), l.down_exps.data, nullptr,
                  expert_bytes_dn, moe_up_half_, 1, moe_rows_slot_,
                  moe_pad_bounds_, moe_tiles_, gpu_max_tiles, nullptr, 0.0F,
                  b_expert_down_, latent, local_ff, /*out_half=*/1,
                  nullptr) != 0) {
            throw std::runtime_error("routed f16 coalesced down failed");
          }
          CheckKernel(hy4_moe_weighted_sum_f16(
                          b_expert_down_, b_router_weights_, b_moe_latent_, T,
                          used, latent),
                      "batch expert weighted sum f16");
        } else {
          if (hy4_f16_routed(
                  static_cast<int>(l.gate_exps.type), l.gate_exps.data,
                  l.up_exps.data, expert_bytes_gu, moe_x_half_, used,
                  moe_rows_slot_, moe_pad_bounds_, moe_tiles_, gpu_max_tiles,
                  nullptr, clamp > 1e-6F ? clamp : 0.0F, moe_up_half_, local_ff,
                  latent, nullptr) != 0 ||
              hy4_f16_routed(
                  static_cast<int>(l.down_exps.type), l.down_exps.data, nullptr,
                  expert_bytes_dn, moe_up_half_, 1, moe_rows_slot_,
                  moe_pad_bounds_, moe_tiles_, gpu_max_tiles, nullptr, 0.0F,
                  b_expert_down_, latent, local_ff, nullptr) != 0) {
            throw std::runtime_error("routed f16 pipe fallback failed");
          }
          CheckKernel(hy4_moe_weighted_sum(b_expert_down_, b_router_weights_,
                                           b_moe_latent_, T, used, latent),
                      "batch expert weighted sum");
        }

        // End Window W2 before starting kArLatent.
        drain_eng_window();

        std::vector<Communicator::QueuedPartial> latent_ar;
        std::vector<std::uint32_t> latent_offset, latent_count;
        std::vector<std::uint8_t> latent_half;
        std::vector<std::array<hipEvent_t, 4>> latent_profile;
        ArmArProfile();
        if (!ar_samples_.empty()) DrainArProfile();
        const std::uint32_t latent_floats = T * latent;
        const std::uint32_t chunk_floats =
            std::min(ArChunkFloats(), 24u << 20);
        for (std::uint32_t offset = 0; offset < latent_floats;
             offset += chunk_floats) {
          const std::uint32_t chunk =
              std::min(chunk_floats, latent_floats - offset);
          const bool half = UseArF16(kArLatent, chunk);
          latent_offset.push_back(offset);
          latent_count.push_back(chunk);
          latent_half.push_back(half ? 1 : 0);
          latent_ar.emplace_back();
          latent_profile.emplace_back();
          latent_profile.back().fill(nullptr);
          StartSliced(b_moe_latent_ + offset, chunk, &latent_ar.back(), half,
                      latent_profile.back().data());
        }

        // Overlap H1 shared_expert under kArLatent RDMA wire transfer!
        run_shared_slice(T0, T1);

        for (std::size_t k = 0; k < latent_ar.size(); ++k) {
          FinishSliced(latent_ar[k], b_moe_latent_ + latent_offset[k],
                       latent_count[k], latent_half[k] != 0, kArLatent,
                       latent_profile[k].data());
        }
        if (!NoStep7Proj() && latent % 256 == 0 &&
            (l.routed_up.type == GgmlType::kQ8_0 ||
             l.routed_up.type == GgmlType::kQ4_K ||
             l.routed_up.type == GgmlType::kQ6_K)) {
          const std::size_t lat_bytes =
              static_cast<std::size_t>(T) * latent * sizeof(__half);
          if (lat_bytes > dense_x_f16_cap_) {
            if (dense_x_f16_ != nullptr) {
              Check(hipFree(dense_x_f16_), "free dense f16");
            }
            Check(hipMalloc(&dense_x_f16_, lat_bytes), "alloc dense f16");
            dense_x_f16_cap_ = lat_bytes;
          }
          gufo::hip::LaunchFloatToFp16(
              b_moe_latent_, dense_x_f16_,
              static_cast<std::size_t>(T) * latent, nullptr);
          gufo::hip::LaunchBatchedQuantGEMMResidualFp16(
              l.routed_up.type, l.routed_up.data, dense_x_f16_, b_shared_out_,
              T, hidden, latent, nullptr);
          ffn_post_in = b_shared_out_;
        } else {
          DenseMatmulN(l.routed_up, b_moe_latent_, b_ffn_out_, hidden, T,
                       latent);
          CheckKernel(hy4_add_rows(b_ffn_out_, b_shared_out_, T * hidden),
                      "batch shared add");
        }
      } else {
      // Row by row when nothing wants the whole pass laid out at once: the
      // probes, the gate and the timings read the full buffers.
      const bool step9_attn_ffn = step9_hc_ok && hc_fused;
      const void* attn_peer = nullptr;
      int attn_peer_mode = 0;
      const bool slice_out = SlicedExchangeEligible(T, min_slice_out_rows);
      const bool single_heads_half =
          !batch_mode && !nan_check && !Hy4DumpBatchLayers() && !slice_out &&
          use_fused_attn && up16_enabled_ && T >= 128u && !NoStep7() &&
          !NoStep7Proj() && !Hy4FileExists("/tmp/hy4-no-wv-f16") &&
          !Hy4FileExists("/tmp/hy4-no-fused-attn-gate") &&
          l.wv_b.type == GgmlType::kQ8_0 &&
          l.attn_gate.type == GgmlType::kQ8_0 && l.wo.type == GgmlType::kQ8_0 &&
          layer_v_dim % 256u == 0u && hidden % 256u == 0u &&
          (l.is_swa ||
           (l.owns_indexer && std::getenv("HY4_NO_INDEXER") == nullptr &&
            ((std::getenv("HY4_NO_SPARSE_BATCH") == nullptr &&
              !Hy4FileExists("/tmp/hy4-no-sparse")) ||
             start_pos + T <=
                 std::max<std::uint32_t>(
                     1u, config_.indexer_top_k / config_.indexer_kpool -
                             (config_.indexer_select_tail ? 1u : 0u)) *
                     config_.indexer_kpool)));
      if (slice_out) {
        ProjectOutSliced(l, T, hidden, layer_v_dim, v_head, b_norm_, norm_f16);
      } else {
        if (!nan_check) {
          ProjectAttnOutRows(l, T, 0, 0, 0, hidden, layer_v_dim, v_head, b_norm_,
                             norm_q8, norm_f16, true,
                             layer_heads_half || single_heads_half);
        } else {
      CheckKernel(hy4_apply_wv(b_attn_heads_, l.wv_b.data, T, l.heads,
                               config_.kv_lora_rank, v_head, b_attn_proj_),
                  "batch apply wv");
      if (nan_check) {
        const std::uint32_t rows = NanProbeRows(T, il, 11);
        const std::size_t first = static_cast<std::size_t>(T - rows);
        NanProbe(il * kNanProbes + 11,
                 b_attn_proj_ + first * layer_v_dim, rows * layer_v_dim);
      }
      if (up16_enabled_ && T >= 128 && !nan_check && norm_f16 != nullptr &&
          layer_v_dim % 256 == 0 && hidden % 256 == 0 &&
          l.attn_gate.type == GgmlType::kQ8_0 &&
          l.wo.type == GgmlType::kQ8_0 &&
          !Hy4FileExists("/tmp/hy4-no-fused-attn-gate")) {
        gufo::hip::LaunchBatchedQuantGEMMAttnGateFp16(
            l.attn_gate.type, l.attn_gate.data, norm_f16, b_attn_proj_,
            b_attn_gate_, T, layer_v_dim, hidden, nullptr);
        gufo::hip::LaunchBatchedQuantGEMMFp16(
            l.wo.type, l.wo.data, b_attn_gate_, b_attn_out_, T, hidden,
            layer_v_dim, nullptr);
      } else {
        DenseMatmulN(l.attn_gate, b_norm_, b_attn_gate_, layer_v_dim, T, hidden,
                     norm_q8, norm_f16);
        CheckKernel(hy4_sigmoid_mul(b_attn_proj_, b_attn_gate_, T * layer_v_dim),
                    "batch attn gate");
        if (nan_check) {
          const std::uint32_t rows = NanProbeRows(T, il, 12);
          const std::size_t first = static_cast<std::size_t>(T - rows);
          NanProbe(il * kNanProbes + 12,
                   b_attn_proj_ + first * layer_v_dim, rows * layer_v_dim);
        }
        DenseMatmulN(l.wo, b_attn_proj_, b_attn_out_, hidden, T, layer_v_dim);
      }
      }
      if (nan_check) {
        const std::uint32_t rows = NanProbeRows(T, il, 7);
        NanProbe(il * kNanProbes + 7,
                 b_attn_out_ + static_cast<std::size_t>(T - rows) * hidden,
                 rows * hidden);
        Check(hipMemcpyAsync(row_out_ + static_cast<std::size_t>(il) * hidden,
                             b_attn_out_ + static_cast<std::size_t>(T - 1) * hidden,
                             hidden * sizeof(float),
                             hipMemcpyDeviceToDevice, nullptr),
              "row output archive");
      }
      if (tp_attn_) {
        if (step9_attn_ffn &&
            AllReduceDeferAdd(b_attn_out_, T * hidden, kArAttnOut, &attn_peer,
                              &attn_peer_mode)) {
        } else if (expert_timing) {
          const auto ar0 = std::chrono::steady_clock::now();
          AllReduce(b_attn_out_, T * hidden, kArAttnOut);
          ex_sync("ar timing sync");
          p_ar_attn_ms += std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - ar0)
                              .count();
        } else {
          AllReduce(b_attn_out_, T * hidden, kArAttnOut);
        }
      }
      }
      if (step9_attn_ffn) {
        void* out_f16 =
            (T >= 9u && up16_enabled_ && hidden % 256u == 0u)
                ? EnsureFp16Buf(&b_norm_f16_, &b_norm_f16_cap_,
                                static_cast<std::size_t>(T) * hidden)
                : nullptr;
        CheckKernel(
            hy4_hc_step_fused_f16(
                b_hc_state_, b_attn_out_, attn_peer, attn_peer_mode,
                l.attn_post_norm.as<float>(), b_hc_post_,
                l.hc_ffn_fn.as<float>(), l.hc_ffn_scale.as<float>(),
                l.hc_ffn_base.as<float>(), l.ffn_norm.as<float>(), b_hc_state_,
                b_hc_pre_, b_hc_post_, b_norm_, out_f16, hc, hidden, T,
                config_.rms_eps, config_.hc_magnitude, config_.hc_eps),
            "batch hc attn->ffn step9");
        norm_f16 = out_f16;
        pf_ffn0 = std::chrono::steady_clock::now();
        if (!eng_async.active && eng_async.job_cursor < eng_jobs.size() &&
            il == eng_jobs[eng_async.job_cursor].start_il &&
            eng_jobs[eng_async.job_cursor].start_w2) {
          begin_eng_async(eng_jobs[eng_async.job_cursor].target_il);
        }
        advance_eng_window(2u);
      } else {
        CheckKernel(hy4_rms_norm(b_attn_out_, l.attn_post_norm.as<float>(),
                                 b_attn_out_, T, hidden, config_.rms_eps),
                    "batch attn post norm");
        if (Hy4DumpBatchLayers()) {
          Check(hipDeviceSynchronize(), "batch attn out sync");
          char path[128];
          std::snprintf(path, sizeof(path), "/tmp/hy4-batch-attnout%u.bin", il);
          FILE* fd = std::fopen(path, "wb");
          if (fd != nullptr) {
            std::fwrite(b_attn_out_, sizeof(float),
                        static_cast<std::size_t>(T) * hidden, fd);
            std::fclose(fd);
          }
        }
        // The post update and the FFN block's mixes in one pass; the mixes
        // need the FFN block's mix vectors, so only with the fused path.
        const bool attn_post_mix = hc_post_mix_fused && hc_fused;
        if (attn_post_mix) {
          CheckKernel(hy4_hc_post_norm_mix(
                          b_hc_state_, b_attn_out_, b_hc_post_,
                          l.hc_ffn_fn.as<float>(), b_hc_next_, b_hc_mixes_, hc,
                          hidden, T, 2 * hc, config_.rms_eps),
                      "batch hc attn post mix");
        } else {
          CheckKernel(hy4_hc_post_batch(b_hc_state_, b_attn_out_, b_hc_post_,
                                        hc, hidden, T, b_hc_next_),
                      "batch hc attn post");
        }
        std::swap(b_hc_state_, b_hc_next_);
        if (ltrace) {
          LogLayerTrace("ltrace-attn", "chunk", trace_u_pos, T, il,
                        b_hc_state_ +
                            static_cast<std::size_t>(trace_row) * hc * hidden,
                        hc * hidden);
        }
        if (nan_check) {
          const std::size_t out_first =
              static_cast<std::size_t>(T - NanProbeRows(T, il, 0));
          NanProbe(il * kNanProbes, b_attn_out_ + out_first * hidden,
                   hidden * (T - out_first));
          const std::size_t state_first =
              static_cast<std::size_t>(T - NanProbeRows(T, il, 1));
          NanProbe(il * kNanProbes + 1, b_hc_state_ + state_first * hc * hidden,
                   hc * hidden * (T - state_first));
        }
        if (prefill_timing) {
          Check(hipDeviceSynchronize(), "prefill attn timing sync");
          Check(hipEventRecord(pf_ev[4]), "prefill event 4");
          pf_attn_ms += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - pf_attn0)
                            .count();
        }

        // FFN hyper-connection.
        pf_ffn0 = std::chrono::steady_clock::now();
        if (!eng_async.active && eng_async.job_cursor < eng_jobs.size() &&
            il == eng_jobs[eng_async.job_cursor].start_il &&
            eng_jobs[eng_async.job_cursor].start_w2) {
          begin_eng_async(eng_jobs[eng_async.job_cursor].target_il);
        }
        advance_eng_window(2u);
        if (!attn_post_mix) {
          if (hc_fused) {
            CheckKernel(hy4_hc_norm_mix(b_hc_state_, l.hc_ffn_fn.as<float>(),
                                        b_hc_mixes_, T, hc * hidden, 2 * hc,
                                        config_.rms_eps),
                        "batch hc ffn norm mix");
          } else {
            CheckKernel(hy4_rms_norm(b_hc_state_, nullptr, b_flat_, T,
                                     hc * hidden, config_.rms_eps),
                        "batch hc ffn norm");
            DenseMatmulN(l.hc_ffn_fn, b_flat_, b_hc_mixes_, 2 * hc, T,
                         hc * hidden);
          }
        }
        CheckKernel(hy4_hc_mix_batch(b_hc_mixes_, l.hc_ffn_scale.as<float>(),
                                     l.hc_ffn_base.as<float>(), hc, T,
                                     config_.hc_magnitude, config_.hc_eps,
                                     b_hc_pre_, b_hc_post_),
                    "batch hc ffn mix");
        if (fused_rn_f16) {
          norm_f16 = EnsureFp16Buf(&b_norm_f16_, &b_norm_f16_cap_,
                                   static_cast<std::size_t>(T) * hidden);
          CheckKernel(hy4_hc_reduce_norm_f16(b_hc_state_, b_hc_pre_,
                                             l.ffn_norm.as<float>(), b_norm_,
                                             b_norm_f16_, hc, hidden, T,
                                             config_.rms_eps),
                      "batch hc ffn reduce norm f16");
        } else {
          if (hc_reduce_norm_fused) {
            CheckKernel(hy4_hc_reduce_norm(b_hc_state_, b_hc_pre_,
                                           l.ffn_norm.as<float>(), b_norm_, hc,
                                           hidden, T, config_.rms_eps),
                        "batch hc ffn reduce norm");
          } else {
            CheckKernel(hy4_hc_reduce_batch(b_hc_state_, b_hc_pre_, hc, hidden, T,
                                            b_cur_),
                        "batch hc ffn reduce");
            CheckKernel(hy4_rms_norm(b_cur_, l.ffn_norm.as<float>(), b_norm_, T,
                                     hidden, config_.rms_eps),
                        "batch ffn norm");
          }
          // The router, the routed down projection and the shared expert all
          // read this until the post norm overwrites it.
          norm_f16 =
              ConvertFp16Once(b_norm_, &b_norm_f16_, &b_norm_f16_cap_, T, hidden);
        }
      }
      norm_q8 = up16_enabled_ ? nullptr
                              : QuantizeOnce(b_norm_, &b_norm_q8t_,
                                             &b_norm_q8t_cap_, T, hidden);
      if (nan_check) {
        const std::uint32_t rows = NanProbeRows(T, il, 8);
        const std::size_t first = static_cast<std::size_t>(T - rows);
        NanProbe(il * kNanProbes + 8, b_norm_ + first * hidden, rows * hidden);
      }

      if (prefill_timing) {
        Check(hipEventRecord(pf_ev[5]), "prefill event 5");
      }
      if (l.dense_ffn) {
        const bool dense_gemv =
            !NoStep9() && !NoStep9Swiglu() && T <= 8 &&
            std::getenv("HY4_NO_GEMV_DENSE") == nullptr &&
            !Hy4FileExists("/tmp/hy4-no-gemv-dense") &&
            l.dense_gate.type == GgmlType::kQ8_0 &&
            l.dense_up.type == GgmlType::kQ8_0 &&
            l.dense_down.type == GgmlType::kQ8_0 &&
            hy4_gemv_swiglu(static_cast<int>(l.dense_gate.type),
                            l.dense_gate.data, l.dense_up.data, b_norm_,
                            b_dense_mid_, config_.dense_ff, hidden, 0.0F, T,
                            gemv_scratch_, nullptr) == 0;
        if (dense_gemv) {
          if (hy4_gemv(static_cast<int>(l.dense_down.type), l.dense_down.data,
                       b_dense_mid_, b_ffn_out_, hidden, config_.dense_ff, T,
                       gemv_scratch_, nullptr) != 0) {
            throw std::runtime_error("dense ffn gemv down failed");
          }
        } else if (up16_enabled_ && T >= 128 && norm_f16 != nullptr &&
                   l.dense_down.type == GgmlType::kQ8_0 &&
                   config_.dense_ff % 256 == 0 &&
                   !Hy4FileExists("/tmp/hy4-no-dual-swiglu") &&
                   gufo::hip::TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
                       l.dense_gate.type, l.dense_up.type, l.dense_gate.data,
                       l.dense_up.data, norm_f16, b_dense_mid_, T,
                       config_.dense_ff, hidden, nullptr)) {
          gufo::hip::LaunchBatchedQuantGEMMFp16(
              l.dense_down.type, l.dense_down.data, b_dense_mid_, b_ffn_out_,
              T, hidden, config_.dense_ff, nullptr);
        } else if (!NoStep9() && !NoStep9Swiglu() && T >= 9 && T <= 48 &&
                   norm_f16 != nullptr &&
                   l.dense_gate.type == l.dense_up.type &&
                   (l.dense_down.type == GgmlType::kQ8_0 ||
                    l.dense_down.type == GgmlType::kQ4_K ||
                    l.dense_down.type == GgmlType::kQ6_K) &&
                   config_.dense_ff % 256u == 0u && hidden % 256u == 0u &&
                   std::getenv("HY4_NO_F16_DENSE") == nullptr &&
                   !Hy4FileExists("/tmp/hy4-no-f16-dense-mid") &&
                   hy4_f16_dense_swiglu(
                       static_cast<int>(l.dense_gate.type), l.dense_gate.data,
                       l.dense_up.data, norm_f16, b_dense_mid_,
                       config_.dense_ff, T, hidden, 3u, 0.0F, nullptr) == 0 &&
                   hy4_f16_dense(
                       static_cast<int>(l.dense_down.type), l.dense_down.data,
                       b_dense_mid_, b_ffn_out_, hidden, T, config_.dense_ff,
                       1u, 1u, nullptr) == 0) {
        } else {
          DenseMatmulN(l.dense_gate, b_norm_, b_dense_gate_, config_.dense_ff,
                       T, hidden, norm_q8, norm_f16);
          DenseMatmulN(l.dense_up, b_norm_, b_dense_up_, config_.dense_ff, T,
                       hidden, norm_q8, norm_f16);
          CheckKernel(hy4_swiglu_clamp(b_dense_gate_, b_dense_up_, b_dense_mid_,
                                       T * config_.dense_ff,
                                       std::numeric_limits<float>::infinity()),
                      "batch dense swiglu");
          DenseMatmulN(l.dense_down, b_dense_mid_, b_ffn_out_, hidden, T,
                       config_.dense_ff);
        }
        drain_eng_window();
      } else {
        const std::uint32_t latent = config_.expert_latent;
        const std::uint32_t used = config_.experts_used;
        if (std::getenv("HY4_TRACE_DOWN") != nullptr) {
          std::fprintf(stderr,
                       "[hy4] moe layer=%u gate=%d up=%d down=%d\n", il,
                       static_cast<int>(l.gate_exps.type),
                       static_cast<int>(l.up_exps.type),
                       static_cast<int>(l.down_exps.type));
        }
        const std::uint32_t local_ff = plan_.experts.ff_count;
        const float clamp =
            il < config_.swiglu_clamp_exp.size()
                ? config_.swiglu_clamp_exp[il]
                : 0.0F;
        const auto ex_router0 = std::chrono::steady_clock::now();
        const DeviceTensor& router_raw = RouterFor(l, T);
        const DeviceTensor router_w =
            (!NoStep7() && !NoStep7Proj() && T > 128u)
                ? MaybeMirrorF32AsQ8(router_raw, config_.num_experts, T, hidden)
                : router_raw;
        const bool gemv_dense_pair =
            T <= 8 && std::getenv("HY4_NO_GEMV_DENSE") == nullptr &&
            !Hy4FileExists("/tmp/hy4-no-gemv-dense") &&
            router_w.type == GgmlType::kQ8_0 &&
            l.routed_down.type == GgmlType::kQ8_0 &&
            hy4_gemv_pair(static_cast<int>(router_w.type), router_w.data,
                          b_router_logits_, config_.num_experts,
                          l.routed_down.data, b_routed_in_, latent, b_norm_,
                          hidden, T, gemv_scratch_, nullptr) == 0;
        const bool f16_dense_pair =
            !gemv_dense_pair && T >= 9 && T <= 128 &&
            norm_f16 != nullptr && router_w.type == l.routed_down.type &&
            (router_w.type == GgmlType::kQ8_0 ||
             router_w.type == GgmlType::kQ4_K ||
             router_w.type == GgmlType::kQ6_K) &&
            config_.num_experts % 16 == 0 && latent % 16 == 0 &&
            hidden % 256 == 0 &&
            std::getenv("HY4_NO_F16_DENSE") == nullptr &&
            !Hy4FileExists("/tmp/hy4-no-f16-dense-mid") &&
            hy4_f16_dense_pair(static_cast<int>(router_w.type), router_w.data,
                               b_router_logits_, config_.num_experts,
                               l.routed_down.data, b_routed_in_, latent,
                               norm_f16, T, hidden, 1u, nullptr) == 0;
        if (!gemv_dense_pair && !f16_dense_pair) {
          DenseMatmulN(router_w, b_norm_, b_router_logits_,
                       config_.num_experts, T, hidden, norm_q8, norm_f16);
          DenseMatmulN(l.routed_down, b_norm_, b_routed_in_, latent, T, hidden,
                       norm_q8, norm_f16);
        }
        if (expert_timing) {
          ex_sync("expert timing sync");
          ex_router_ms += std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - ex_router0)
                              .count();
        }
        CheckKernel(hy4_router_topk(
                        b_router_logits_,
                        l.router_bias.empty()
                            ? nullptr
                            : l.router_bias.as<float>(),
                        T, config_.num_experts, used,
                        config_.expert_weights_scale, b_selected_,
                        b_router_weights_),
                    "batch router");
        if (std::getenv("HY4_DUMP_BATCH_EXPERT") != nullptr) {
          DumpBuffer("/tmp/hy4-batch-norm.bin", b_norm_, T * hidden);
          DumpBuffer("/tmp/hy4-batch-routed-in.bin", b_routed_in_,
                     T * latent);
          DumpInt("/tmp/hy4-batch-selected.bin", b_selected_, T * used);
          DumpBuffer("/tmp/hy4-batch-router-w.bin", b_router_weights_,
                     T * used);
        }
        bool down_f16_out = false;
        if (l.gate_exps.type == GgmlType::kQ4_K &&
            l.up_exps.type == GgmlType::kQ4_K &&
            (l.down_exps.type == GgmlType::kQ6_K ||
             l.down_exps.type == GgmlType::kQ4_K)) {
          const std::size_t slots = static_cast<std::size_t>(T) * used;
          std::vector<std::uint32_t> counts;
          const bool step7_moe_coal =
              use_wmma && use_f16_experts && T >= 256u && !NoStep7() &&
              !NoStep7Moe() &&
              std::getenv("HY4_DUMP_BATCH_EXPERT") == nullptr &&
              !Hy4FileExists("/tmp/hy4-host-moe-tiles");
          const bool gpu_f16_tiles =
              use_wmma && use_f16_experts &&
              (T <= 64 || (!NoStep7() && !NoStep7Moe())) &&
              !Hy4FileExists("/tmp/hy4-host-moe-tiles");
          const char* routed_small_env = std::getenv("HY4_F16_ROUTED_SMALL");
          const bool routed_small =
              gpu_f16_tiles && T <= 8 &&
              ((routed_small_env != nullptr && routed_small_env[0] != '0') ||
               Hy4FileExists("/tmp/hy4-f16-routed-small"));
          const auto routed_fn =
              routed_small ? hy4_f16_routed_small : hy4_f16_routed;
          const bool step13_moe_wide = !NoStep13() && !NoStep13Moe();
          const std::uint32_t step10_max_t = step13_moe_wide ? 64u : 16u;
          const bool step10_moe =
              use_wmma && use_f16_experts && gpu_f16_tiles && T >= 2u &&
              T <= step10_max_t && !NoStep10() && !NoStep10Moe() &&
              std::getenv("HY4_DUMP_BATCH_EXPERT") == nullptr;
          const bool step10_use_16 = (T <= 16u) || step13_moe_wide;
          const std::uint32_t step10_tile_slots = step10_use_16 ? 16u : 32u;
          std::uint32_t gpu_max_tiles = 0;
          std::uint32_t pair_tile = 128u;
          std::vector<std::int32_t> tiles;
          bool gemv_experts_done = false;
          // At T=1 every selected expert has 1 slot; at T=2..8, routed_128
          // meets or beats 16-slot small tiles while hy4_gemv_experts wins at
          // T=1 (and stays opt-in for T<=16 via HY4_GEMV_EXPERTS).
          const char* gemv_experts_env = std::getenv("HY4_GEMV_EXPERTS");
          const bool gemv_t1 =
              T == 1 &&
              (gemv_experts_env == nullptr || gemv_experts_env[0] != '0') &&
              std::getenv("HY4_NO_GEMV_EXPERTS_T1") == nullptr &&
              !Hy4FileExists("/tmp/hy4-no-gemv-experts-t1");
          const bool small_batch_experts =
              T <= 16 &&
              (gemv_t1 ||
               (gemv_experts_env != nullptr && gemv_experts_env[0] != '0') ||
               Hy4FileExists("/tmp/hy4-gemv-experts"));
          if (small_batch_experts) {
            // With T <= 16 a token selects every expert at most once, so T is
            // a safe upper bound for the slots sharing an expert.  Avoid the
            // per-layer ExpertCounts + D2H sync: it was costing ~20 ms of the
            // 2-token verify.
            const std::uint32_t max_cols = std::min<std::uint32_t>(T, 16);
            if (slots <= 256) {
              EnsureExpertMid(slots * local_ff);
              const std::uint64_t expert_bytes_gate =
                  static_cast<std::uint64_t>(latent / 256) * 144 * local_ff;
              const std::uint64_t down_block_bytes =
                  l.down_exps.type == GgmlType::kQ6_K ? 210u : 144u;
              const std::uint64_t expert_bytes_down =
                  static_cast<std::uint64_t>(local_ff / 256) *
                  down_block_bytes * latent;
              const bool gemv_debug = Hy4FileExists("/tmp/hy4-gemv-debug");
              if (gemv_debug) {
                std::fprintf(stderr, "[gemv] T=%u slots=%zu max_cols=%u\n", T,
                             slots, max_cols);
                Check(hipStreamSynchronize(nullptr), "gemv debug pre sync");
              }
              if (expert_timing) ex_sync("expert timing sync");
              const auto ex_gu0 = std::chrono::steady_clock::now();
              const int gate_rc = hy4_gemv_experts(
                  static_cast<int>(l.gate_exps.type), l.gate_exps.data,
                  l.up_exps.data, expert_bytes_gate, b_routed_in_, used,
                  b_selected_, nullptr, clamp > 1e-6F ? clamp : 0.0F,
                  b_expert_mid_, local_ff, latent,
                  static_cast<std::uint32_t>(slots), max_cols, nullptr);
              if (expert_timing && gate_rc == 0) {
                ex_sync("expert timing sync");
                ex_gu_ms += std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - ex_gu0)
                                .count();
              }
              if (gemv_debug) {
                hipError_t err = hipStreamSynchronize(nullptr);
                std::fprintf(stderr, "[gemv] gate rc=%d err=%s\n", gate_rc,
                             hipGetErrorString(err));
              }
              int down_rc_gemv = gate_rc;
              if (gate_rc == 0) {
                if (gemv_debug) {
                  std::vector<std::int32_t> ids_host(slots);
                  Check(hipMemcpy(ids_host.data(), b_selected_,
                                  slots * sizeof(std::int32_t),
                                  hipMemcpyDeviceToHost),
                        "gemv ids");
                  std::fprintf(stderr,
                               "[gemv] down m=%u k=%u slots=%zu max_cols=%u "
                               "eb=%llu ids0=%d,%d,%d,%d\n",
                               latent, local_ff, slots, max_cols,
                               static_cast<unsigned long long>(
                                   expert_bytes_down),
                               ids_host[0], ids_host[1], ids_host[2],
                               ids_host[3]);
                }
                const auto ex_down0 = std::chrono::steady_clock::now();
                down_rc_gemv = hy4_gemv_experts(
                    static_cast<int>(l.down_exps.type), l.down_exps.data,
                    nullptr, expert_bytes_down, b_expert_mid_, 1, b_selected_,
                    nullptr, 0.0F, b_expert_down_, latent, local_ff,
                    static_cast<std::uint32_t>(slots), max_cols, nullptr);
                if (expert_timing && down_rc_gemv == 0) {
                  ex_sync("expert timing sync");
                  ex_down_ms += std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - ex_down0)
                                    .count();
                }
              }
              if (gemv_debug) {
                hipError_t err = hipStreamSynchronize(nullptr);
                std::fprintf(stderr, "[gemv] down rc=%d err=%s\n",
                             down_rc_gemv, hipGetErrorString(err));
              }
              if (gate_rc != 0 || down_rc_gemv != 0) {
                throw std::runtime_error("gemv expert verify failed");
              }
              gemv_experts_done = true;
            }
          }
          if (gemv_experts_done) {
            // The GEMV path already produced b_expert_down_.
          } else if (use_wmma) {
            if (expert_timing) ex_sync("expert timing sync");
            const auto ex_host0 = std::chrono::steady_clock::now();
            const bool step10_prep =
                gpu_f16_tiles && !NoStep10() && !NoStep10Prep() && T >= 2u &&
                T <= 64u && config_.num_experts == 512u && slots <= 2048u &&
                ((static_cast<std::size_t>(T) * latent) % 8u == 0u) &&
                !expert_timing && std::getenv("HY4_DUMP_BATCH_EXPERT") == nullptr;
            bool step10_prep_done = false;
            if (gpu_f16_tiles) {
              const std::uint32_t tile_slots =
                  step10_moe ? step10_tile_slots : (routed_small ? 16u : 128u);
              gpu_max_tiles = static_cast<std::uint32_t>(std::min<std::size_t>(
                  slots, static_cast<std::size_t>(config_.num_experts) +
                             slots / tile_slots));
              if (step10_prep) {
                if (hy4_moe_prep_and_narrow_f16(
                        b_selected_, static_cast<std::uint32_t>(slots),
                        config_.num_experts, tile_slots, moe_pad_bounds_,
                        moe_rows_slot_, moe_tiles_, gpu_max_tiles, b_routed_in_,
                        moe_x_half_, T * latent, nullptr) != 0) {
                  throw std::runtime_error("step10 moe prep and narrow failed");
                }
                step10_prep_done = true;
              } else {
                qrocm::ExpertCounts(b_selected_, moe_counts_, T,
                                    config_.num_experts, used, nullptr);
                if (hy4_f16_routed_tiles_gpu_sized(
                        moe_counts_, config_.num_experts, tile_slots,
                        moe_tiles_, gpu_max_tiles, nullptr) != 0) {
                  throw std::runtime_error("routed f16 gpu tiles failed");
                }
              }
              ex_host_ms += std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - ex_host0)
                                .count();
            } else {
              qrocm::ExpertCounts(b_selected_, moe_counts_, T,
                                  config_.num_experts, used, nullptr);
              counts.resize(config_.num_experts);
              Check(hipMemcpy(counts.data(), moe_counts_,
                              counts.size() * sizeof(std::uint32_t),
                              hipMemcpyDeviceToHost),
                    "expert counts host");
              // A 512-token chunk spreads 16 selected experts per token over
              // 512 experts, so the average bucket is ~16 rows. A 128-row
              // paired expert tile then computes eight times the necessary
              // matrix product. Smaller tiles cost a little more weight
              // traffic but cut that padding substantially.
              pair_tile =
                  use_f16_experts ? 128u
                                  : (T <= 768 ? 32u : (T <= 1536 ? 64u : 128u));
              if (const char* v = std::getenv("HY4_MOE_PAIR_TILE")) {
                const int n = std::atoi(v);
                if (n == 32 || n == 64 || n == 128) {
                  pair_tile = static_cast<std::uint32_t>(n);
                }
              }
              if (std::FILE* f = std::fopen("/tmp/hy4-moe-pair-tile", "r")) {
                int n = 0;
                if (std::fscanf(f, "%d", &n) == 1 &&
                    (n == 32 || n == 64 || n == 128)) {
                  pair_tile = static_cast<std::uint32_t>(n);
                }
                std::fclose(f);
              }
              tiles.reserve(slots / pair_tile + config_.num_experts + 1);
              for (std::uint32_t e = 0; e < config_.num_experts; ++e) {
                const std::uint32_t n_tiles =
                    (counts[e] + pair_tile - 1) / pair_tile;
                for (std::uint32_t j = 0; j < n_tiles; ++j) {
                  tiles.push_back(static_cast<std::int32_t>(e | (j << 16)));
                }
              }
              Check(hipMemcpy(moe_tiles_, tiles.data(),
                              tiles.size() * sizeof(std::int32_t),
                              hipMemcpyHostToDevice),
                    "routed tile map upload");
              ex_host_ms += std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - ex_host0)
                                .count();
            }
            if (!step10_prep_done) {
              qrocm::RoutedCompact(b_selected_, moe_counts_, moe_pad_bounds_,
                                   moe_cursors_, moe_rows_token_,
                                   moe_rows_slot_, T, used, config_.num_experts,
                                   nullptr);
              qrocm::NarrowActivations(
                  b_routed_in_, moe_x_half_, false,
                  static_cast<std::size_t>(T) * latent, nullptr);
            }
            const auto ex_gu0 = std::chrono::steady_clock::now();
            if (use_f16_experts) {
              // One tile map serves the fused gate/up pair and the down
              // projection.  The pair kernel writes the route-weighted SwiGLU
              // output as FP16, which is the down kernel's input.
              const std::uint64_t expert_bytes =
                  static_cast<std::uint64_t>(latent / 256) * 144 * local_ff;
              const std::uint32_t pair_n_tiles =
                  gpu_f16_tiles ? gpu_max_tiles
                                : static_cast<std::uint32_t>(tiles.size());
              if (step10_moe) {
                const auto step10_fn = step10_use_16
                                           ? hy4_f16_routed_coalesced_16
                                           : hy4_f16_routed_coalesced_32;
                if (step10_fn(
                        static_cast<int>(l.gate_exps.type), l.gate_exps.data,
                        l.up_exps.data, expert_bytes, moe_x_half_, used,
                        moe_rows_slot_, moe_pad_bounds_, moe_tiles_,
                        pair_n_tiles, nullptr, clamp > 1e-6F ? clamp : 0.0F,
                        moe_up_half_, local_ff, latent, /*out_half=*/1,
                        nullptr) != 0) {
                  throw std::runtime_error("routed f16 step10 pair failed");
                }
              } else if (step7_moe_coal) {
                if (hy4_f16_routed_coalesced(
                        static_cast<int>(l.gate_exps.type), l.gate_exps.data,
                        l.up_exps.data, expert_bytes, moe_x_half_, used,
                        moe_rows_slot_, moe_pad_bounds_, moe_tiles_,
                        pair_n_tiles, nullptr, clamp > 1e-6F ? clamp : 0.0F,
                        moe_up_half_, local_ff, latent, /*out_half=*/1,
                        nullptr) != 0) {
                  throw std::runtime_error("routed f16 coalesced pair failed");
                }
              } else if (routed_fn(
                      static_cast<int>(l.gate_exps.type), l.gate_exps.data,
                      l.up_exps.data, expert_bytes, moe_x_half_, used,
                      moe_rows_slot_, moe_pad_bounds_, moe_tiles_,
                      pair_n_tiles, nullptr,
                      clamp > 1e-6F ? clamp : 0.0F, moe_up_half_, local_ff,
                      latent, nullptr) != 0) {
                throw std::runtime_error("routed f16 pair failed");
              }
            } else if (!qrocm::RoutedGatedF16GemmTiled(
                           l.gate_exps.data, l.up_exps.data,
                           qrocm::WeightType::kQ4_K, moe_x_half_, moe_tiles_,
                           static_cast<std::uint32_t>(tiles.size()),
                           moe_pad_bounds_, moe_rows_token_, moe_rows_slot_,
                           moe_up_half_, static_cast<std::size_t>(local_ff),
                           static_cast<std::size_t>(latent), pair_tile,
                           nullptr)) {
              throw std::runtime_error("routed F16 gate/up failed");
            }
            if (!use_f16_experts) {
              const bool down_f16_wmma =
                  (l.down_exps.type == GgmlType::kQ6_K &&
                   std::getenv("HY4_Q6K_WMMA") != nullptr) ||
                  (l.down_exps.type == GgmlType::kQ4_K &&
                   std::getenv("HY4_Q4K_DOWN_WMMA") != nullptr);
              if (!down_f16_wmma) {
                EnsureExpertMid(slots * local_ff);
                if (!hy4_half_to_float(moe_up_half_, b_expert_mid_,
                                       slots * local_ff)) {
                  throw std::runtime_error("routed F16 up -> float failed");
                }
              }
            }
            if (expert_timing) {
              ex_sync("expert timing sync");
              ex_gu_ms += std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - ex_gu0)
                              .count();
            }
          } else if (moe_gated) {
            // Fused grouped path: one launch, SwiGLU applied in-kernel.
            EnsureExpertMid(slots * local_ff);
            const int gated_rc = qfn_mmq_moe_gated_vec(
                    static_cast<int>(l.gate_exps.type), l.gate_exps.data,
                    l.up_exps.data, b_routed_in_, b_selected_, b_expert_mid_,
                    static_cast<int>(local_ff), static_cast<int>(latent),
                    static_cast<int>(T), static_cast<int>(config_.num_experts),
                    static_cast<int>(used), nullptr);
            if (std::getenv("HY4_MOE_DEBUG") != nullptr ||
                Hy4FileExists("/tmp/hy4-moe-debug")) {
              std::fprintf(stderr,
                           "[moe] gated rc=%d T=%u used=%u ff=%u slots=%u "
                           "type=%d\n",
                           gated_rc, T, used, local_ff, slots,
                           static_cast<int>(l.gate_exps.type));
              std::fflush(stderr);
            }
            if (gated_rc != 0) {
              throw std::runtime_error("batch expert gate/up (gated) failed");
            }
          } else if (moe_grouped) {
            EnsureExpertGateUp(slots * local_ff);
            EnsureExpertMid(slots * local_ff);
            const std::size_t xq_bytes =
                qfn_mmq_q8_1_bytes(static_cast<int>(T * used),
                                   static_cast<int>(latent));
            if (xq_bytes > moe_xq_cap_) {
              if (moe_xq_ != nullptr) Check(hipFree(moe_xq_), "free moe xq");
              Check(hipMalloc(&moe_xq_, xq_bytes), "alloc moe xq");
              moe_xq_cap_ = xq_bytes;
            }
            const int grouped_gate_rc = hy4_moe_grouped_ffn(
                    l.gate_exps.data, 1, b_routed_in_, moe_xq_, b_selected_,
                    moe_gidx_, moe_gcnt_, b_expert_gate_,
                    static_cast<int>(local_ff), static_cast<int>(latent),
                    static_cast<int>(T * used),
                    static_cast<int>(config_.num_experts),
                    static_cast<int>(used), static_cast<int>(T),
                    static_cast<int>(used), nullptr);
            const int grouped_up_rc = hy4_moe_grouped_ffn(
                    l.up_exps.data, 1, b_routed_in_, moe_xq_, b_selected_,
                    moe_gidx_, moe_gcnt_, b_expert_up_,
                    static_cast<int>(local_ff), static_cast<int>(latent),
                    static_cast<int>(T * used),
                    static_cast<int>(config_.num_experts),
                    static_cast<int>(used), static_cast<int>(T),
                    static_cast<int>(used), nullptr);
            if (std::getenv("HY4_MOE_DEBUG") != nullptr ||
                Hy4FileExists("/tmp/hy4-moe-debug")) {
              std::fprintf(stderr,
                           "[moe] grouped gate_rc=%d up_rc=%d T=%u used=%u "
                           "ff=%u slots=%u type=%d\n",
                           grouped_gate_rc, grouped_up_rc, T, used, local_ff,
                           slots, static_cast<int>(l.gate_exps.type));
              std::fflush(stderr);
            }
            if (!grouped_gate_rc || !grouped_up_rc) {
              throw std::runtime_error("batch expert gate/up (grouped) failed");
            }
            CheckKernel(hy4_swiglu_clamp(
                            b_expert_gate_, b_expert_up_, b_expert_mid_,
                            T * used * local_ff,
                            clamp > 1e-6F
                                ? clamp
                                : std::numeric_limits<float>::infinity()),
                        "batch expert swiglu");
          } else {
            EnsureExpertGateUp(slots * local_ff);
            EnsureExpertMid(slots * local_ff);
            if (qfn_mmq_q4_K_moe_raw(
                    l.gate_exps.data, b_routed_in_, b_selected_,
                    b_expert_gate_, static_cast<int>(local_ff),
                    static_cast<int>(latent), static_cast<int>(T),
                    static_cast<int>(config_.num_experts),
                    static_cast<int>(used), nullptr) != 0 ||
                qfn_mmq_q4_K_moe_raw(
                    l.up_exps.data, b_routed_in_, b_selected_, b_expert_up_,
                    static_cast<int>(local_ff), static_cast<int>(latent),
                    static_cast<int>(T), static_cast<int>(config_.num_experts),
                    static_cast<int>(used), nullptr) != 0) {
              throw std::runtime_error("batch expert gate/up failed");
            }
            CheckKernel(hy4_swiglu_clamp(
                            b_expert_gate_, b_expert_up_, b_expert_mid_,
                            T * used * local_ff,
                            clamp > 1e-6F
                                ? clamp
                                : std::numeric_limits<float>::infinity()),
                        "batch expert swiglu");
          }
          if (std::getenv("HY4_DUMP_BATCH_EXPERT") != nullptr) {
            if (b_expert_gate_ != nullptr) {
              DumpBuffer("/tmp/hy4-batch-gate.bin", b_expert_gate_,
                         T * used * local_ff);
            }
            if (b_expert_mid_ != nullptr) {
              DumpBuffer("/tmp/hy4-batch-mid.bin", b_expert_mid_,
                         T * used * local_ff);
            }
          }
          if (!gemv_experts_done) {
          const auto ex_down0 = std::chrono::steady_clock::now();
          int down_rc = 0;
          // The Q6_K down runs on WMMA by default (16x128 tile: one tile per
          // routed bucket, weights decoded once). HY4_NO_Q6K_WMMA returns to
          // the scalar MMQ path.
          const bool down_q6_wmma =
              use_wmma && l.down_exps.type == GgmlType::kQ6_K &&
              std::getenv("HY4_NO_Q6K_WMMA") == nullptr;
          if (std::getenv("HY4_TRACE_DOWN") != nullptr) {
            std::fprintf(stderr, "[hy4] down type=%d use_wmma=%d q6=%d\n",
                         static_cast<int>(l.down_exps.type), int(use_wmma),
                         int(down_q6_wmma));
          }
          if (use_f16_experts) {
            // Register-resident FP16 routed down over the same 128-slot map.
            std::uint32_t down_n_tiles = gpu_max_tiles;
            if (!gpu_f16_tiles) {
              constexpr std::uint32_t kDownTile = 128;
              if (pair_tile == kDownTile) {
                down_n_tiles = static_cast<std::uint32_t>(tiles.size());
              } else {
                std::vector<std::int32_t> down_tiles;
                down_tiles.reserve(slots / kDownTile + config_.num_experts + 1);
                for (std::uint32_t e = 0; e < config_.num_experts; ++e) {
                  const std::uint32_t n_tiles =
                      (counts[e] + kDownTile - 1) / kDownTile;
                  for (std::uint32_t j = 0; j < n_tiles; ++j) {
                    down_tiles.push_back(
                        static_cast<std::int32_t>(e | (j << 16)));
                  }
                }
                Check(hipMemcpy(moe_tiles_, down_tiles.data(),
                                down_tiles.size() * sizeof(std::int32_t),
                                hipMemcpyHostToDevice),
                      "routed down tile map upload");
                down_n_tiles = static_cast<std::uint32_t>(down_tiles.size());
              }
            }
            const std::uint64_t block_bytes =
                l.down_exps.type == GgmlType::kQ6_K ? 210u : 144u;
            const std::uint64_t expert_bytes =
                static_cast<std::uint64_t>(local_ff / 256) * block_bytes *
                latent;
            if (step10_moe) {
              const auto step10_fn = step10_use_16
                                         ? hy4_f16_routed_coalesced_16
                                         : hy4_f16_routed_coalesced_32;
              const bool want_f16 = !NoStep10MoeF16();
              if (step10_fn(static_cast<int>(l.down_exps.type), l.down_exps.data,
                            nullptr, expert_bytes, moe_up_half_, 1,
                            moe_rows_slot_, moe_pad_bounds_, moe_tiles_,
                            down_n_tiles, nullptr, 0.0F, b_expert_down_, latent,
                            local_ff, want_f16 ? 1 : 0, nullptr) != 0) {
                throw std::runtime_error("routed f16 step10 down failed");
              }
              down_f16_out = want_f16;
            } else if (step7_moe_coal) {
              if (hy4_f16_routed_coalesced(
                      static_cast<int>(l.down_exps.type), l.down_exps.data,
                      nullptr, expert_bytes, moe_up_half_, 1, moe_rows_slot_,
                      moe_pad_bounds_, moe_tiles_, down_n_tiles, nullptr, 0.0F,
                      b_expert_down_, latent, local_ff, /*out_half=*/1,
                      nullptr) != 0) {
                throw std::runtime_error("routed f16 coalesced down failed");
              }
              down_f16_out = true;
            } else if (routed_fn(
                    static_cast<int>(l.down_exps.type), l.down_exps.data,
                    nullptr, expert_bytes, moe_up_half_, 1, moe_rows_slot_,
                    moe_pad_bounds_, moe_tiles_, down_n_tiles, nullptr,
                    0.0F, b_expert_down_, latent, local_ff, nullptr) != 0) {
              throw std::runtime_error("routed f16 down failed");
            }
            down_rc = 0;
          } else if (down_q6_wmma) {
            // The fused gate/up wrote the SwiGLU result as F16, which is the
            // down projection's natural input. Keep it in F16 and run the
            // Q6_K expert weights through WMMA instead of the scalar MMQ
            // route. Build 16-row tiles for this projection even when the
            // paired gate/up pass used a wider tile.
            constexpr std::uint32_t kDownTile = 128;
            std::vector<std::int32_t> down_tiles;
            down_tiles.reserve(slots / kDownTile +
                               config_.num_experts + 1);
            for (std::uint32_t e = 0; e < config_.num_experts; ++e) {
              const std::uint32_t n_tiles =
                  (counts[e] + kDownTile - 1) / kDownTile;
              for (std::uint32_t j = 0; j < n_tiles; ++j) {
                down_tiles.push_back(
                    static_cast<std::int32_t>(e | (j << 16)));
              }
            }
            Check(hipMemcpy(moe_tiles_, down_tiles.data(),
                            down_tiles.size() * sizeof(std::int32_t),
                            hipMemcpyHostToDevice),
                  "routed down tile map upload");
            if (!qrocm::RoutedDownQ6KWmma(
                    l.down_exps.data, moe_up_half_, moe_tiles_,
                    static_cast<std::uint32_t>(down_tiles.size()),
                    moe_pad_bounds_, moe_rows_slot_, moe_rows_slot_,
                    b_expert_down_, static_cast<std::size_t>(latent),
                    static_cast<std::size_t>(local_ff), nullptr)) {
              throw std::runtime_error("routed Q6_K down WMMA failed");
            }
            down_rc = 0;
          } else if (use_wmma && l.down_exps.type == GgmlType::kQ4_K &&
                     std::getenv("HY4_Q4K_DOWN_WMMA") != nullptr) {
            std::uint32_t kDownTile = 16;
            if (const char* v = std::getenv("HY4_Q4K_DOWN_TILE")) {
              const int n = std::atoi(v);
              if (n == 16 || n == 48 || n == 128) {
                kDownTile = static_cast<std::uint32_t>(n);
              }
            }
            std::vector<std::int32_t> down_tiles;
            down_tiles.reserve(slots / kDownTile +
                               config_.num_experts + 1);
            for (std::uint32_t e = 0; e < config_.num_experts; ++e) {
              const std::uint32_t n_tiles =
                  (counts[e] + kDownTile - 1) / kDownTile;
              for (std::uint32_t j = 0; j < n_tiles; ++j) {
                down_tiles.push_back(
                    static_cast<std::int32_t>(e | (j << 16)));
              }
            }
            Check(hipMemcpy(moe_tiles_, down_tiles.data(),
                            down_tiles.size() * sizeof(std::int32_t),
                            hipMemcpyHostToDevice),
                  "routed Q4 down tile map upload");
            if (!qrocm::RoutedF16Gemm(
                    l.down_exps.data, qrocm::WeightType::kQ4_K,
                    moe_up_half_, moe_tiles_,
                    static_cast<std::uint32_t>(down_tiles.size()), kDownTile,
                    moe_pad_bounds_, moe_rows_slot_, moe_rows_slot_, nullptr,
                    b_expert_down_, nullptr, static_cast<std::size_t>(latent),
                    static_cast<std::size_t>(local_ff), nullptr)) {
              throw std::runtime_error("routed Q4_K down F16 failed");
            }
            down_rc = 0;
          } else if (moe_grouped) {
            down_rc = hy4_moe_grouped_ffn(
                          l.down_exps.data,
                          l.down_exps.type == GgmlType::kQ4_K ? 1 : 0,
                          b_expert_mid_, moe_xq_, b_selected_, moe_gidx_,
                          moe_gcnt_, b_expert_down_,
                          static_cast<int>(latent), static_cast<int>(local_ff),
                          static_cast<int>(T * used),
                          static_cast<int>(config_.num_experts), 1,
                          static_cast<int>(T * used), 1, nullptr)
                          ? 0
                          : 1;
          } else if (l.down_exps.type == GgmlType::kQ6_K) {
            down_rc = qfn_mmq_q6_K_moe_raw(
                l.down_exps.data, b_expert_mid_, b_selected_, b_expert_down_,
                static_cast<int>(latent), static_cast<int>(local_ff),
                static_cast<int>(T * used), static_cast<int>(config_.num_experts),
                1, nullptr);
          } else {
            down_rc = qfn_mmq_q4_K_moe_raw(
                l.down_exps.data, b_expert_mid_, b_selected_, b_expert_down_,
                static_cast<int>(latent), static_cast<int>(local_ff),
                static_cast<int>(T * used), static_cast<int>(config_.num_experts),
                1, nullptr);
          }
          if (down_rc != 0) {
            throw std::runtime_error("batch expert down failed");
          }
          if (expert_timing) {
            ex_sync("expert timing sync");
            ex_down_ms += std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - ex_down0)
                              .count();
          }
          }
          if (std::getenv("HY4_DUMP_BATCH_EXPERT") != nullptr) {
            DumpBuffer("/tmp/hy4-batch-down.bin", b_expert_down_,
                       T * used * latent);
          }
        } else {
          throw std::runtime_error("unsupported batch expert format");
        }
        const auto ex_wsum0 = std::chrono::steady_clock::now();
        if (down_f16_out) {
          CheckKernel(hy4_moe_weighted_sum_f16(
                          b_expert_down_, b_router_weights_, b_moe_latent_, T,
                          used, latent),
                      "batch expert weighted sum f16");
        } else {
          CheckKernel(hy4_moe_weighted_sum(b_expert_down_, b_router_weights_,
                                           b_moe_latent_, T, used, latent),
                      "batch expert weighted sum");
        }
        if (expert_timing) {
          ex_sync("expert timing sync");
          ex_wsum_ms += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - ex_wsum0)
                            .count();
        }
        if (std::getenv("HY4_DUMP_BATCH_MOE") != nullptr) {
          char path[128];
          std::snprintf(path, sizeof(path), "/tmp/hy4-batch-moe-pre-r%u.bin",
                        rank_);
          DumpBuffer(path, b_moe_latent_, T * latent);
        }
        drain_eng_window();
        // The routed experts' all-reduce overlaps the shared expert, which
        // needs only the block's normalized input: the latent is staged,
        // the shared expert runs, and only then does the stream wait for the
        // peer's latent. The exchange is AllReduce's, chunk for chunk and
        // in each chunk's precision, so the sum is the same bits. Every
        // chunk is added before the next layer's first exchange is staged,
        // the order ProjectOutSliced keeps.
        const bool overlap_latent =
            T > 0 && comm_ && comm_->world_size() > 1 &&
            std::getenv("HY4_NO_SLICED_AR") == nullptr;
        std::vector<Communicator::QueuedPartial> latent_ar;
        std::vector<std::uint32_t> latent_offset, latent_count;
        std::vector<std::uint8_t> latent_half;
        // The exchange profile's events of each chunk, when one is armed.
        std::vector<std::array<hipEvent_t, 4>> latent_profile;
        if (overlap_latent) {
          ArmArProfile();
          if (!ar_samples_.empty()) DrainArProfile();
          const std::uint32_t latent_floats = T * latent;
          const std::uint32_t chunk_floats =
              std::min(ArChunkFloats(), 24u << 20);
          for (std::uint32_t offset = 0; offset < latent_floats;
               offset += chunk_floats) {
            const std::uint32_t chunk =
                std::min(chunk_floats, latent_floats - offset);
            const bool half = UseArF16(kArLatent, chunk);
            latent_offset.push_back(offset);
            latent_count.push_back(chunk);
            latent_half.push_back(half ? 1 : 0);
            latent_ar.emplace_back();
            latent_profile.emplace_back();
            latent_profile.back().fill(nullptr);
            StartSliced(b_moe_latent_ + offset, chunk, &latent_ar.back(), half,
                        latent_profile.back().data());
          }
        } else if (expert_timing) {
          const auto ex_ar0 = std::chrono::steady_clock::now();
          AllReduce(b_moe_latent_, T * latent, kArLatent);
          ex_ar_ms += std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - ex_ar0)
                          .count();
        } else {
          AllReduce(b_moe_latent_, T * latent, kArLatent);
        }
        if (std::getenv("HY4_DUMP_BATCH_MOE") != nullptr) {
          char path[128];
          std::snprintf(path, sizeof(path), "/tmp/hy4-batch-moe-post-r%u.bin",
                       rank_);
          DumpBuffer(path, b_moe_latent_, T * latent);
        }
        const auto ex_shared0 = std::chrono::steady_clock::now();
        if (!overlap_latent) {
          const auto ex_rup0 = std::chrono::steady_clock::now();
          DenseMatmulN(l.routed_up, b_moe_latent_, b_ffn_out_, hidden, T, latent);
          if (expert_timing) {
            ex_sync("expert timing sync");
            ex_rup_ms += std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - ex_rup0)
                             .count();
          }
        }
        const bool shared_gemv =
            T <= 8 && std::getenv("HY4_NO_GEMV_DENSE") == nullptr &&
            !Hy4FileExists("/tmp/hy4-no-gemv-dense") &&
            l.gate_shexp.type == GgmlType::kQ8_0 &&
            l.up_shexp.type == GgmlType::kQ8_0 &&
            l.down_shexp.type == GgmlType::kQ8_0 &&
            hy4_gemv_swiglu(static_cast<int>(l.gate_shexp.type),
                            l.gate_shexp.data, l.up_shexp.data, b_norm_,
                            b_shared_mid_, config_.expert_ff, hidden, 0.0F, T,
                            gemv_scratch_, nullptr) == 0;
        if (shared_gemv) {
          if (hy4_gemv(static_cast<int>(l.down_shexp.type), l.down_shexp.data,
                       b_shared_mid_, b_shared_out_, hidden,
                       config_.expert_ff, T, gemv_scratch_, nullptr) != 0) {
            throw std::runtime_error("shared expert gemv down failed");
          }
        } else if (up16_enabled_ && T >= 128 && norm_f16 != nullptr &&
                   l.down_shexp.type == GgmlType::kQ8_0 &&
                   config_.expert_ff % 256 == 0 &&
                   !Hy4FileExists("/tmp/hy4-no-dual-swiglu") &&
                   gufo::hip::TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
                       l.gate_shexp.type, l.up_shexp.type, l.gate_shexp.data,
                       l.up_shexp.data, norm_f16, b_shared_mid_, T,
                       config_.expert_ff, hidden, nullptr)) {
          gufo::hip::LaunchBatchedQuantGEMMFp16(
              l.down_shexp.type, l.down_shexp.data, b_shared_mid_,
              b_shared_out_, T, hidden, config_.expert_ff, nullptr);
        } else if (!NoStep9() && !NoStep9Swiglu() && T >= 9 && T <= 48 &&
                   norm_f16 != nullptr &&
                   l.gate_shexp.type == l.up_shexp.type &&
                   (l.down_shexp.type == GgmlType::kQ8_0 ||
                    l.down_shexp.type == GgmlType::kQ4_K ||
                    l.down_shexp.type == GgmlType::kQ6_K) &&
                   config_.expert_ff % 256u == 0u && hidden % 256u == 0u &&
                   std::getenv("HY4_NO_F16_DENSE") == nullptr &&
                   !Hy4FileExists("/tmp/hy4-no-f16-dense-mid") &&
                   hy4_f16_dense_swiglu(
                       static_cast<int>(l.gate_shexp.type),
                       l.gate_shexp.data, l.up_shexp.data, norm_f16,
                       b_shared_mid_, config_.expert_ff, T, hidden, 3u, 0.0F,
                       nullptr) == 0 &&
                   hy4_f16_dense(
                       static_cast<int>(l.down_shexp.type),
                       l.down_shexp.data, b_shared_mid_, b_shared_out_, hidden,
                       T, config_.expert_ff, 1u, 1u, nullptr) == 0) {
        } else if (T >= 9 && T <= 128 && norm_f16 != nullptr &&
                   l.gate_shexp.type == l.up_shexp.type &&
                   (l.gate_shexp.type == GgmlType::kQ8_0 ||
                    l.gate_shexp.type == GgmlType::kQ4_K ||
                    l.gate_shexp.type == GgmlType::kQ6_K) &&
                   config_.expert_ff % 16 == 0 && hidden % 256 == 0 &&
                   std::getenv("HY4_NO_F16_DENSE") == nullptr &&
                   !Hy4FileExists("/tmp/hy4-no-f16-dense-mid") &&
                   hy4_f16_dense_pair(
                       static_cast<int>(l.gate_shexp.type), l.gate_shexp.data,
                       b_shared_gate_, config_.expert_ff, l.up_shexp.data,
                       b_shared_up_, config_.expert_ff, norm_f16, T, hidden,
                       1u, nullptr) == 0) {
          CheckKernel(hy4_swiglu_clamp(
                          b_shared_gate_, b_shared_up_, b_shared_mid_,
                          T * config_.expert_ff,
                          std::numeric_limits<float>::infinity()),
                      "batch shared swiglu");
          DenseMatmulN(l.down_shexp, b_shared_mid_, b_shared_out_, hidden, T,
                       config_.expert_ff);
        } else {
          DenseMatmulN(l.gate_shexp, b_norm_, b_shared_gate_,
                       config_.expert_ff, T, hidden, norm_q8, norm_f16);
          DenseMatmulN(l.up_shexp, b_norm_, b_shared_up_, config_.expert_ff, T,
                       hidden, norm_q8, norm_f16);
          CheckKernel(hy4_swiglu_clamp(
                          b_shared_gate_, b_shared_up_, b_shared_mid_,
                          T * config_.expert_ff,
                          std::numeric_limits<float>::infinity()),
                      "batch shared swiglu");
          DenseMatmulN(l.down_shexp, b_shared_mid_, b_shared_out_, hidden, T,
                       config_.expert_ff);
        }
        bool fused_rup_add = false;
        if (overlap_latent) {
          for (std::size_t k = 0; k < latent_ar.size(); ++k) {
            FinishSliced(latent_ar[k], b_moe_latent_ + latent_offset[k],
                         latent_count[k], latent_half[k] != 0, kArLatent,
                         latent_profile[k].data());
          }
          fused_rup_add =
              T <= 8 && !expert_timing && l.routed_up.type == GgmlType::kQ8_0 &&
              std::getenv("HY4_NO_GEMV_DENSE") == nullptr &&
              !Hy4FileExists("/tmp/hy4-no-gemv-dense") &&
              hy4_gemv_add(static_cast<int>(l.routed_up.type), l.routed_up.data,
                           b_moe_latent_, b_shared_out_, b_ffn_out_, hidden,
                           latent, T, gemv_scratch_, nullptr) == 0;
          if (!fused_rup_add && T >= 9 && T <= 128 &&
              (l.routed_up.type == GgmlType::kQ8_0 ||
               l.routed_up.type == GgmlType::kQ4_K ||
               l.routed_up.type == GgmlType::kQ6_K) &&
              hidden % 16 == 0 && latent % 256 == 0 &&
              std::getenv("HY4_NO_F16_DENSE") == nullptr &&
              !Hy4FileExists("/tmp/hy4-no-f16-dense-mid") &&
              !Hy4FileExists("/tmp/hy4-no-f16-add") &&
              hy4_f16_dense_add(static_cast<int>(l.routed_up.type),
                                l.routed_up.data, b_moe_latent_, b_ffn_out_,
                                hidden, T, latent, 1u, 0u, b_shared_out_,
                                nullptr) == 0) {
            fused_rup_add = true;
          }
          if (!fused_rup_add && T > 128 && up16_enabled_ && !NoStep7() &&
              !NoStep7Proj() && latent % 256 == 0 &&
              (l.routed_up.type == GgmlType::kQ8_0 ||
               l.routed_up.type == GgmlType::kQ4_K ||
               l.routed_up.type == GgmlType::kQ6_K)) {
            const std::size_t lat_bytes =
                static_cast<std::size_t>(T) * latent * sizeof(__half);
            if (lat_bytes > dense_x_f16_cap_) {
              if (dense_x_f16_ != nullptr) {
                Check(hipFree(dense_x_f16_), "free dense f16");
              }
              Check(hipMalloc(&dense_x_f16_, lat_bytes), "alloc dense f16");
              dense_x_f16_cap_ = lat_bytes;
            }
            gufo::hip::LaunchFloatToFp16(
                b_moe_latent_, dense_x_f16_,
                static_cast<std::size_t>(T) * latent, nullptr);
            gufo::hip::LaunchBatchedQuantGEMMResidualFp16(
                l.routed_up.type, l.routed_up.data, dense_x_f16_, b_shared_out_,
                T, hidden, latent, nullptr);
            ffn_post_in = b_shared_out_;
            fused_rup_add = true;
          }
          if (!fused_rup_add) {
            DenseMatmulN(l.routed_up, b_moe_latent_, b_ffn_out_, hidden, T,
                         latent);
          }
        }
        if (!fused_rup_add) {
          CheckKernel(hy4_add_rows(b_ffn_out_, b_shared_out_, T * hidden),
                      "batch shared add");
        }
        if (expert_timing) {
          ex_sync("expert timing sync");
          ex_shared_ms += std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - ex_shared0)
                              .count();
        }
      }
      }

      if (prefill_timing) {
        Check(hipEventRecord(pf_ev[6]), "prefill event 6");
      }
      if (step9_hc_ok) {
        attn_mixes_ready = false;
        const bool next_has_engram =
            (il + 1u < run_layers_) && layers_[il + 1u].engram_index >= 0 &&
            std::getenv("HY4_NO_ENGRAM") == nullptr;
        if (il + 1u < run_layers_ && !next_has_engram &&
            layers_[il + 1u].hc_attn_fn.type == GgmlType::kF32) {
          const DeviceLayer& nl = layers_[il + 1u];
          void* out_f16 =
              (T >= 9u && up16_enabled_ && hidden % 256u == 0u)
                  ? EnsureFp16Buf(&b_norm_f16_, &b_norm_f16_cap_,
                                  static_cast<std::size_t>(T) * hidden)
                  : nullptr;
          CheckKernel(
              hy4_hc_step_fused_f16(
                  b_hc_state_, ffn_post_in, nullptr, 0,
                  l.ffn_post_norm.as<float>(), b_hc_post_,
                  nl.hc_attn_fn.as<float>(), nl.hc_attn_scale.as<float>(),
                  nl.hc_attn_base.as<float>(), nl.attn_norm.as<float>(),
                  b_hc_state_, b_hc_pre_, b_hc_post_, b_norm_, out_f16, hc,
                  hidden, T, config_.rms_eps, config_.hc_magnitude,
                  config_.hc_eps),
              "batch hc ffn->next attn step9");
          step9_norm_ready = true;
        } else {
          CheckKernel(
              hy4_hc_step_fused_f16(
                  b_hc_state_, ffn_post_in, nullptr, 0,
                  l.ffn_post_norm.as<float>(), b_hc_post_, nullptr, nullptr,
                  nullptr, nullptr, b_hc_state_, nullptr, nullptr, nullptr,
                  nullptr, hc, hidden, T, config_.rms_eps, config_.hc_magnitude,
                  config_.hc_eps),
              "batch hc ffn post step9");
        }
      } else {
        CheckKernel(hy4_rms_norm(ffn_post_in, l.ffn_post_norm.as<float>(),
                                 b_norm_, T, hidden, config_.rms_eps),
                    "batch ffn post norm");
        // The post update and the next layer's attention mixes in one pass,
        // unless this is the last layer or an Engram layer comes next and
        // changes the streams first.
        attn_mixes_ready = false;
        if (hc_post_mix_fused && il + 1 < run_layers_ &&
            layers_[il + 1].engram_index < 0 && HcFused() &&
            layers_[il + 1].hc_attn_fn.type == GgmlType::kF32) {
          CheckKernel(hy4_hc_post_norm_mix(
                          b_hc_state_, b_norm_, b_hc_post_,
                          layers_[il + 1].hc_attn_fn.as<float>(), b_hc_next_,
                          b_hc_mixes_, hc, hidden, T, 2 * hc, config_.rms_eps),
                      "batch hc ffn post mix");
          attn_mixes_ready = true;
        } else {
          CheckKernel(hy4_hc_post_batch(b_hc_state_, b_norm_, b_hc_post_, hc,
                                        hidden, T, b_hc_next_),
                      "batch hc ffn post");
        }
        std::swap(b_hc_state_, b_hc_next_);
      }
      if (ltrace) {
        LogLayerTrace("ltrace", "chunk", trace_u_pos, T, il,
                      b_hc_state_ +
                          static_cast<std::size_t>(trace_row) * hc * hidden,
                      hc * hidden);
      }
      if (nan_check) {
        const std::size_t norm_first =
            static_cast<std::size_t>(T - NanProbeRows(T, il, 2));
        NanProbe(il * kNanProbes + 2, b_norm_ + norm_first * hidden,
                 hidden * (T - norm_first));
        const std::size_t state_first =
            static_cast<std::size_t>(T - NanProbeRows(T, il, 3));
        NanProbe(il * kNanProbes + 3, b_hc_state_ + state_first * hc * hidden,
                 hc * hidden * (T - state_first));
      }
      if (prefill_timing) {
        Check(hipDeviceSynchronize(), "prefill ffn timing sync");
        pf_ffn_ms += std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - pf_ffn0)
                         .count();
        Check(hipEventRecord(pf_ev[7]), "prefill event 7");
        Check(hipDeviceSynchronize(), "prefill event timing sync");
        float ms[7] = {};
        for (int e = 0; e < 7; ++e) {
          Check(hipEventElapsedTime(&ms[e], pf_ev[e], pf_ev[e + 1]),
                "prefill event elapsed");
        }
        pf_proj_ms += ms[1];
        pf_core_ms += ms[2];
        pf_out_ms += ms[3];
        pf_experts_ms += ms[5];
        for (auto& ev : pf_ev) Check(hipEventDestroy(ev), "prefill event free");
      }
      if (Hy4DumpBatchLayers()) {
        char path[128];
        std::snprintf(path, sizeof(path), "/tmp/hy4-batch-layer%u.bin", il);
        Check(hipDeviceSynchronize(), "batch layer dump sync");
        FILE* f = std::fopen(path, "wb");
        if (f != nullptr) {
          std::fwrite(b_hc_state_, sizeof(float), T * hc * hidden, f);
          std::fclose(f);
        }
      }
    }
    }

    if (prefill_timing) {
      Check(hipDeviceSynchronize(), "prefill total timing sync");
      for (const IndexerEvents& events : indexer_events) {
        float span[3] = {};
        for (int e = 0; e < 3; ++e) {
          Check(hipEventElapsedTime(&span[e], events.at[e], events.at[e + 1]),
                "indexer event elapsed");
        }
        idx_prep_ms += span[0];
        idx_select_ms += span[1];
        idx_sparse_ms += span[2];
        for (const hipEvent_t ev : events.at) {
          Check(hipEventDestroy(ev), "indexer event free");
        }
      }
      indexer_events.clear();
      std::fprintf(stderr,
                   "[idx] T=%u prep=%.1f select=%.1f attn=%.1f alloc=%.1f ms\n",
                   T, idx_prep_ms, idx_select_ms, idx_sparse_ms,
                   idx_alloc_ms);
      const double total = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - pf_all0)
                               .count();
      std::fprintf(stderr,
                   "[prefill] T=%u total=%.1fms engram=%.1f attn=%.1f "
                   "(proj=%.1f core=%.1f out=%.1f) ffn=%.1f "
                   "(experts=%.1f) arenq=%.1f/%llu other=%.1f\n",
                   T, total, pf_engram_ms, pf_attn_ms, pf_proj_ms, pf_core_ms,
                   pf_out_ms, pf_ffn_ms, pf_experts_ms, dbg_ar_ms_,
                   static_cast<unsigned long long>(dbg_ar_calls_),
                   total - pf_engram_ms - pf_attn_ms - pf_ffn_ms);
      if (expert_timing) {
        std::fprintf(stderr,
                     "[expert] host=%.1f gateup=%.1f down=%.1f wsum=%.1f "
                     "router=%.1f rdown=%.1f rup=%.1f shared=%.1f ar=%.1f "
                     "ms\n",
                     ex_host_ms, ex_gu_ms, ex_down_ms, ex_wsum_ms,
                     ex_router_ms, ex_rdown_ms, ex_rup_ms, ex_shared_ms,
                     ex_ar_ms);
        std::fprintf(stderr,
                     "[proj] qpath=%.1f (wqa=%.1f wqb=%.1f absorb=%.1f) "
                     "wkv=%.1f idx_attn=%.1f swa_attn=%.1f dense_attn=%.1f "
                     "ar_attn=%.1f ar_engram=%.1f ms\n",
                     p_q_ms, p_wqa_ms, p_wqb_ms, p_abs_ms, p_kv_ms, p_idx_ms,
                     p_swa_ms, p_dense_ms, p_ar_attn_ms, ar_engram_ms_);
      }
    }
    // Every chunk, so a fault is attributed to the chunk it started in.
    if (layer_probes_) {
      constexpr std::uint32_t kProbes = kNanProbes;
      std::vector<std::uint32_t> flags(static_cast<std::size_t>(run_layers_) *
                                       kProbes);
      Check(hipMemcpy(flags.data(), nan_flags_,
                      flags.size() * sizeof(std::uint32_t),
                      hipMemcpyDeviceToHost),
            "nan flags copy");
      for (std::uint32_t i = 0; i < run_layers_; ++i) {
        const bool bad =
            std::any_of(flags.begin() + i * kProbes,
                        flags.begin() + (i + 1) * kProbes,
                        [](std::uint32_t flag) { return flag != 0; });
        if (bad) {
          // 0 attention output after its reduce, 1 the residual after
          // attention, 2 the block output after the FFN, 3 the residual
          // after the FFN, 4 the Engram rows, 5 the Engram KV, 7 the
          // attention output before its reduce: every probe of the first
          // bad layer, so a reduce fault tells from a local one.
          std::fprintf(stderr, "[nan] chunk T=%u first bad layer=%u probes",
                       T, i);
          for (std::uint32_t k = 0; k < kProbes; ++k) {
            if (flags[i * kProbes + k] != 0) {
              std::fprintf(stderr, " %u", k);
            }
          }
          std::fprintf(stderr, "\n");
          const int focused =
              i < focus_index_.size() ? focus_index_[i] : -1;
          if (focus_ != nullptr && focused >= 0) {
            // Which element of the focused layer went first, per probe.
            std::vector<std::uint32_t> words(static_cast<std::size_t>(kNanProbes) * 3);
            Check(hipMemcpy(words.data(),
                            focus_ + static_cast<std::size_t>(focused) * kNanProbes * 3,
                            words.size() * sizeof(words[0]), hipMemcpyDeviceToHost),
                  "nan focus copy");
            std::fprintf(stderr,
                         "[nan] focus widths hidden=%u hc=%u kv_lora=%u"
                         " kv_row_width=%u value_length_mla=%u"
                         " engram_columns=%u engram_head_dim=%u\n",
                         hidden, hc, config_.kv_lora_rank, config_.kv_row_width,
                         config_.value_length_mla, config_.engram_columns,
                         config_.engram_head_dim);
            std::fprintf(stderr, "[nan] focus layer %u rows", i);
              for (std::uint32_t k = 0; k < kNanProbes; ++k) {
                if (words[k * 3] != 0) {
                  std::fprintf(stderr, " probe %u: %u values, first at elt %u", k,
                               words[k * 3 + 1], words[k * 3 + 2]);
                }
              }
            std::fprintf(stderr, "\n");
          }
          // A dump must never take the request, or the pair, down with it:
          // an exception here left the ranks' exchanges out of step once.
          try {
            if (!batch_mode) DumpBadLayer(i, T);
          } catch (const std::exception& error) {
            std::fprintf(stderr, "[nan] dump failed: %s\n", error.what());
          }
          break;
        }
      }
      Check(hipMemset(nan_flags_, 0,
                      static_cast<std::size_t>(run_layers_) * kProbes *
                          sizeof(std::uint32_t)),
            "nan flags clear");
      try {
        if (!batch_mode) EngramDumpWrite(T);
      } catch (const std::exception& error) {
        std::fprintf(stderr, "[engram] dump failed: %s\n", error.what());
      }
      if (focus_ != nullptr) ArmFocus();
    }
    if (ar_diag_ != nullptr || ar_gate_on_ || ar_recheck_) {
      char where[64];
      std::snprintf(where, sizeof(where), "prefill T=%u", T);
      ReportArProbes(where);
      ReportGate(where);
      ReportRecheck(where);
    }
    if (batch_mode) {
      for (State* s : batch_states_) {
        if (s != nullptr) s->restored_logits.clear();
      }
      for (std::uint32_t t = 0; t < T; ++t) {
        batch_states_[tok_state[t]]->tokens.push_back(tokens[t]);
      }
    } else if (!tree_mode) {
      current_->restored_logits.clear();
      current_->tokens.insert(current_->tokens.end(), tokens.begin(),
                              tokens.end());
    } else if (current_ != nullptr) {
      current_->restored_logits.clear();
    }
    if (want_logits && !batch_mode) {
      if (const char* dump = std::getenv("HY4_DUMP_LAST")) {
        DumpBuffer(dump, b_hc_state_ +
                             static_cast<std::size_t>(T - 1) * hc * hidden,
                   hc * hidden);
      }
      OutputHead(b_hc_state_ + static_cast<std::size_t>(T - 1) * hc * hidden);
      RememberSpecH();
      if (want_logits) DumpLogits("prefill");
    }
    if (chunk_argmax != nullptr)
      ChunkArgmax(T, chunk_argmax, need_full_logits, argmax_first,
                  rank0_only_logits);
  }

  void DenseFfn(const DeviceLayer& l, std::uint32_t il) {
    DenseMatvec(l.dense_gate, norm_, dense_gate_, config_.dense_ff,
                config_.hidden_size);
    DenseMatvec(l.dense_up, norm_, dense_up_, config_.dense_ff,
                config_.hidden_size);
    const float limit = std::numeric_limits<float>::infinity();
    CheckKernel(hy4_swiglu_clamp(dense_gate_, dense_up_, dense_mid_,
                                 config_.dense_ff, limit),
                "dense swiglu");
    DenseMatvec(l.dense_down, dense_mid_, ffn_out_, config_.hidden_size,
                config_.dense_ff);
    (void)il;
  }

  void MoE(const DeviceLayer& l, std::uint32_t il) {
    const std::uint32_t hidden = config_.hidden_size;
    const std::uint32_t latent = config_.expert_latent;
    const std::uint32_t used = config_.experts_used;
    const std::uint32_t local_ff = plan_.experts.ff_count;
    const float clamp =
        il < config_.swiglu_clamp_exp.size() ? config_.swiglu_clamp_exp[il]
                                             : 0.0F;
    DenseMatvec(l.router, norm_, router_logits_, config_.num_experts, hidden);
    DenseMatvec(l.routed_down, norm_, routed_in_, latent, hidden);
    CheckKernel(hy4_router_topk(
                    router_logits_,
                    l.router_bias.empty() ? nullptr : l.router_bias.as<float>(),
                    1, config_.num_experts, used, config_.expert_weights_scale,
                    selected_, router_weights_),
                "router");
    if (std::getenv("HY4_DUMP_ROUTER") != nullptr) {
      DumpInt("/tmp/hy4-selected.bin", selected_, used);
      DumpBuffer("/tmp/hy4-weights.bin", router_weights_, used);
    }
    if (l.gate_exps.type != l.up_exps.type) {
      throw std::runtime_error("gate/up expert types differ");
    }
    if (qfn_mmq_moe_vec(static_cast<int>(l.gate_exps.type), l.gate_exps.data,
                        routed_in_, selected_, expert_gate_,
                        static_cast<int>(local_ff), static_cast<int>(latent),
                        1, static_cast<int>(config_.num_experts),
                        static_cast<int>(used), nullptr, l.up_exps.data,
                        expert_up_) != 0) {
      throw std::runtime_error("expert gate/up projection failed");
    }
    CheckKernel(hy4_swiglu_clamp(expert_gate_, expert_up_, expert_mid_,
                                 used * local_ff,
                                 clamp > 1e-6F
                                     ? clamp
                                     : std::numeric_limits<float>::infinity()),
                "expert swiglu");
    // Down projection. The MMQ 16-row tile beats llama.cpp's routed MMVQ
    // dispatch for this shape (1536 rows x 1536 K, 16 experts): 68.8 vs 67.1
    // tok/s on the 6-layer bench, so MMQ stays the default.
    int down_rc = -1;
    if (std::getenv("HY4_Q6K_MMVQ") != nullptr &&
        (l.down_exps.type == GgmlType::kQ6_K ||
         l.down_exps.type == GgmlType::kQ4_K)) {
      down_rc = qfn_mmq_moe_vec(
          static_cast<int>(l.down_exps.type), l.down_exps.data, expert_mid_,
          selected_, expert_down_, static_cast<int>(latent),
          static_cast<int>(local_ff), 1, static_cast<int>(config_.num_experts),
          static_cast<int>(used), nullptr, nullptr, nullptr);
    } else if (l.down_exps.type == GgmlType::kQ6_K) {
      down_rc = qfn_mmq_q6_K_moe_raw(
          l.down_exps.data, expert_mid_, selected_, expert_down_,
          static_cast<int>(latent), static_cast<int>(local_ff),
          static_cast<int>(used), static_cast<int>(config_.num_experts), 1,
          nullptr);
    } else if (l.down_exps.type == GgmlType::kQ4_K) {
      down_rc = qfn_mmq_q4_K_moe_raw(
          l.down_exps.data, expert_mid_, selected_, expert_down_,
          static_cast<int>(latent), static_cast<int>(local_ff),
          static_cast<int>(used), static_cast<int>(config_.num_experts), 1,
          nullptr);
    } else if (l.down_exps.type == GgmlType::kQ8_0) {
      down_rc = qfn_mmq_q8_0_moe_raw(
          l.down_exps.data, expert_mid_, selected_, expert_down_,
          static_cast<int>(latent), static_cast<int>(local_ff),
          static_cast<int>(used), static_cast<int>(config_.num_experts), 1,
          nullptr);
    }
    if (down_rc != 0) throw std::runtime_error("expert down projection failed");
    if (std::getenv("HY4_DUMP_EXPERTS") != nullptr) {
      DumpBuffer("/tmp/hy4-expert-down.bin", expert_down_, used * latent);
      DumpBuffer("/tmp/hy4-expert-mid.bin", expert_mid_, used * local_ff);
    }
    CheckKernel(hy4_moe_weighted_sum(expert_down_, router_weights_,
                                     moe_latent_, 1, used, latent),
                "expert weighted sum");
    Communicator::QueuedPartial queued;
    const auto ar_start = std::chrono::steady_clock::now();
    if (std::getenv("HY4_NO_AR_OVERLAP") != nullptr) {
      AllReduce(moe_latent_, latent, kArLatentRow);
    } else {
      StartOverlappedAllReduce(moe_latent_, latent, &queued);
    }
    const auto ar_queued = std::chrono::steady_clock::now();

    // The shared expert does not depend on the routed partial sum; run it
    // while the TP2 exchange is in flight.
    DenseMatvec(l.gate_shexp, norm_, shared_gate_, config_.expert_ff, hidden);
    DenseMatvec(l.up_shexp, norm_, shared_up_, config_.expert_ff, hidden);
    CheckKernel(hy4_swiglu_clamp(shared_gate_, shared_up_, shared_mid_,
                                 config_.expert_ff,
                                 std::numeric_limits<float>::infinity()),
                "shared swiglu");
    DenseMatvec(l.down_shexp, shared_mid_, shared_out_, hidden,
                config_.expert_ff);
    const auto ar_before_finish = std::chrono::steady_clock::now();
    FinishOverlappedAllReduce(moe_latent_, latent, queued);
    const auto ar_done = std::chrono::steady_clock::now();
    if (std::getenv("HY4_DETAIL_TIMING") != nullptr) {
      const auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
      };
      std::fprintf(stderr, "[hy4] moe ar queue %.1f finish %.1f ms\n",
                   ms(ar_start, ar_queued), ms(ar_before_finish, ar_done));
    }
    if (const char* p = std::getenv("HY4_DUMP_MOE_LATENT")) {
      DumpBuffer(p, moe_latent_, latent);
    }
    DenseMatvec(l.routed_up, moe_latent_, ffn_out_, hidden, latent);
    if (const char* p = std::getenv("HY4_DUMP_SHARED_OUT")) {
      DumpBuffer(p, shared_out_, hidden);
    }
    CheckKernel(hy4_add_rows(ffn_out_, shared_out_, hidden), "shared add");
    if (const char* p = std::getenv("HY4_DUMP_FFN_SUM")) {
      DumpBuffer(p, ffn_out_, hidden);
    }
  }

  // Routed MoE for the one-token unquantized MTP block: BF16 expert matrices
  // have no MMQ path, so each selected expert runs a plain coalesced matvec.
  void MoeBf16(const DeviceLayer& l, std::uint32_t il) {
    const std::uint32_t hidden = config_.hidden_size;
    const std::uint32_t latent = config_.expert_latent;
    const std::uint32_t used = config_.experts_used;
    const std::uint32_t local_ff = plan_.experts.ff_count;
    const float clamp =
        il < config_.swiglu_clamp_exp.size() ? config_.swiglu_clamp_exp[il]
                                             : 0.0F;
    DenseMatvec(l.router, norm_, router_logits_, config_.num_experts, hidden);
    DenseMatvec(l.routed_down, norm_, routed_in_, latent, hidden);
    CheckKernel(hy4_router_topk(
                    router_logits_,
                    l.router_bias.empty() ? nullptr : l.router_bias.as<float>(),
                    1, config_.num_experts, used, config_.expert_weights_scale,
                    selected_, router_weights_),
                "mtp router");
    std::vector<std::int32_t> sel(used);
    Check(hipMemcpy(sel.data(), selected_, used * sizeof(std::int32_t),
                    hipMemcpyDeviceToHost),
          "mtp selected");
    const std::uint32_t type = TypeCode(l.gate_exps.type);
    const std::size_t elem = 2;  // bf16
    const std::size_t gate_stride =
        static_cast<std::size_t>(local_ff) * latent * elem;
    const std::size_t down_stride =
        static_cast<std::size_t>(latent) * local_ff * elem;
    const auto* gate_base = static_cast<const char*>(l.gate_exps.data);
    const auto* up_base = static_cast<const char*>(l.up_exps.data);
    const auto* down_base = static_cast<const char*>(l.down_exps.data);
    for (std::uint32_t u = 0; u < used; ++u) {
      const std::int32_t e = sel[u];
      if (hy4_dense_matvec_coalesced(
              gate_base + static_cast<std::size_t>(e) * gate_stride, type,
              routed_in_, expert_gate_ + static_cast<std::size_t>(u) * local_ff,
              local_ff, latent) == 0 ||
          hy4_dense_matvec_coalesced(
              up_base + static_cast<std::size_t>(e) * gate_stride, type,
              routed_in_, expert_up_ + static_cast<std::size_t>(u) * local_ff,
              local_ff, latent) == 0) {
        throw std::runtime_error("mtp expert gate/up failed");
      }
    }
    CheckKernel(hy4_swiglu_clamp(expert_gate_, expert_up_, expert_mid_,
                                 used * local_ff,
                                 clamp > 1e-6F
                                     ? clamp
                                     : std::numeric_limits<float>::infinity()),
                "mtp expert swiglu");
    for (std::uint32_t u = 0; u < used; ++u) {
      const std::int32_t e = sel[u];
      if (hy4_dense_matvec_coalesced(
              down_base + static_cast<std::size_t>(e) * down_stride, type,
              expert_mid_ + static_cast<std::size_t>(u) * local_ff,
              expert_down_ + static_cast<std::size_t>(u) * latent, latent,
              local_ff) == 0) {
        throw std::runtime_error("mtp expert down failed");
      }
    }
    CheckKernel(hy4_moe_weighted_sum(expert_down_, router_weights_,
                                     moe_latent_, 1, used, latent),
                "mtp expert weighted sum");
    AllReduce(moe_latent_, latent, kArLatentRow);
    DenseMatvec(l.gate_shexp, norm_, shared_gate_, config_.expert_ff, hidden);
    DenseMatvec(l.up_shexp, norm_, shared_up_, config_.expert_ff, hidden);
    CheckKernel(hy4_swiglu_clamp(shared_gate_, shared_up_, shared_mid_,
                                 config_.expert_ff,
                                 std::numeric_limits<float>::infinity()),
                "mtp shared swiglu");
    DenseMatvec(l.down_shexp, shared_mid_, shared_out_, hidden,
                config_.expert_ff);
    DenseMatvec(l.routed_up, moe_latent_, ffn_out_, hidden, latent);
    CheckKernel(hy4_add_rows(ffn_out_, shared_out_, hidden), "mtp shared add");
  }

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
  std::shared_ptr<gufo::models::qwen38_flash_next::rocm::Communicator> comm_;
  State* current_{nullptr};
  std::span<State*> batch_states_{};
  std::vector<std::uint32_t> batch_token_state_;
  std::vector<std::uint32_t> batch_token_pos_;
  mutable std::uint64_t capture_count_{0};
  double dbg_ar_ms_{0.0};
  std::uint64_t dbg_ar_calls_{0};
  std::uint64_t ar_count_{0};
  std::uint32_t ar_chunk_floats_{6u * 1024u * 1024u};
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
  // DFly2 block drafter (replicated on both TP ranks).  See LoadDfly().
  // Geometry lives in the drafter file: the layer count, the block size and
  // the target layer each draft layer reads are properties of the checkpoint.
  // These maxima only size buffers.
  static constexpr std::uint32_t kDflyLayersMax = 8;
  static constexpr std::uint32_t kDflyBlockMax = 8;
  static constexpr std::uint32_t kDflyMaxKeys = 4096;
  static constexpr std::uint32_t kDflyMaxSessions = 6;
  static constexpr std::uint32_t kDflyBatchRows =
      kDflyMaxSessions * kDflyBlockMax;
  bool dfly_loaded_{false};
  std::uint32_t dfly_block_{kDflyBlockMax};
  std::uint32_t dfly_inter_{9216};
  std::vector<std::uint32_t> dfly_taps_{25, 29, 33, 37, 41};
  [[nodiscard]] std::uint32_t DflyLayerCount() const noexcept {
    return static_cast<std::uint32_t>(dfly_layers_.size());
  }
  std::vector<DflyLayer> dfly_layers_;
  DeviceTensor dfly_fuse_enorm_, dfly_fuse_hnorm_, dfly_fuse_eh_,
      dfly_fuse_gate_;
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
  // Step 25: 2-float device scratch for the lockstep TP2 ViT decision. Allocated
  // lazily through NewDevice(), so it is released with every other tracked
  // buffer (like draft_count_) when Impl is destroyed.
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

  void* EnsureSp2Buf(void** buffer, std::size_t* capacity, std::size_t bytes) {
    if (bytes > *capacity) {
      if (*buffer != nullptr) {
        Check(hipFree(*buffer), "free sp2 scratch");
      }
      Check(hipMalloc(buffer, bytes), "alloc sp2 scratch");
      Check(hipMemset(*buffer, 0, bytes), "zero sp2 scratch");
      *capacity = bytes;
    }
    return *buffer;
  }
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
  // Whether session regions map pages on demand: asked of the device once,
  // before the first session; HY4_NO_DEMAND_STATE keeps whole allocations.
  bool DemandMapped() {
    if (!demand_mapped_decided_) {
      demand_mapped_ = std::getenv("HY4_NO_DEMAND_STATE") == nullptr &&
                       gufo::mem::DemandMapped();
      demand_mapped_decided_ = true;
    }
    return demand_mapped_;
  }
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

  void ArmFocus() {
    std::vector<std::uint32_t> words(static_cast<std::size_t>(kFocusLayers) *
                                     kNanProbes * 3);
    for (std::size_t slot = 0; slot < words.size(); slot += 3) {
      // A probe's words: flag, how many values were non-finite, the first.
      words[slot + 1] = 0u;
      words[slot + 2] = 0xffffffffu;
    }
    Check(hipMemcpy(focus_, words.data(), words.size() * sizeof(words[0]),
                    hipMemcpyHostToDevice),
          "nan focus arm");
  }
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
  std::int32_t* step_argmax_{nullptr};
  float* head_argmax_val_{nullptr};
  std::int32_t* head_argmax_idx_{nullptr};
  float* head_tp_buf_{nullptr};
  std::uint32_t head_tp_cap_{0};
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
  float* dfly_tree_pinned_{nullptr};
  std::int32_t* dfly_prev_pinned_{nullptr};
  float* dfly_batch_pinned_{nullptr};
  struct DflyH2dPinned {
    std::int32_t tokens[kDflyBatchRows];
    std::uint32_t rope_pos[kDflyBatchRows];
    const float* spec_h_ptrs[kDflyMaxSessions];
  };
  DflyH2dPinned* dfly_h2d_pinned_{nullptr};
  const float** dfly_spec_h_ptrs_dev_{nullptr};
  hipEvent_t dfly_h2d_ev_{nullptr};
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
  static constexpr std::uint32_t kBatchMetaMaxTokens = 64;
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

  static bool NoStep6() {
    if (const char* v = std::getenv("HY4_NO_STEP6")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step6");
  }

  static bool NoStep6Policy() {
    if (const char* v = std::getenv("HY4_NO_STEP6_POLICY")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step6-policy");
  }

  static bool NoStep7() {
    if (const char* v = std::getenv("HY4_NO_STEP7")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step7");
  }

  static bool NoStep7Pipe() {
    if (const char* v = std::getenv("HY4_NO_STEP7_PIPE")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step7-pipe");
  }

  static bool NoStep7Moe() {
    if (const char* v = std::getenv("HY4_NO_STEP7_MOE")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step7-moe");
  }

  static bool NoStep7Proj() {
    if (const char* v = std::getenv("HY4_NO_STEP7_PROJ")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step7-proj");
  }

  static bool NoStep9() {
    if (const char* v = std::getenv("HY4_NO_STEP9")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step9");
  }

  static bool NoStep9Hc() {
    if (const char* v = std::getenv("HY4_NO_STEP9_HC")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step9-hc");
  }

  static bool NoStep9Swiglu() {
    if (const char* v = std::getenv("HY4_NO_STEP9_SWIGLU")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step9-swiglu");
  }

  static bool NoStep9Idx() {
    if (const char* v = std::getenv("HY4_NO_STEP9_IDX")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step9-idx");
  }

  static bool NoStep9Dfly() {
    if (const char* v = std::getenv("HY4_NO_STEP9_DFLY")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step9-dfly");
  }

  static bool NoStep10() {
    if (const char* v = std::getenv("HY4_NO_STEP10")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step10");
  }

  static bool NoStep10Prep() {
    return Hy4FileExists("/tmp/hy4-no-step10-prep");
  }

  static bool NoStep10Moe() {
    return Hy4FileExists("/tmp/hy4-no-step10-moe");
  }

  static bool NoStep10MoeF16() {
    return Hy4FileExists("/tmp/hy4-no-step10-moe-f16");
  }

  static bool NoStep10Wvb() {
    return Hy4FileExists("/tmp/hy4-no-step10-wvb");
  }

  static bool NoStep12() {
    if (const char* v = std::getenv("HY4_NO_STEP12")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step12");
  }

  static bool NoStep13() {
    if (const char* v = std::getenv("HY4_NO_STEP13")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step13");
  }

  static bool NoStep13Moe() {
    if (const char* v = std::getenv("HY4_NO_STEP13_MOE")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step13-moe");
  }

  static bool NoStep13Dfly() {
    if (const char* v = std::getenv("HY4_NO_STEP13_DFLY")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step13-dfly");
  }

  static bool NoStep13Ar() {
    if (const char* v = std::getenv("HY4_NO_STEP13_AR")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step13-ar");
  }

  static bool NoStep14() {
    if (const char* v = std::getenv("HY4_NO_STEP14")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step14");
  }

  static bool NoStep14Head() {
    if (const char* v = std::getenv("HY4_NO_STEP14_HEAD")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step14-head");
  }

  static bool NoStep14Proj() {
    if (const char* v = std::getenv("HY4_NO_STEP14_PROJ")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step14-proj");
  }

  static bool NoStep14Eng() {
    if (const char* v = std::getenv("HY4_NO_STEP14_ENG")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step14-eng");
  }

  static bool NoStep15() {
    if (const char* v = std::getenv("HY4_NO_STEP15")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step15");
  }

  static bool NoStep15Dfly() {
    if (const char* v = std::getenv("HY4_NO_STEP15_DFLY")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step15-dfly");
  }

  static bool NoStep15Mixed() {
    if (const char* v = std::getenv("HY4_NO_STEP15_MIXED")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step15-mixed");
  }

  static bool NoStep15Pld() {
    if (const char* v = std::getenv("HY4_NO_STEP15_PLD")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step15-pld");
  }

  static bool NoStep16() {
    if (const char* v = std::getenv("HY4_NO_STEP16")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step16");
  }

  static bool NoStep16KvMulti() {
    if (const char* v = std::getenv("HY4_NO_STEP16_KVMULTI")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step16-kvmulti");
  }

  static bool NoStep16HeadsF16() {
    if (const char* v = std::getenv("HY4_NO_STEP16_HEADS_F16")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step16-heads-f16");
  }

  static bool NoStep18() {
    if (const char* v = std::getenv("HY4_NO_STEP18")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step18");
  }

  static bool Step18TreeEnabled() {
    if (NoStep18()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP18_TREE")) {
      if (std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step18-tree");
  }

  static bool NoStep20() {
    if (const char* v = std::getenv("HY4_NO_STEP20")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step20");
  }

  static bool Step20GrammarEnabled() {
    if (NoStep20()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP20_GRAMMAR")) {
      if (std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step20-grammar");
  }

  static bool NoStep21() {
    if (const char* v = std::getenv("HY4_NO_STEP21")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step21");
  }

  static bool Step21FastLoadEnabled() {
    if (NoStep21()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP21_FASTLOAD")) {
      if (std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step21-fastload");
  }

  static bool Step21VisionSp2Enabled() {
    if (NoStep21()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP21_VISSP2")) {
      if (std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step21-vissp2");
  }

  static bool Step21AdaptKEnabled() {
    if (NoStep21()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP21_ADAPTK")) {
      if (std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step21-adaptk");
  }

  static bool NoStep22() {
    if (const char* v = std::getenv("HY4_NO_STEP22")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step22");
  }

  static bool Step22Sp2MidEnabled() {
    if (NoStep22()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP22_SP2MID")) {
      if (std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step22-sp2mid");
  }

  static bool Step22FastLoadEnabled() {
    if (NoStep22()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP22_FASTLOAD")) {
      if (std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step22-fastload");
  }

  // Smallest prompt that still pays off the SP2 split: mid-T prompts (>=256)
  // join the pipeline now that the split rounds to 16 rows instead of 128
  // (ABBA verified -15.2% at 312 tok, -18.2% at 452 tok, -16.3% at 872 tok).
  static std::uint32_t Step22Sp2MinTokens() {
    if (!Step22Sp2MidEnabled()) return 1024u;
    std::uint32_t min_t = 256u;
    if (std::FILE* f = std::fopen("/tmp/hy4-sp2-min-t", "r")) {
      unsigned value = 0u;
      if (std::fscanf(f, "%u", &value) == 1 && value >= 256u) min_t = value;
      std::fclose(f);
    }
    if (const char* v = std::getenv("HY4_SP2_MIN_T")) {
      unsigned value = 0u;
      if (std::sscanf(v, "%u", &value) == 1 && value >= 256u) min_t = value;
    }
    return min_t;
  }

  // ---- Step 23 ------------------------------------------------------------
  // 16-thread direct ::pread weight loading (Track 3; Track 2 mid-T small-tile
  // MoE was honestly rejected after +2.1%..+12.3% same-boot ABBA slowdown).
  static bool NoStep23() {
    if (const char* v = std::getenv("HY4_NO_STEP23")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step23");
  }

  static bool Step23PreadEnabled() {
    if (NoStep23()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP23_PREAD")) {
      if (std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step23-pread");
  }

  // ---- Step 24 ------------------------------------------------------------
  // Track C: FastUploadPool per-worker host scratch (no per-chunk mmap) and
  // lockstep TP2 data-parallel ViT (rank 0 encodes the even image of a pair,
  // rank 1 the odd one, each rank's embedding exchanged over RDMA).
  // (POSIX_FADV_RANDOM was benchmarked +9s slower on cold boot because it
  // disabled async kernel readahead overlap in UploadExpertCols; rejected.)
  static bool NoStep24() {
    if (const char* v = std::getenv("HY4_NO_STEP24")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step24");
  }

  static bool Step24MultiImgDpEnabled() {
    if (NoStep24()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP24_IMGDP")) {
      if (std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step24-imgdp");
  }

  // ---- Step 25 ------------------------------------------------------------
  // Track 3: single high-res image TP2 parallel ViT. The 27 ViT layers are
  // split across the two ranks (8 heads/rank attention, 2160/2144 FFN) with a
  // BF16 AllReduce after attn_out and ffn_down. Only images at or above
  // Step25TpVitMinPatches() take this path; a 1024x1024 image stays single-GPU
  // and pays zero RDMA. Multi-image pairs keep using Step 24 data parallelism.
  static bool NoStep25() {
    if (const char* v = std::getenv("HY4_NO_STEP25")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step25");
  }

  static bool Step25TpVitEnabled() {
    if (NoStep25()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP25_TPVIT")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step25-tpvit");
  }

  // 8192 patches = 1536x1536; 1024x1024 (4096 patches) stays single-GPU.
  static std::uint32_t Step25TpVitMinPatches() {
    std::uint32_t min_patches = 8192u;
    if (std::FILE* f = std::fopen("/tmp/hy4-vit-tp-min-patches", "r")) {
      unsigned value = 0u;
      if (std::fscanf(f, "%u", &value) == 1 && value > 0u) {
        min_patches = value;
      }
      std::fclose(f);
    }
    if (const char* v = std::getenv("HY4_VIT_TP_MIN_PATCHES")) {
      unsigned value = 0u;
      if (std::sscanf(v, "%u", &value) == 1 && value > 0u) {
        min_patches = value;
      }
    }
    return min_patches;
  }

  static bool NoStep16Triple9() {
    if (const char* v = std::getenv("HY4_NO_STEP16_TRIPLE9")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step16-triple9");
  }

  void RefreshStep5bToggles() {
    auto disabled = [](const char* env_name, const char* file_path) {
      if (const char* v = std::getenv(env_name)) {
        if (std::strcmp(v, "0") != 0) return true;
      }
      return Hy4FileExists(file_path);
    };
    const bool off = disabled("HY4_NO_STEP5B", "/tmp/hy4-no-step5b");
    step5b_idx_f16pool_ =
        !off && !disabled("HY4_NO_IDX_F16POOL", "/tmp/hy4-no-idx-f16pool");
    step5b_idx_prep_opt_ =
        !off && !disabled("HY4_NO_IDX_PREP_OPT", "/tmp/hy4-no-idx-prep-opt");
    step5b_f32_proj_fast_ =
        !off && !disabled("HY4_NO_F32_PROJ_FAST", "/tmp/hy4-no-f32-proj-fast");
  }

  void SyncIndexerPoolF16(IndexerState& st, std::uint32_t target,
                          std::uint32_t width) {
    if (st.pool_f16 == nullptr || st.pool_norm == nullptr || width != 128u) {
      return;
    }
    if (st.pool_f16_synced > target) {
      st.pool_f16_synced = target;
      return;
    }
    if (st.pool_f16_synced < target) {
      CheckKernel(hy4_indexer_sync_pool_f16(st.pool, st.pool_f16, st.pool_norm,
                                            st.pool_f16_synced, target, width),
                  "indexer sync pool f16");
      st.pool_f16_synced = target;
    }
  }

  void EnsureBatchMeta() {
    if (batch_meta_host_ != nullptr) return;
    const std::size_t bytes =
        static_cast<std::size_t>(run_layers_) * 2 * sizeof(BatchLayerMeta);
    Check(hipHostMalloc(&batch_meta_host_, bytes), "alloc batch meta host");
    Check(hipMalloc(&batch_meta_dev_, bytes), "alloc batch meta dev");
  }

  void EnsureBatchKvTables() {
    if (batch_kv_host_ != nullptr) return;
    const std::size_t bytes = 2 * sizeof(BatchKvTables);
    Check(hipHostMalloc(&batch_kv_host_, bytes), "alloc batch kv host");
    Check(hipMalloc(&batch_kv_dev_, bytes), "alloc batch kv dev");
  }

  /// Populates and asynchronously uploads the per-token state/position and
  /// KV-cache pointer tail of `BatchLayerMeta` for layer `il`.
  BatchLayerMeta* UploadMlaBatchMeta(
      std::uint32_t il, std::span<const std::uint32_t> tok_state,
      std::span<const std::uint32_t> tok_pos, std::uint32_t* max_pos_out) {
    EnsureBatchMeta();
    const std::size_t meta_idx =
        static_cast<std::size_t>(batch_meta_slot_) * run_layers_ + il;
    BatchLayerMeta& hmeta = batch_meta_host_[meta_idx];
    BatchLayerMeta* dmeta = &batch_meta_dev_[meta_idx];
    std::uint32_t max_pos = 0;
    for (std::size_t s = 0; s < batch_states_.size(); ++s) {
      hmeta.kv_by_state[s] = batch_states_[s]->kv_cache[il];
    }
    const std::uint32_t n = static_cast<std::uint32_t>(tok_state.size());
    for (std::uint32_t t = 0; t < n; ++t) {
      hmeta.tok_state[t] = tok_state[t];
      hmeta.q_pos[t] = static_cast<std::int32_t>(tok_pos[t]);
      max_pos = std::max(max_pos, tok_pos[t]);
    }
    const std::size_t tail_off = offsetof(BatchLayerMeta, kv_by_state);
    Check(hipMemcpyAsync(reinterpret_cast<char*>(dmeta) + tail_off,
                         reinterpret_cast<const char*>(&hmeta) + tail_off,
                         sizeof(BatchLayerMeta) - tail_off,
                         hipMemcpyHostToDevice, nullptr),
          "batch mla meta upload");
    if (max_pos_out != nullptr) *max_pos_out = max_pos;
    return dmeta;
  }
};


Hy4Engine::Hy4Engine(
    std::string model_path, std::uint32_t rank, std::uint32_t world,
    std::uint32_t context, std::uint32_t layers, std::uint32_t pad_gib,
    std::shared_ptr<gufo::models::qwen38_flash_next::rocm::Communicator> comm,
    std::string vision_model_path, std::uint32_t vision_max_pixels)
    : impl_(std::make_unique<Impl>(std::move(model_path), rank, world, context,
                                   layers, pad_gib, std::move(comm),
                                   std::move(vision_model_path),
                                   vision_max_pixels)) {}

Hy4Engine::~Hy4Engine() = default;

void Hy4Engine::Load() { impl_->Load(); }

bool Hy4Engine::HasVision() const { return impl_->HasVision(); }

const Hy4VisionConfig& Hy4Engine::VisionConfig() const {
  return impl_->VisionConfig();
}

const std::string& Hy4Engine::VisionIdentity() const {
  return impl_->VisionIdentity();
}

void Hy4Engine::PrepareVisionForServing() { impl_->PrepareVisionForServing(); }

void Hy4Engine::ConfigureVision(State& state,
                                std::shared_ptr<const Hy4VisionPrompt> prompt) {
  impl_->ConfigureVision(state, std::move(prompt));
}

std::shared_ptr<Hy4Engine::State> Hy4Engine::NewState() {
  auto state = std::make_shared<State>();
  impl_->AllocateState(*state);
  return state;
}

void Hy4Engine::Reset(State& state) { impl_->Reset(state); }

void Hy4Engine::Prefill(State& state, std::span<const int> tokens,
                        bool want_logits) {
  impl_->Prefill(state, tokens, want_logits);
}

void Hy4Engine::PrefillChunk(State& state, std::span<const int> tokens,
                             bool want_logits) {
  impl_->Prefill(state, tokens, want_logits);
}
void Hy4Engine::PrefillBatch(std::span<State*> states,
                             std::span<const int> tokens,
                             std::vector<std::int32_t>* argmax,
                             std::span<const std::uint32_t> positions) {
  impl_->PrefillBatch(states, tokens, argmax, positions);
}
void Hy4Engine::PrefillBatchRows(
    std::span<State*> states, std::span<const int> tokens,
    std::span<const std::uint32_t> state_indices,
    std::span<const std::uint32_t> positions,
    std::vector<std::int32_t>* argmax, bool need_full_logits,
    std::uint32_t argmax_first, bool rank0_only_logits) {
  impl_->PrefillBatchRows(states, tokens, state_indices, positions, argmax,
                          need_full_logits, argmax_first, rank0_only_logits);
}
void Hy4Engine::SaveBatchSpecRow(State& state, std::uint32_t row) {
  impl_->SaveBatchSpecRow(state, row);
}
std::size_t Hy4Engine::StateTokenCount(const State& state) const {
  return impl_->StateTokenCount(state);
}
bool Hy4Engine::HasSpecHidden(const State& state) const {
  return impl_->HasSpecHidden(state);
}
void Hy4Engine::PrepareBatchSpecState(State& state, std::uint32_t rows) {
  impl_->PrepareBatchSpecState(state, rows);
}
void Hy4Engine::CommitBatchSpecState(State& state, std::size_t keep,
                                     std::uint32_t accepted) {
  impl_->CommitBatchSpecState(state, keep, accepted);
}
std::vector<int> Hy4Engine::DraftNext(State& state, int token,
                                      std::uint32_t count) {
  return impl_->DraftNext(state, token, count);
}
bool Hy4Engine::DraftBatchNext(std::span<State*> states,
                               std::span<const int> anchors,
                               std::span<const std::uint32_t> counts,
                               std::span<std::vector<int>> drafts,
                               float min_accept, bool* out_tp_synced) {
  return impl_->DflyDraftBatch(states, anchors, counts, drafts, min_accept,
                               out_tp_synced);
}
void Hy4Engine::SyncBatchSpec(std::span<int> firsts,
                              std::span<std::vector<int>> drafts,
                              std::uint32_t max_drafts) {
  impl_->SyncBatchSpec(firsts, drafts, max_drafts);
}
void Hy4Engine::CopyBatchLogits(std::size_t tokens,
                                std::span<float> out) const {
  impl_->CopyBatchLogits(tokens, out);
}
void Hy4Engine::CopyBatchLogitsRange(std::size_t row_offset, std::size_t rows,
                                     std::span<float> out) const {
  impl_->CopyBatchLogitsRange(row_offset, rows, out);
}
void Hy4Engine::SyncBatchVerifyDecisions(
    std::span<BatchVerifyDecision> decisions) {
  impl_->SyncBatchVerifyDecisions(decisions);
}
std::uint32_t Hy4Engine::Rank() const { return impl_->rank_; }
std::uint32_t Hy4Engine::WorldSize() const {
  return impl_->comm_ ? impl_->comm_->world_size() : 1u;
}

std::vector<float> Hy4Engine::Evaluate(State& state, int token,
                                       bool want_logits) {
  return impl_->Evaluate(state, token, want_logits);
}

std::vector<float> Hy4Engine::LogitsHost() { return impl_->LogitsHost(); }

std::vector<float> Hy4Engine::LogitsHost(const State& state) {
  return impl_->LogitsHost(state);
}

void Hy4Engine::SetStateLogits(State& state, std::span<const float> values) {
  impl_->SetStateLogits(state, values);
}

int Hy4Engine::MtpPredictNext(int token, std::uint32_t pos) {
  return impl_->MtpPredictNext(token, pos);
}

int Hy4Engine::MtpPredictFrom(const float* h_host, int token,
                              std::uint32_t pos) {
  return impl_->MtpPredictFrom(h_host, token, pos);
}

bool Hy4Engine::SyncRank0Flag(bool local_flag) {
  return impl_->SyncRank0Flag(local_flag);
}

std::vector<int> Hy4Engine::SpeculativeDecode(
    State& state, int token, std::uint32_t drafts, std::uint32_t* accepted,
    const ConstraintPicker* picker, bool first_fresh, int* synced_first,
    const SampleVerifier* verifier) {
  std::uint32_t drafted = 0;
  return impl_->SpeculativeDecode(state, token, drafts, accepted, &drafted,
                                  picker, first_fresh, synced_first, verifier);
}

std::vector<float> Hy4Engine::MtpLogitsHost() {
  return impl_->mtp_logits_;
}

std::uint64_t Hy4Engine::AllReduceCount() const { return impl_->ar_count_; }

std::uint32_t Hy4Engine::LastSpecCycleConsumed() const {
  return impl_->last_consumed_;
}

std::vector<float> Hy4Engine::LastHiddenHost() {
  std::vector<float> h(impl_->config_.hidden_size);
  Check(hipMemcpy(h.data(), impl_->final_norm_,
                  h.size() * sizeof(float), hipMemcpyDeviceToHost),
        "hidden host");
  return h;
}

const Config& Hy4Engine::config() const { return impl_->config(); }

const gufo::core::GgufReader* Hy4Engine::reader_for_tokenizer() const {
  return impl_->reader_for_tokenizer();
}

std::uint32_t Hy4Engine::Context() const { return impl_->Context(); }
std::uint32_t Hy4Engine::RunLayers() const { return impl_->RunLayers(); }

std::size_t Hy4Engine::WeightBytes() const { return impl_->WeightBytes(); }

std::size_t Hy4Engine::StateBytes() const { return impl_->StateBytes(); }

std::size_t Hy4Engine::FixedStateBytes() const {
  return impl_->FixedStateBytes();
}

std::size_t Hy4Engine::DemandStateBytes() const {
  return impl_->DemandStateBytes();
}

bool Hy4Engine::DemandMapped() const { return impl_->DemandMapped(); }

std::shared_ptr<gufo::mem::StateAccount> Hy4Engine::StateAccount(
    const State& state) const {
  return state.account;
}

std::uint32_t Hy4Engine::ChunkTokens() const { return impl_->chunk_tokens_; }

void Hy4Engine::CaptureStatePiece(const State& state, std::size_t offset,
                                  std::span<std::byte> out) const {
  impl_->CaptureStatePiece(state, offset, out);
}

void Hy4Engine::LoadStatePiece(State& state, std::size_t offset,
                               std::span<const std::byte> in) {
  impl_->LoadStatePiece(state, offset, in);
}

void Hy4Engine::CommitRestore(State& state) { impl_->CommitRestore(state); }

bool Hy4Engine::BeginTpOperation(std::uint64_t index, std::string* error) {
  return !impl_->comm_ || impl_->comm_->BeginOperation(index, error);
}

bool Hy4Engine::EndTpOperation(std::uint64_t index, std::string* error) {
  return !impl_->comm_ || impl_->comm_->EndOperation(index, error);
}

bool Hy4Engine::Drain(std::string* error) {
  const auto start = std::chrono::steady_clock::now();
  const bool trace = std::getenv("HY4_DRAIN_DEBUG") != nullptr;
  if (trace) {
    const hipError_t q = hipStreamQuery(nullptr);
    std::fprintf(stderr, "[drain] query before=%s\n", hipGetErrorString(q));
  }
  const hipError_t sync_rc = hipStreamSynchronize(nullptr);
  const auto synced = std::chrono::steady_clock::now();
  if (trace) {
    const hipError_t q = hipStreamQuery(nullptr);
    std::fprintf(stderr, "[drain] sync=%.1f ms query after=%s\n",
                 std::chrono::duration<double, std::milli>(synced - start)
                     .count(),
                 hipGetErrorString(q));
  }
  if (sync_rc != hipSuccess) {
    if (error != nullptr) *error = "HIP stream drain failed";
    return false;
  }
  if (impl_->eval_start_ != nullptr && impl_->eval_end_ != nullptr &&
      std::getenv("HY4_DETAIL_TIMING") != nullptr) {
    float gpu_ms = 0.0F;
    (void)hipEventElapsedTime(&gpu_ms, impl_->eval_start_, impl_->eval_end_);
    std::fprintf(stderr, "[hy4] eval gpu %.1f ms\n", gpu_ms);
  }
  const bool ok = !impl_->comm_ || impl_->comm_->CheckQueued(error);
  if (std::getenv("HY4_DETAIL_TIMING") != nullptr) {
    const auto done = std::chrono::steady_clock::now();
    std::fprintf(stderr, "[hy4] drain sync %.1f check %.1f ms\n",
                 std::chrono::duration<double, std::milli>(synced - start)
                     .count(),
                 std::chrono::duration<double, std::milli>(done - synced)
                     .count());
  }
  return ok;
}

std::size_t Hy4Engine::LayerCount() const { return impl_->LayerCount(); }
bool Hy4Engine::LayerIsSwa(std::uint32_t layer) const {
  return impl_->LayerIsSwa(layer);
}
bool Hy4Engine::LayerHasIndexer(std::uint32_t layer) const {
  return impl_->LayerHasIndexer(layer);
}
std::size_t Hy4Engine::KvRowBytes() const { return impl_->KvRowBytes(); }
std::size_t Hy4Engine::KvRows(std::uint32_t layer) const {
  return impl_->KvRows(layer);
}
std::size_t Hy4Engine::IndexerRowBytes() const { return impl_->IndexerRowBytes(); }
std::size_t Hy4Engine::IndexerPoolRows() const { return impl_->IndexerPoolRows(); }
void Hy4Engine::CopyKvRowsOut(const State& state, std::uint32_t layer,
                              std::size_t first, std::size_t end,
                              std::span<std::byte> out) const {
  impl_->CopyKvRowsOut(state, layer, first, end, out);
}
void Hy4Engine::CopyKvRowsIn(State& state, std::uint32_t layer,
                             std::size_t first, std::size_t end,
                             std::span<const std::byte> in,
                             gufo::hip::TransferStream* transfer,
                             std::size_t valid_rows) {
  impl_->CopyKvRowsIn(state, layer, first, end, in, transfer, valid_rows);
}
void Hy4Engine::CopyIndexerRowsOut(const State& state, std::uint32_t layer,
                                   std::uint32_t which, std::size_t first,
                                   std::size_t end,
                                   std::span<std::byte> out) const {
  impl_->CopyIndexerRowsOut(state, layer, which, first, end, out);
}
void Hy4Engine::CopyIndexerRowsIn(State& state, std::uint32_t layer,
                                  std::uint32_t which, std::size_t first,
                                  std::size_t end,
                                  std::span<const std::byte> in,
                                  gufo::hip::TransferStream* transfer,
                                  std::size_t valid_rows) {
  impl_->CopyIndexerRowsIn(state, layer, which, first, end, in, transfer,
                           valid_rows);
}
void Hy4Engine::CopyTokenRowsOut(const State& state, std::size_t first,
                                 std::size_t end,
                                 std::span<std::byte> out) const {
  impl_->CopyTokenRowsOut(state, first, end, out);
}
void Hy4Engine::CopyTokenRowsIn(State& state, std::size_t first,
                                std::size_t end,
                                std::span<const std::byte> in) {
  impl_->CopyTokenRowsIn(state, first, end, in);
}
void Hy4Engine::BeginRowRestore(State& state, std::size_t valid_rows) {
  impl_->BeginRowRestore(state, valid_rows);
}
void Hy4Engine::CommitRowRestore(State& state, std::size_t valid_rows) {
  impl_->CommitRowRestore(state, valid_rows);
}
void Hy4Engine::ReconcilePosition(State& state, std::size_t valid_rows) {
  impl_->ReconcilePosition(state, valid_rows);
}

std::size_t Hy4Engine::LogitsBytes() const { return impl_->LogitsBytes(); }
void Hy4Engine::CopyLogitsOut(std::span<std::byte> out) const {
  impl_->CopyLogitsOut(out);
}
void Hy4Engine::CopyLogitsIn(std::span<const std::byte> in) {
  impl_->CopyLogitsIn(in);
}
std::size_t Hy4Engine::PrivateStateBytes() const {
  return impl_->PrivateStateBytes();
}
void Hy4Engine::CopyPrivateOut(const State& state,
                               std::span<std::byte> out) const {
  impl_->CopyPrivateOut(state, out);
}
void Hy4Engine::CopyPrivateIn(State& state, std::span<const std::byte> in,
                              gufo::hip::TransferStream* transfer) {
  impl_->CopyPrivateIn(state, in, transfer);
}

}  // namespace gufo::models::hy4_flash
