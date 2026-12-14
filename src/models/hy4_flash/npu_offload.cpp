#include "src/models/hy4_flash/npu_offload.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"

// Stage-30 Arena-2 epilogues. `hy4_ops.hpp` is owned by another track, so the
// prototypes live here and match `kernels/rocm/hy4_npu.hip.cpp` verbatim.
extern "C" int hy4_npu_swiglu_epilogue_f16(const std::uint16_t* c_bf16,
                                            void* out_f16,
                                            std::uint32_t rows,
                                            std::uint32_t half_n,
                                            hipStream_t stream);
extern "C" int hy4_npu_linear_add_epilogue_f32(const std::uint16_t* c_bf16,
                                                float* out_f32,
                                                std::uint32_t rows,
                                                std::uint32_t n,
                                                hipStream_t stream);

namespace gufo::models::hy4_flash {

namespace {

constexpr std::uint32_t kBand = 512u;
constexpr std::uint32_t kColGroup = 1024u;
constexpr std::uint32_t kTileWords = 2304u;
constexpr std::size_t kMaxArenaBytes = std::size_t(512) << 22;  // 2 GiB bfpgemm limit
constexpr std::size_t kMaxABoBytes = std::size_t(16) << 20;     // 16 MiB
constexpr std::size_t kMaxCBoBytes = std::size_t(32) << 20;     // 32 MiB
constexpr std::size_t kParallelCopyThreshold = std::size_t(2) << 20;  // 2 MiB

// Stage-30: `arena2_` holds the 5 dense `Q8_0` prefill ops; it must stay inside
// bfpgemm's 2 GiB weight-arena limit.
constexpr std::size_t kMaxArena2Bytes = std::size_t(512) << 22;  // 2 GiB

bool FileExists(const char* path) {
  if (std::FILE* f = std::fopen(path, "r")) {
    std::fclose(f);
    return true;
  }
  return false;
}

bool EnvEnabled(const char* name) {
  const char* v = std::getenv(name);
  return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

std::uint32_t ReadUintToggle(const char* file_path, const char* env_name,
                             std::uint32_t fallback) {
  if (file_path != nullptr) {
    if (std::FILE* f = std::fopen(file_path, "r")) {
      unsigned long long v = 0;
      const int rc = std::fscanf(f, "%llu", &v);
      std::fclose(f);
      if (rc == 1) {
        return static_cast<std::uint32_t>(
            std::min<unsigned long long>(v, UINT32_MAX));
      }
    }
  }
  if (env_name != nullptr) {
    if (const char* s = std::getenv(env_name)) {
      if (s[0] != '\0') {
        char* end = nullptr;
        const unsigned long long v = std::strtoull(s, &end, 10);
        if (end != s) {
          return static_cast<std::uint32_t>(
              std::min<unsigned long long>(v, UINT32_MAX));
        }
      }
    }
  }
  return fallback;
}

std::uint32_t StripWordsForK(std::uint32_t k) {
  (void)k;
  return (kBand / 4u) * (512u / 8u) * 9u / 4u;  // 18432 words per kc-strip
}

std::uint32_t MaxSlotRowsForShape(std::uint32_t n, std::uint32_t k) {
  const std::uint32_t kc = (k + 511u) / 512u;
  const std::uint32_t groups = (n + kColGroup - 1u) / kColGroup;
  if (kc == 0 || groups == 0) return 0u;
  const std::size_t a_per_band =
      static_cast<std::size_t>(4u) * kc * StripWordsForK(k) * 4u;
  const std::size_t c_per_band =
      static_cast<std::size_t>(8u) * groups * kBand * 128u * 2u;
  const std::size_t max_bands_a = kMaxABoBytes / a_per_band;
  const std::size_t max_bands_c = kMaxCBoBytes / c_per_band;
  return static_cast<std::uint32_t>(std::min(max_bands_a, max_bands_c) * kBand);
}

std::size_t ArenaBytesForShape(std::uint32_t n, std::uint32_t k) {
  const std::uint32_t groups = (n + kColGroup - 1u) / kColGroup;
  const std::uint32_t kp = ((k + 511u) / 512u) * 512u;
  const std::uint32_t kb = kp / 64u;
  return static_cast<std::size_t>(groups) * 8u * kb * kTileWords * 4u;
}

bool ShapeSupportedDims(std::uint32_t n, std::uint32_t k) {
  const std::uint32_t groups = (n + kColGroup - 1u) / kColGroup;
  const std::uint32_t kb = k / 64u;
  // bfpgemm shim DMA wraps are bounded by 1023.
  if (kb > 1023u || groups * kb > 1023u) return false;
  return MaxSlotRowsForShape(n, k) >= kBand;
}

bool ShapeSupported(const Hy4NpuTensorDesc& t) {
  if (t.q8_data == nullptr || t.type != gufo::core::GgmlType::kQ8_0 ||
      t.rows == 0u || t.cols == 0u || (t.cols % 512u) != 0u ||
      (t.rows % kColGroup) != 0u) {
    return false;
  }
  return ShapeSupportedDims(t.rows, t.cols);
}

/// Raw byte size of a `Q8_0` weight matrix [rows, cols] (`cols % 32 == 0`).
std::size_t Q8RawBytes(std::uint32_t rows, std::uint32_t cols) {
  return static_cast<std::size_t>(rows) * (cols / 32u) * 34u;
}

/// `kShexpGateUp` consumes two `Q8_0` tensors stacked on the row axis, so both
/// halves must share `cols`, the same output width (SwiGLU pairs row `i` of
/// `gate` with row `i` of `up`), and the stack must land on whole tiles.
bool ShexpStackSupported(const Hy4NpuTensorDesc& gate,
                         const Hy4NpuTensorDesc& up) {
  if (gate.q8_data == nullptr || up.q8_data == nullptr) return false;
  if (gate.type != gufo::core::GgmlType::kQ8_0 ||
      up.type != gufo::core::GgmlType::kQ8_0) {
    return false;
  }
  if (gate.rows == 0u || gate.cols == 0u || gate.rows != up.rows ||
      gate.cols != up.cols) {
    return false;
  }
  if ((gate.cols % 512u) != 0u) return false;
  // SwiGLU epilogue indexes the `up` half at column `half_n + col`, so the
  // half width must be a whole number of 128-column bfpgemm tiles.
  if ((gate.rows % 128u) != 0u) return false;
  const std::uint32_t n = gate.rows + up.rows;
  if ((n % kColGroup) != 0u) return false;
  return ShapeSupportedDims(n, gate.cols);
}

void CheckHipLocal(hipError_t status, const char* what) {
  if (status != hipSuccess) {
    throw std::runtime_error(std::string(what) + ": " +
                             hipGetErrorString(status));
  }
}

}  // namespace

std::unique_ptr<Hy4NpuOffload> Hy4NpuOffload::Open(
    std::span<const Hy4NpuLayerConfig> layers) {
  if (EnvEnabled("HY4_NO_NPU")) {
    std::fprintf(stderr, "[npu] event=disabled reason=HY4_NO_NPU\n");
    return nullptr;
  }

  std::unique_ptr<Hy4NpuOffload> out(new Hy4NpuOffload());
  out->meta_.resize(layers.size());

  const bool arena2_opt_in =
      EnvEnabled("HY4_STEP30_NPU_ARENA2") && !EnvEnabled("HY4_NO_STEP30") &&
      !EnvEnabled("HY4_NO_STEP30_NPU");
  const std::uint32_t init_eng_cnt = [&]() {
    std::uint32_t c = 0;
    for (std::size_t i = 0; i < layers.size(); ++i) {
      LayerMeta& lm = out->meta_[i];
      lm.is_swa = layers[i].is_swa;
      const Hy4NpuTensorDesc* src_ops[kNumOps] = {
          &layers[i].attn_gate, &layers[i].engram_kv,
          &layers[i].wo,        &layers[i].gate_shexp,
          &layers[i].down_shexp, &layers[i].routed_up,
          &layers[i].wq_a,      &layers[i].wq_b,
      };
      for (int op = 0; op < kNumOps; ++op) {
        OpMeta& m = lm.ops[op];
        const bool stacked = (op == static_cast<int>(Hy4NpuOp::kShexpGateUp));
        if (stacked) {
          if (!ShexpStackSupported(layers[i].gate_shexp,
                                   layers[i].up_shexp)) {
            continue;
          }
          m.q8_data = layers[i].gate_shexp.q8_data;
          m.q8_data2 = layers[i].up_shexp.q8_data;
          m.n = layers[i].gate_shexp.rows + layers[i].up_shexp.rows;
          m.k = layers[i].gate_shexp.cols;
        } else {
          if (!ShapeSupported(*src_ops[op])) continue;
          m.q8_data = src_ops[op]->q8_data;
          m.n = src_ops[op]->rows;
          m.k = src_ops[op]->cols;
        }
        m.eligible = true;
        const int first_arena2_op = static_cast<int>(Hy4NpuOp::kShexpGateUp);
        m.arena_idx = (op >= first_arena2_op) ? 1u : 0u;
        m.arena_bytes = ArenaBytesForShape(m.n, m.k);
        if (m.arena_idx == 0u || arena2_opt_in) {
          ++out->eligible_ops_;
        }
        if (op == static_cast<int>(Hy4NpuOp::kEngramKv)) ++c;
      }
    }
    return c;
  }();

  if (out->eligible_ops_ == 0u) {
    std::fprintf(stderr, "[npu] event=init_skipped reason=no_eligible_ops\n");
    return nullptr;
  }

  std::size_t est_max = 0;
  std::uint32_t est_cnt = 0;
  const std::size_t est_bytes =
      out->BuildTierLayout(/*allow_eng=*/!EnvEnabled("HY4_NO_NPU_ENGRAM"),
                           /*allow_wo_swa=*/!EnvEnabled("HY4_NO_NPU_WO"),
                           /*allow_wo_mla=*/!EnvEnabled("HY4_NO_NPU_WO"),
                           &est_max, &est_cnt);
  if (est_bytes == 0u || est_cnt == 0u) {
    std::fprintf(stderr, "[npu] event=init_skipped reason=empty_layout\n");
    return nullptr;
  }

  std::uint32_t est2_cnt = 0;
  std::size_t est2_bytes = 0;
  if (arena2_opt_in) {
    est2_bytes = out->BuildArena2Layout(
        /*allow_shexp=*/!EnvEnabled("HY4_NO_STEP30_NPU_SHEXP"),
        /*allow_routed_up=*/!EnvEnabled("HY4_NO_STEP30_NPU_ROUTED_UP"),
        /*allow_wqa=*/!EnvEnabled("HY4_NO_STEP30_NPU_WQA"),
        /*allow_wqb=*/!EnvEnabled("HY4_NO_STEP30_NPU_WQB"), &est2_cnt);
  }

  try {
    const auto infos = gufo::npu::ProbeDevices();
    if (infos.empty()) {
      std::fprintf(stderr, "[npu] event=init_skipped reason=probe_empty\n");
      return nullptr;
    }
    out->dev_ = gufo::npu::Device::Open(0);
    const auto dir = gufo::npu::FindDesign("bfpgemm");
    out->prog_ = gufo::npu::Program::Load(out->dev_, dir / "bfpgemm.xclbin");
    out->gen_ = gufo::npu::DispatchLibrary::Open(
        dir / "bfpgemm_dispatch.so", 16);
    std::fprintf(stderr,
                 "[npu] event=opened dev=%s layers=%zu ops=%u engram_ops=%u "
                 "est_arena_mib=%.2f est_arena2_mib=%.2f arena2_ops=%u\n",
                 out->dev_.name().c_str(), layers.size(), est_cnt, init_eng_cnt,
                 static_cast<double>(est_bytes) / (1024.0 * 1024.0),
                 static_cast<double>(est2_bytes) / (1024.0 * 1024.0), est2_cnt);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[npu] event=init_skipped reason=%s\n", e.what());
    return nullptr;
  }

  return out;
}

Hy4NpuOffload::~Hy4NpuOffload() {
  DrainAll();
  {
    std::lock_guard lock(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  if (worker_.joinable()) worker_.join();

  {
    std::lock_guard lock(copy_mu_);
    copy_stop_ = true;
  }
  copy_cv_.notify_all();
  for (int i = 0; i < kCopyHelpers; ++i) {
    if (copy_workers_[i].joinable()) copy_workers_[i].join();
  }

  for (int i = 0; i < 2; ++i) {
    if (slots_[i].ev_src_ready != nullptr) {
      (void)hipEventDestroy(slots_[i].ev_src_ready);
    }
    if (slots_[i].ev_packed != nullptr) {
      (void)hipEventDestroy(slots_[i].ev_packed);
    }
    if (slots_[i].ev_c_consumed != nullptr) {
      (void)hipEventDestroy(slots_[i].ev_c_consumed);
    }
    if (slots_[i].zero_copy_a && slots_[i].a_bo.data() != nullptr) {
      (void)hipHostUnregister(slots_[i].a_bo.data());
    }
    if (slots_[i].zero_copy_c && slots_[i].c_bo.data() != nullptr) {
      (void)hipHostUnregister(slots_[i].c_bo.data());
    }
    if (slots_[i].pin_a != nullptr) (void)hipHostFree(slots_[i].pin_a);
    if (slots_[i].pin_c != nullptr) (void)hipHostFree(slots_[i].pin_c);
  }
  if (pack_stream_ != nullptr) (void)hipStreamDestroy(pack_stream_);
}

std::size_t Hy4NpuOffload::BuildTierLayout(bool allow_eng, bool allow_wo_swa,
                                           bool allow_wo_mla,
                                           std::size_t* out_max_layer_bytes,
                                           std::uint32_t* out_loaded_ops) {
  std::size_t offset = 0;
  std::size_t max_bytes = 0;
  std::uint32_t loaded_ops = 0;
  for (auto& lm : meta_) {
    for (int op = 0; op < 3; ++op) {
      OpMeta& m = lm.ops[op];
      m.loaded = false;
      m.arena_offset = 0;
      m.b_words = 0;
      if (!m.eligible) continue;
      if (op == static_cast<int>(Hy4NpuOp::kEngramKv) && !allow_eng) continue;
      if (op == static_cast<int>(Hy4NpuOp::kAttnWo)) {
        if (lm.is_swa && !allow_wo_swa) continue;
        if (!lm.is_swa && !allow_wo_mla) continue;
      }
      m.loaded = true;
      m.arena_offset = offset;
      m.b_words = static_cast<std::uint32_t>(offset / 4u);
      offset += m.arena_bytes;
      max_bytes = std::max(max_bytes, m.arena_bytes);
      ++loaded_ops;
    }
  }
  if (out_max_layer_bytes != nullptr) *out_max_layer_bytes = max_bytes;
  if (out_loaded_ops != nullptr) *out_loaded_ops = loaded_ops;
  return offset;
}

std::size_t Hy4NpuOffload::BuildArena2Layout(bool allow_shexp,
                                             bool allow_routed_up,
                                             bool allow_wqa, bool allow_wqb,
                                             std::uint32_t* out_loaded_ops) {
  std::size_t offset = 0;
  std::uint32_t loaded_ops = 0;
  for (auto& lm : meta_) {
    for (int op = static_cast<int>(Hy4NpuOp::kShexpGateUp); op < kNumOps;
         ++op) {
      OpMeta& m = lm.ops[op];
      m.loaded = false;
      m.arena_offset = 0;
      m.b_words = 0;
      if (!m.eligible || m.arena_idx != 1u) continue;
      if (op == static_cast<int>(Hy4NpuOp::kShexpGateUp) ||
          op == static_cast<int>(Hy4NpuOp::kShexpDown)) {
        if (!allow_shexp) continue;
      } else if (op == static_cast<int>(Hy4NpuOp::kRoutedUp)) {
        if (!allow_routed_up) continue;
      } else if (op == static_cast<int>(Hy4NpuOp::kWqA)) {
        if (!allow_wqa) continue;
      } else if (op == static_cast<int>(Hy4NpuOp::kWqB)) {
        if (!allow_wqb) continue;
      }
      m.loaded = true;
      m.arena_offset = offset;
      m.b_words = static_cast<std::uint32_t>(offset / 4u);
      offset += m.arena_bytes;
      ++loaded_ops;
    }
  }
  if (out_loaded_ops != nullptr) *out_loaded_ops = loaded_ops;
  return offset;
}

bool Hy4NpuOffload::EnsureArenaUploaded() {
  if (arena_ready_.load(std::memory_order_acquire)) return true;
  if (permanently_failed_.load(std::memory_order_acquire)) return false;

  std::lock_guard init_lock(init_mu_);
  if (arena_ready_.load(std::memory_order_acquire)) return true;
  if (permanently_failed_.load(std::memory_order_acquire)) return false;

  std::uint8_t* pin_w = nullptr;
  try {
    const auto t0 = std::chrono::steady_clock::now();
    const bool allow_eng =
        !EnvEnabled("HY4_NO_NPU_ENGRAM") && !FileExists("/tmp/hy4-no-npu-engram");
    const bool allow_wo =
        !EnvEnabled("HY4_NO_NPU_WO") && !FileExists("/tmp/hy4-no-npu-wo");
    const std::uint32_t force_tier = ReadUintToggle(
        "/tmp/hy4-npu-arena-tier", "HY4_NPU_ARENA_TIER", 0u);

    struct TierSpec {
      int id;
      bool eng;
      bool wo_swa;
      bool wo_mla;
    };
    const TierSpec tiers[4] = {
        {0, allow_eng, allow_wo, allow_wo},
        {1, allow_eng, allow_wo, false},
        {2, allow_eng, false, false},
        {3, false, false, false},
    };

    int chosen_tier = -1;
    std::size_t max_op_bytes = 0;
    std::uint32_t loaded_ops = 0;
    for (const auto& t : tiers) {
      if (static_cast<std::uint32_t>(t.id) < force_tier) continue;
      const std::size_t cand_bytes = BuildTierLayout(
          t.eng, t.wo_swa, t.wo_mla, &max_op_bytes, &loaded_ops);
      if (cand_bytes == 0u || cand_bytes > kMaxArenaBytes || loaded_ops == 0u) {
        continue;
      }
      try {
        arena_ = prog_.Allocate(cand_bytes, 4, gufo::npu::Memory::kHostOnly);
        arena_bytes_ = cand_bytes;
        chosen_tier = t.id;
        break;
      } catch (const std::exception& e) {
        std::fprintf(stderr,
                     "[npu] event=arena_tier_fallback tier=%d bytes=%zu "
                     "error=%s\n",
                     t.id, cand_bytes, e.what());
      }
    }
    if (chosen_tier < 0) {
      throw std::runtime_error("no feasible NPU arena tier allocated");
    }

    // On Strix Halo (Family 1Ah), hipHostRegisterMapped on /dev/accel/accel0
    // host_only BOs shares physical pages across amdgpu GPUVM and amdxdna SMMU
    // simultaneously, which can trigger Data Fabric MC28 MCE resets under heavy
    // GPU+NPU co-execution. Default to WB-cached hipHostMallocCoherent +
    // 4-thread ParallelMemcpy (~0.1-0.2 ms); opt in only via HY4_NPU_ZEROCOPY.
    const bool try_zerocopy = (EnvEnabled("HY4_NPU_ZEROCOPY") ||
                               FileExists("/tmp/hy4-npu-zerocopy")) &&
                              !EnvEnabled("HY4_NO_NPU_ZEROCOPY") &&
                              !FileExists("/tmp/hy4-no-npu-zerocopy");
    for (int i = 0; i < 2; ++i) {
      Slot& s = slots_[i];
      s.a_bo = prog_.Allocate(kMaxABoBytes, 3, gufo::npu::Memory::kHostOnly);
      s.c_bo = prog_.Allocate(kMaxCBoBytes, 5, gufo::npu::Memory::kHostOnly);
      s.ins = prog_.AllocateInstructions(1u << 18);

      if (try_zerocopy) {
        hipError_t rc =
            hipHostRegister(s.a_bo.data(), kMaxABoBytes, hipHostRegisterMapped);
        if (rc == hipSuccess) {
          rc = hipHostGetDevicePointer(&s.dev_a, s.a_bo.data(), 0);
          if (rc == hipSuccess) {
            s.zero_copy_a = true;
          } else {
            (void)hipHostUnregister(s.a_bo.data());
            s.dev_a = nullptr;
          }
        }
        hipError_t rc_c =
            hipHostRegister(s.c_bo.data(), kMaxCBoBytes, hipHostRegisterMapped);
        if (rc_c == hipSuccess) {
          rc_c = hipHostGetDevicePointer(&s.dev_c, s.c_bo.data(), 0);
          if (rc_c == hipSuccess) {
            s.zero_copy_c = true;
          } else {
            (void)hipHostUnregister(s.c_bo.data());
            s.dev_c = nullptr;
          }
        }
      }

      if (!s.zero_copy_a) {
        if (hipHostMalloc(reinterpret_cast<void**>(&s.pin_a), kMaxABoBytes,
                          hipHostMallocCoherent) != hipSuccess) {
          CheckHipLocal(hipHostMalloc(reinterpret_cast<void**>(&s.pin_a),
                                      kMaxABoBytes, hipHostMallocNonCoherent),
                        "npu pin_a malloc");
        }
      }
      if (!s.zero_copy_c) {
        if (hipHostMalloc(reinterpret_cast<void**>(&s.pin_c), kMaxCBoBytes,
                          hipHostMallocCoherent) != hipSuccess) {
          CheckHipLocal(hipHostMalloc(reinterpret_cast<void**>(&s.pin_c),
                                      kMaxCBoBytes, hipHostMallocNonCoherent),
                        "npu pin_c malloc");
        }
      }
      CheckHipLocal(hipEventCreateWithFlags(&s.ev_src_ready,
                                            hipEventDisableTiming),
                    "npu ev_src_ready");
      CheckHipLocal(hipEventCreateWithFlags(&s.ev_packed,
                                            hipEventDisableTiming),
                    "npu ev_packed");
      CheckHipLocal(hipEventCreateWithFlags(&s.ev_c_consumed,
                                            hipEventDisableTiming),
                    "npu ev_c_consumed");
    }
    CheckHipLocal(hipStreamCreateWithFlags(&pack_stream_, hipStreamNonBlocking),
                  "npu pack_stream");

    if (hipHostMalloc(reinterpret_cast<void**>(&pin_w), max_op_bytes,
                      hipHostMallocCoherent) != hipSuccess) {
      CheckHipLocal(hipHostMalloc(reinterpret_cast<void**>(&pin_w),
                                  max_op_bytes, hipHostMallocNonCoherent),
                    "npu pin_w malloc");
    }

    for (const auto& lm : meta_) {
      for (int op = 0; op < 3; ++op) {
        const OpMeta& m = lm.ops[op];
        if (!m.loaded) continue;
        if (hy4_npu_encode_q8_weights(m.q8_data, pin_w, m.n, m.k, nullptr) ==
            0) {
          throw std::runtime_error("hy4_npu_encode_q8_weights failed");
        }
        CheckHipLocal(hipDeviceSynchronize(), "npu encode sync");
        std::memcpy(
            reinterpret_cast<std::uint8_t*>(arena_.data()) + m.arena_offset,
            pin_w, m.arena_bytes);
      }
    }
    (void)hipHostFree(pin_w);
    pin_w = nullptr;

    arena_.ToDevice(0, arena_bytes_);

    // ---- Stage-30 Arena-2: dense `Q8_0` prefill ops (ops 3..7) --------------
    // Step 30 Honesty Gate: Arena-2 is OPT-IN via `HY4_STEP30_NPU_ARENA2=1`.
    // Same-boot ABBA on 16K cold prefill showed GPU already hides shared_expert
    // under kArLatent RDMA (shexp steady-state +0.0..+0.8%) while routed_up
    // (-15.9%), wq_a (-9.8%, shifts 4K greedy hash), and wq_b (-6.7%) stall
    // GPU on the NPU; keeping Arena-2 opt-in saves 1,296 MiB/rank host RAM and
    // ~290 ms first-chunk upload while leaving Arena-0 (2,045 MiB, 88 ops)
    // untouched.
    const bool step30_npu_opt_in =
        EnvEnabled("HY4_STEP30_NPU_ARENA2") && !EnvEnabled("HY4_NO_STEP30") &&
        !EnvEnabled("HY4_NO_STEP30_NPU");
    if (step30_npu_opt_in) {
      const auto t_a2 = std::chrono::steady_clock::now();
      std::uint8_t* pin_w2 = nullptr;
      void* temp_concat = nullptr;
      bool arena2_ok = false;
      std::size_t arena2_bytes = 0;
      std::uint32_t loaded2_ops = 0;
      try {
        arena2_bytes = BuildArena2Layout(
            /*allow_shexp=*/!EnvEnabled("HY4_NO_STEP30_NPU_SHEXP"),
            /*allow_routed_up=*/!EnvEnabled("HY4_NO_STEP30_NPU_ROUTED_UP"),
            /*allow_wqa=*/!EnvEnabled("HY4_NO_STEP30_NPU_WQA"),
            /*allow_wqb=*/!EnvEnabled("HY4_NO_STEP30_NPU_WQB"),
            &loaded2_ops);
        if (arena2_bytes > 0u && loaded2_ops > 0u) {
          if (arena2_bytes > kMaxArena2Bytes) {
            throw std::runtime_error("arena-2 " + std::to_string(arena2_bytes) +
                                     " bytes exceeds bfpgemm 2 GiB limit");
          }
          arena2_ =
              prog_.Allocate(arena2_bytes, 4, gufo::npu::Memory::kHostOnly);

          std::size_t max2_op_bytes = 0;
          for (const auto& lm : meta_) {
            for (int op = static_cast<int>(Hy4NpuOp::kShexpGateUp);
                 op < kNumOps; ++op) {
              if (lm.ops[op].loaded) {
                max2_op_bytes = std::max(max2_op_bytes, lm.ops[op].arena_bytes);
              }
            }
          }
          if (hipHostMalloc(reinterpret_cast<void**>(&pin_w2), max2_op_bytes,
                            hipHostMallocCoherent) != hipSuccess) {
            CheckHipLocal(hipHostMalloc(reinterpret_cast<void**>(&pin_w2),
                                        max2_op_bytes,
                                        hipHostMallocNonCoherent),
                          "npu pin_w2 malloc");
          }

          std::size_t temp_concat_cap = 0;
          for (const auto& lm : meta_) {
            for (int op = static_cast<int>(Hy4NpuOp::kShexpGateUp);
                 op < kNumOps; ++op) {
              const OpMeta& m = lm.ops[op];
              if (!m.loaded) continue;
              if (op == static_cast<int>(Hy4NpuOp::kShexpGateUp)) {
                // bfpgemm consumes one contiguous [n, k] Q8_0 matrix, so stage
                // [gate; up] in one reusable device scratch buffer before encoding.
                const std::size_t half_bytes = Q8RawBytes(m.n / 2u, m.k);
                const std::size_t cat_bytes = half_bytes * 2u;
                if (cat_bytes > temp_concat_cap) {
                  if (temp_concat != nullptr) {
                    (void)hipFree(temp_concat);
                    temp_concat = nullptr;
                    temp_concat_cap = 0;
                  }
                  CheckHipLocal(hipMalloc(&temp_concat, cat_bytes),
                                "npu arena2 temp_concat");
                  temp_concat_cap = cat_bytes;
                }
                CheckHipLocal(
                    hipMemcpyAsync(temp_concat, m.q8_data, half_bytes,
                                   hipMemcpyDeviceToDevice, nullptr),
                    "npu arena2 concat gate");
                CheckHipLocal(hipMemcpyAsync(static_cast<std::uint8_t*>(
                                                 temp_concat) + half_bytes,
                                             m.q8_data2, half_bytes,
                                             hipMemcpyDeviceToDevice, nullptr),
                              "npu arena2 concat up");
                CheckHipLocal(hipDeviceSynchronize(),
                              "npu arena2 concat sync");
                if (hy4_npu_encode_q8_weights(temp_concat, pin_w2, m.n, m.k,
                                              nullptr) == 0) {
                  throw std::runtime_error(
                      "arena2 hy4_npu_encode_q8_weights failed (shexp)");
                }
              } else if (hy4_npu_encode_q8_weights(m.q8_data, pin_w2, m.n, m.k,
                                                  nullptr) == 0) {
                throw std::runtime_error("arena2 hy4_npu_encode_q8_weights "
                                         "failed");
              }
              CheckHipLocal(hipDeviceSynchronize(), "npu arena2 encode sync");
              std::memcpy(
                  reinterpret_cast<std::uint8_t*>(arena2_.data()) +
                      m.arena_offset,
                  pin_w2, m.arena_bytes);
            }
          }
          if (temp_concat != nullptr) {
            (void)hipFree(temp_concat);
            temp_concat = nullptr;
          }
          (void)hipHostFree(pin_w2);
          pin_w2 = nullptr;
          arena2_.ToDevice(0, arena2_bytes);
          arena2_bytes_ = arena2_bytes;
          arena2_ready_.store(true, std::memory_order_release);
          arena2_ok = true;
        }
      } catch (const std::exception& e) {
        if (temp_concat != nullptr) (void)hipFree(temp_concat);
        if (pin_w2 != nullptr) (void)hipHostFree(pin_w2);
        std::fprintf(stderr, "[npu] event=arena2_fallback error=%s\n",
                     e.what());
      }
      if (!arena2_ok) {
        // Latch ops 3..7 off (independent of Arena-0) and keep running.
        for (auto& lm : meta_) {
          for (int op = static_cast<int>(Hy4NpuOp::kShexpGateUp);
               op < kNumOps; ++op) {
            lm.ops[op].loaded = false;
            lm.ops[op].arena_offset = 0;
            lm.ops[op].b_words = 0;
          }
        }
        arena2_bytes_ = 0;
        arena2_ready_.store(false, std::memory_order_release);
      } else {
        const double a2_ms =
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_a2)
                .count();
        std::fprintf(stderr,
                     "[npu] event=arena2_uploaded ops=%u bytes=%zu mib=%.2f "
                     "elapsed_ms=%.1f\n",
                     loaded2_ops, arena2_bytes_,
                     static_cast<double>(arena2_bytes_) / (1024.0 * 1024.0),
                     a2_ms);
      }
    } else {
      for (auto& lm : meta_) {
        for (int op = static_cast<int>(Hy4NpuOp::kShexpGateUp); op < kNumOps;
             ++op) {
          lm.ops[op].loaded = false;
          lm.ops[op].arena_offset = 0;
          lm.ops[op].b_words = 0;
        }
      }
      arena2_bytes_ = 0;
      arena2_ready_.store(false, std::memory_order_release);
    }

    for (int i = 0; i < kCopyHelpers; ++i) {
      copy_workers_[i] = std::thread([this, i] { CopyWorkerLoop(i); });
    }
    worker_ = std::thread([this] { WorkerLoop(); });

    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0)
            .count();
    resident_bytes_.store(arena_bytes_ + arena2_bytes_,
                          std::memory_order_release);
    arena_ready_.store(true, std::memory_order_release);
    std::fprintf(
        stderr,
        "[npu] event=arena_uploaded tier=%d ops=%u bytes=%zu mib=%.2f "
        "zerocopy_a=%d,%d zerocopy_c=%d,%d elapsed_ms=%.1f\n",
        chosen_tier, loaded_ops, arena_bytes_,
        static_cast<double>(arena_bytes_) / (1024.0 * 1024.0),
        slots_[0].zero_copy_a ? 1 : 0, slots_[1].zero_copy_a ? 1 : 0,
        slots_[0].zero_copy_c ? 1 : 0, slots_[1].zero_copy_c ? 1 : 0,
        elapsed_ms);
    return true;
  } catch (const std::exception& e) {
    if (pin_w != nullptr) (void)hipHostFree(pin_w);
    permanently_failed_.store(true, std::memory_order_release);
    std::fprintf(stderr, "[npu] event=arena_upload_failed error=%s\n",
                 e.what());
    return false;
  }
}

Hy4NpuOffload::ChunkPolicy Hy4NpuOffload::BeginChunk(
    std::uint32_t chunk_tokens) {
  ChunkPolicy policy{};
  if (permanently_failed_.load(std::memory_order_acquire) ||
      EnvEnabled("HY4_NO_NPU") || FileExists("/tmp/hy4-no-npu")) {
    return policy;
  }
  const bool step15_npu512 =
      !EnvEnabled("HY4_NO_STEP15") && !FileExists("/tmp/hy4-no-step15") &&
      !EnvEnabled("HY4_NO_STEP15_MIXED") &&
      !FileExists("/tmp/hy4-no-step15-mixed") &&
      !FileExists("/tmp/hy4-no-step15-npu512");
  const std::uint32_t min_chunk =
      ReadUintToggle("/tmp/hy4-npu-min-tokens", "HY4_NPU_MIN_TOKENS",
                     step15_npu512 ? 512u : 1024u);
  if (chunk_tokens < min_chunk) {
    return policy;
  }
  if (!EnsureArenaUploaded()) {
    return policy;
  }
  policy.enabled = true;
  policy.swa_only =
      FileExists("/tmp/hy4-npu-swa-only") || EnvEnabled("HY4_NPU_SWA_ONLY");
  policy.mla_only =
      FileExists("/tmp/hy4-npu-mla-only") || EnvEnabled("HY4_NPU_MLA_ONLY");
  policy.engram_enabled =
      !FileExists("/tmp/hy4-no-npu-engram") && !EnvEnabled("HY4_NO_NPU_ENGRAM");
  policy.min_op_rows =
      ReadUintToggle("/tmp/hy4-npu-min-rows", "HY4_NPU_MIN_ROWS", 512u);
  policy.own_swa_max_rows = ReadUintToggle(
      "/tmp/hy4-npu-own-swa-rows", "HY4_NPU_OWN_SWA_ROWS", UINT32_MAX);
  policy.peer_swa_max_rows = ReadUintToggle(
      "/tmp/hy4-npu-peer-swa-rows", "HY4_NPU_PEER_SWA_ROWS", UINT32_MAX);
  policy.own_mla_max_rows = ReadUintToggle(
      "/tmp/hy4-npu-own-mla-rows", "HY4_NPU_OWN_MLA_ROWS", UINT32_MAX);
  policy.peer_mla_max_rows = ReadUintToggle(
      "/tmp/hy4-npu-peer-mla-rows", "HY4_NPU_PEER_MLA_ROWS", UINT32_MAX);
  policy.engram_min_rows = ReadUintToggle(
      "/tmp/hy4-npu-engram-min-rows", "HY4_NPU_ENGRAM_MIN_ROWS", 512u);
  if (FileExists("/tmp/hy4-no-npu-wo") || EnvEnabled("HY4_NO_NPU_WO")) {
    policy.wo_max_rows = 0u;
  } else {
    policy.wo_max_rows =
        ReadUintToggle("/tmp/hy4-npu-wo-rows", "HY4_NPU_WO_ROWS", 512u);
  }
  policy.wo_min_total_rows = ReadUintToggle(
      "/tmp/hy4-npu-wo-min-rows", "HY4_NPU_WO_MIN_ROWS", 1536u);

  // ---- Stage-30 Arena-2 live toggles (opt-in via HY4_STEP30_NPU_ARENA2=1) --
  const bool step30_npu_off =
      !EnvEnabled("HY4_STEP30_NPU_ARENA2") || EnvEnabled("HY4_NO_STEP30") ||
      FileExists("/tmp/hy4-no-step30") || EnvEnabled("HY4_NO_STEP30_NPU") ||
      FileExists("/tmp/hy4-no-step30-npu");
  if (policy.enabled && arena2_ready_.load(std::memory_order_acquire) &&
      !permanently_failed_.load(std::memory_order_acquire) &&
      !step30_npu_off) {
    policy.shexp_enabled = !EnvEnabled("HY4_NO_STEP30_NPU_SHEXP") &&
                           !FileExists("/tmp/hy4-no-step30-npu-shexp");
    policy.routed_up_enabled = !EnvEnabled("HY4_NO_STEP30_NPU_ROUTED_UP") &&
                               !FileExists("/tmp/hy4-no-step30-npu-routed-up");
    policy.wqa_enabled = !EnvEnabled("HY4_NO_STEP30_NPU_WQA") &&
                         !FileExists("/tmp/hy4-no-step30-npu-wqa");
    policy.wqb_enabled = !EnvEnabled("HY4_NO_STEP30_NPU_WQB") &&
                         !FileExists("/tmp/hy4-no-step30-npu-wqb");
    policy.shexp_max_rows = ReadUintToggle("/tmp/hy4-npu-shexp-max-rows",
                                          "HY4_NPU_SHEXP_MAX_ROWS", UINT32_MAX);
    policy.routed_up_max_rows =
        ReadUintToggle("/tmp/hy4-npu-routed-up-max-rows",
                       "HY4_NPU_ROUTED_UP_MAX_ROWS", 512u);
    policy.wqa_max_rows = ReadUintToggle("/tmp/hy4-npu-wqa-max-rows",
                                        "HY4_NPU_WQA_MAX_ROWS", 512u);
    policy.wqb_max_rows = ReadUintToggle("/tmp/hy4-npu-wqb-max-rows",
                                        "HY4_NPU_WQB_MAX_ROWS", 512u);
  }
  return policy;
}

std::uint32_t Hy4NpuOffload::PlannedRows(const ChunkPolicy& policy, Hy4NpuOp op,
                                         std::uint32_t layer_idx, bool is_peer,
                                         std::uint32_t rows) const noexcept {
  if (!policy.enabled || permanently_failed_.load(std::memory_order_acquire) ||
      layer_idx >= meta_.size()) {
    return 0u;
  }
  const LayerMeta& lm = meta_[layer_idx];
  const OpMeta& m = lm.ops[static_cast<int>(op)];
  if (!m.loaded) return 0u;

  std::uint32_t min_rows = policy.min_op_rows;
  std::uint32_t cap = UINT32_MAX;
  bool band_round = false;
  if (op == Hy4NpuOp::kAttnGate) {
    if (lm.is_swa && policy.mla_only) return 0u;
    if (!lm.is_swa && policy.swa_only) return 0u;
    cap = lm.is_swa
              ? (is_peer ? policy.peer_swa_max_rows : policy.own_swa_max_rows)
              : (is_peer ? policy.peer_mla_max_rows : policy.own_mla_max_rows);
  } else if (op == Hy4NpuOp::kEngramKv) {
    if (!policy.engram_enabled) return 0u;
    min_rows = policy.engram_min_rows;
  } else if (op == Hy4NpuOp::kAttnWo) {
    if (policy.wo_max_rows == 0u || rows < policy.wo_min_total_rows) return 0u;
    if (lm.is_swa && policy.mla_only) return 0u;
    if (!lm.is_swa && policy.swa_only) return 0u;
    cap = policy.wo_max_rows;
  } else if (op == Hy4NpuOp::kShexpGateUp || op == Hy4NpuOp::kShexpDown) {
    if (!policy.shexp_enabled) return 0u;
    cap = policy.shexp_max_rows;
    band_round = true;
  } else if (op == Hy4NpuOp::kRoutedUp) {
    if (!policy.routed_up_enabled) return 0u;
    cap = policy.routed_up_max_rows;
    band_round = true;
  } else if (op == Hy4NpuOp::kWqA) {
    if (!policy.wqa_enabled) return 0u;
    cap = policy.wqa_max_rows;
    band_round = true;
  } else if (op == Hy4NpuOp::kWqB) {
    if (!policy.wqb_enabled) return 0u;
    cap = policy.wqb_max_rows;
    band_round = true;
  }

  if (cap == 0u || rows < min_rows) return 0u;
  const std::uint32_t slot_max = MaxSlotRowsForShape(m.n, m.k);
  std::uint32_t planned = std::min(rows, std::min(cap, slot_max));
  if (band_round) {
    planned = (planned / kBand) * kBand;
    if (planned < kBand) return 0u;
  }
  if (planned < min_rows) return 0u;
  return planned;
}

Hy4NpuOffload::PendingJob Hy4NpuOffload::Enqueue(
    const ChunkPolicy& policy, Hy4NpuOp op, std::uint32_t layer_idx, int slot,
    bool is_peer, const void* x_f16_dev, std::uint32_t rows,
    hipStream_t gpu_stream, std::uint32_t max_rows_override) {
  PendingJob job{};
  if (slot < 0 || slot > 1 || x_f16_dev == nullptr ||
      !arena_ready_.load(std::memory_order_acquire) ||
      permanently_failed_.load(std::memory_order_acquire)) {
    return job;
  }
  std::uint32_t npu_rows =
      PlannedRows(policy, op, layer_idx, is_peer, rows);
  if (npu_rows == 0u) return job;
  if (max_rows_override > 0u) {
    npu_rows = std::min(npu_rows, max_rows_override);
    if (static_cast<int>(op) >= static_cast<int>(Hy4NpuOp::kShexpGateUp)) {
      npu_rows = (npu_rows / kBand) * kBand;
      if (npu_rows < kBand) return job;
    }
    if (npu_rows == 0u) return job;
  }

  Slot& s = slots_[slot];
  if (s.in_use) {
    std::unique_lock lock(mu_);
    cv_.wait(lock, [&] { return s.done; });
    s.in_use = false;
  }

  const OpMeta& m = meta_[layer_idx].ops[static_cast<int>(op)];
  bool wait_c_consumed = false;
  try {
    CheckHipLocal(hipEventRecord(s.ev_src_ready, gpu_stream),
                  "npu record src ready");
    CheckHipLocal(hipStreamWaitEvent(pack_stream_, s.ev_src_ready, 0),
                  "npu pack wait src");
    void* pack_dst = s.zero_copy_a ? s.dev_a : static_cast<void*>(s.pin_a);
    if (hy4_npu_pack_a_f16(x_f16_dev, static_cast<std::uint8_t*>(pack_dst),
                           npu_rows, m.k, pack_stream_) == 0) {
      throw std::runtime_error("hy4_npu_pack_a_f16 failed");
    }
    CheckHipLocal(hipEventRecord(s.ev_packed, pack_stream_),
                  "npu record packed");
    wait_c_consumed = s.c_consumed_armed;
    s.c_consumed_armed = false;
    s.in_use = true;
    {
      std::lock_guard lock(mu_);
      s.done = false;
      s.error = false;
      queue_.push_back(WorkerJob{slot, m.b_words, npu_rows, m.n, m.k,
                                 wait_c_consumed, s.zero_copy_a,
                                 s.zero_copy_c, m.arena_idx});
    }
    cv_.notify_one();
  } catch (const std::exception& e) {
    s.in_use = false;
    permanently_failed_.store(true, std::memory_order_release);
    std::fprintf(stderr,
                 "[npu] event=enqueue_failed slot=%d op=%d error=%s\n", slot,
                 static_cast<int>(op), e.what());
    return PendingJob{};
  }

  job.active = true;
  job.op = op;
  job.layer_idx = layer_idx;
  job.x_f16 = x_f16_dev;
  job.total_rows = rows;
  job.npu_rows = npu_rows;
  job.n = m.n;
  job.k = m.k;
  job.slot = slot;
  return job;
}

bool Hy4NpuOffload::FinishAttnGate(PendingJob* job, const void* attn_proj,
                                   bool proj_is_half, void* out_gate_f16,
                                   std::uint32_t* out_completed_rows,
                                   hipStream_t gpu_stream) {
  if (out_completed_rows != nullptr) *out_completed_rows = 0u;
  if (job == nullptr || !job->active || job->slot < 0 || job->slot > 1 ||
      job->op != Hy4NpuOp::kAttnGate) {
    return false;
  }
  const int slot = job->slot;
  const std::uint32_t npu_rows = job->npu_rows;
  const std::uint32_t n = job->n;
  job->active = false;

  Slot& s = slots_[slot];
  bool worker_error = false;
  {
    std::unique_lock lock(mu_);
    cv_.wait(lock, [&] { return s.done; });
    worker_error = s.error;
  }
  s.in_use = false;

  if (worker_error || permanently_failed_.load(std::memory_order_acquire)) {
    return false;
  }

  const auto* c_src = s.zero_copy_c
                          ? static_cast<const std::uint16_t*>(s.dev_c)
                          : s.pin_c;
  if (hy4_npu_attn_gate_epilogue_f16(c_src, attn_proj, proj_is_half ? 1 : 0,
                                     out_gate_f16, npu_rows, n,
                                     gpu_stream) == 0) {
    permanently_failed_.store(true, std::memory_order_release);
    std::fprintf(stderr, "[npu] event=epilogue_failed slot=%d\n", slot);
    return false;
  }
  s.c_consumed_armed =
      (hipEventRecord(s.ev_c_consumed, gpu_stream) == hipSuccess);
  if (out_completed_rows != nullptr) *out_completed_rows = npu_rows;
  return true;
}

bool Hy4NpuOffload::FinishLinear(PendingJob* job, const float* bias_f32,
                                 float* out_f32,
                                 std::uint32_t* out_completed_rows,
                                 hipStream_t gpu_stream) {
  if (out_completed_rows != nullptr) *out_completed_rows = 0u;
  if (job == nullptr || !job->active || job->slot < 0 || job->slot > 1 ||
      job->op == Hy4NpuOp::kAttnGate || job->op == Hy4NpuOp::kShexpGateUp) {
    return false;
  }
  const int slot = job->slot;
  const std::uint32_t npu_rows = job->npu_rows;
  const std::uint32_t n = job->n;
  job->active = false;

  Slot& s = slots_[slot];
  bool worker_error = false;
  {
    std::unique_lock lock(mu_);
    cv_.wait(lock, [&] { return s.done; });
    worker_error = s.error;
  }
  s.in_use = false;

  if (worker_error || permanently_failed_.load(std::memory_order_acquire)) {
    return false;
  }

  const auto* c_src = s.zero_copy_c
                          ? static_cast<const std::uint16_t*>(s.dev_c)
                          : s.pin_c;
  if (hy4_npu_linear_epilogue_f32(c_src, bias_f32, out_f32, npu_rows, n,
                                  gpu_stream) == 0) {
    permanently_failed_.store(true, std::memory_order_release);
    std::fprintf(stderr, "[npu] event=linear_epilogue_failed slot=%d\n", slot);
    return false;
  }
  s.c_consumed_armed =
      (hipEventRecord(s.ev_c_consumed, gpu_stream) == hipSuccess);
  if (out_completed_rows != nullptr) *out_completed_rows = npu_rows;
  return true;
}

bool Hy4NpuOffload::FinishShexpGateUp(PendingJob* job, void* out_mid_f16,
                                      std::uint32_t* out_completed_rows,
                                      hipStream_t gpu_stream) {
  if (out_completed_rows != nullptr) *out_completed_rows = 0u;
  if (job == nullptr || !job->active || job->slot < 0 || job->slot > 1 ||
      job->op != Hy4NpuOp::kShexpGateUp || out_mid_f16 == nullptr) {
    return false;
  }
  const int slot = job->slot;
  const std::uint32_t npu_rows = job->npu_rows;
  const std::uint32_t half_n = job->n / 2u;
  job->active = false;

  Slot& s = slots_[slot];
  bool worker_error = false;
  {
    std::unique_lock lock(mu_);
    cv_.wait(lock, [&] { return s.done; });
    worker_error = s.error;
  }
  s.in_use = false;

  if (worker_error || permanently_failed_.load(std::memory_order_acquire)) {
    return false;
  }

  const auto* c_src = s.zero_copy_c
                          ? static_cast<const std::uint16_t*>(s.dev_c)
                          : s.pin_c;
  if (hy4_npu_swiglu_epilogue_f16(c_src, out_mid_f16, npu_rows, half_n,
                                  gpu_stream) == 0) {
    permanently_failed_.store(true, std::memory_order_release);
    std::fprintf(stderr, "[npu] event=swiglu_epilogue_failed slot=%d\n",
                 slot);
    return false;
  }
  s.c_consumed_armed =
      (hipEventRecord(s.ev_c_consumed, gpu_stream) == hipSuccess);
  if (out_completed_rows != nullptr) *out_completed_rows = npu_rows;
  return true;
}

bool Hy4NpuOffload::FinishLinearAdd(PendingJob* job, float* out_f32,
                                    std::uint32_t* out_completed_rows,
                                    hipStream_t gpu_stream) {
  if (out_completed_rows != nullptr) *out_completed_rows = 0u;
  if (job == nullptr || !job->active || job->slot < 0 || job->slot > 1 ||
      job->op == Hy4NpuOp::kAttnGate || job->op == Hy4NpuOp::kShexpGateUp ||
      out_f32 == nullptr) {
    return false;
  }
  const int slot = job->slot;
  const std::uint32_t npu_rows = job->npu_rows;
  const std::uint32_t n = job->n;
  job->active = false;

  Slot& s = slots_[slot];
  bool worker_error = false;
  {
    std::unique_lock lock(mu_);
    cv_.wait(lock, [&] { return s.done; });
    worker_error = s.error;
  }
  s.in_use = false;

  if (worker_error || permanently_failed_.load(std::memory_order_acquire)) {
    return false;
  }

  const auto* c_src = s.zero_copy_c
                          ? static_cast<const std::uint16_t*>(s.dev_c)
                          : s.pin_c;
  if (hy4_npu_linear_add_epilogue_f32(c_src, out_f32, npu_rows, n,
                                      gpu_stream) == 0) {
    permanently_failed_.store(true, std::memory_order_release);
    std::fprintf(stderr, "[npu] event=linear_add_epilogue_failed slot=%d\n",
                 slot);
    return false;
  }
  s.c_consumed_armed =
      (hipEventRecord(s.ev_c_consumed, gpu_stream) == hipSuccess);
  if (out_completed_rows != nullptr) *out_completed_rows = npu_rows;
  return true;
}

void Hy4NpuOffload::DrainAll() noexcept {
  if (!arena_ready_.load(std::memory_order_acquire)) return;
  try {
    std::unique_lock lock(mu_);
    cv_.wait(lock, [&] {
      return queue_.empty() && slots_[0].done && slots_[1].done;
    });
    slots_[0].in_use = false;
    slots_[1].in_use = false;
  } catch (...) {
  }
}

std::span<const std::uint32_t> Hy4NpuOffload::GetOrBuildInstructions(
    std::uint32_t b_words, std::uint32_t bands, std::uint32_t groups,
    std::uint32_t k) {
  const std::uint32_t kc = (k + 511u) / 512u;
  const std::uint32_t kb = (k + 63u) / 64u;
  const InsKey key{b_words, kb, bands, groups};
  auto it = ins_cache_.find(key);
  if (it != ins_cache_.end()) return it->second;

  const std::uint32_t strip_words = StripWordsForK(k);
  const std::int32_t ng = static_cast<std::int32_t>(groups);
  const std::int32_t ikb = static_cast<std::int32_t>(kb);
  const std::int32_t ikc = static_cast<std::int32_t>(kc);

  std::vector<std::uint32_t> txn(4, 0);
  std::uint32_t ops = 0;
  for (std::uint32_t b = 0; b < bands; ++b) {
    const std::size_t a_base = static_cast<std::size_t>(b) * kc * strip_words;
    const std::size_t a_row =
        static_cast<std::size_t>(bands) * kc * strip_words;
    const std::size_t b_col = static_cast<std::size_t>(groups) * kb * kTileWords;
    const std::size_t c_base =
        static_cast<std::size_t>(b) * groups * 8u * kBand * 64u;
    const std::int32_t c_col =
        static_cast<std::int32_t>(groups * kBand * 128u / 2u);
    const std::int32_t sc[16] = {
        ng,
        1,
        ikb,
        ng,
        ikc,
        ng * ikb,
        0,
        static_cast<std::int32_t>(a_base),
        static_cast<std::int32_t>(a_row),
        static_cast<std::int32_t>(b_words),
        static_cast<std::int32_t>(b_col),
        static_cast<std::int32_t>(c_base),
        c_col,
        ng,
        ng,
        ng,
    };
    const auto words = gen_.Generate(sc);
    if (ops == 0) {
      txn[0] = words[0];
      txn[1] = words[1];
    }
    ops += words[2];
    txn.insert(txn.end(), words.begin() + 4, words.end());
  }
  txn[2] = ops;
  txn[3] = static_cast<std::uint32_t>(txn.size() * 4u);

  auto [inserted, _] = ins_cache_.emplace(key, std::move(txn));
  return inserted->second;
}

void Hy4NpuOffload::CopyWorkerLoop(int helper_idx) {
  std::uint64_t seen = 0;
  for (;;) {
    std::uint8_t* dst = nullptr;
    const std::uint8_t* src = nullptr;
    std::size_t total = 0;
    {
      std::unique_lock lock(copy_mu_);
      copy_cv_.wait(lock, [&] { return copy_stop_ || copy_gen_ != seen; });
      if (copy_stop_) return;
      seen = copy_gen_;
      dst = copy_dst_;
      src = copy_src_;
      total = copy_bytes_;
    }
    const std::size_t parts = static_cast<std::size_t>(kCopyHelpers + 1);
    const std::size_t worker_id = static_cast<std::size_t>(helper_idx + 1);
    const std::size_t begin = ((total * worker_id) / parts) & ~std::size_t(63);
    const std::size_t end =
        (worker_id + 1u == parts)
            ? total
            : (((total * (worker_id + 1u)) / parts) & ~std::size_t(63));
    if (end > begin) {
      std::memcpy(dst + begin, src + begin, end - begin);
    }
    if (copy_pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
      std::lock_guard lock(copy_mu_);
      copy_cv_.notify_all();
    }
  }
}

void Hy4NpuOffload::ParallelMemcpy(void* dst, const void* src,
                                   std::size_t bytes) {
  if (bytes < kParallelCopyThreshold) {
    std::memcpy(dst, src, bytes);
    return;
  }
  auto* d8 = static_cast<std::uint8_t*>(dst);
  const auto* s8 = static_cast<const std::uint8_t*>(src);
  {
    std::lock_guard lock(copy_mu_);
    copy_dst_ = d8;
    copy_src_ = s8;
    copy_bytes_ = bytes;
    copy_pending_.store(kCopyHelpers, std::memory_order_release);
    ++copy_gen_;
  }
  copy_cv_.notify_all();

  const std::size_t parts = static_cast<std::size_t>(kCopyHelpers + 1);
  const std::size_t chunk0_end = (bytes / parts) & ~std::size_t(63);
  if (chunk0_end > 0) {
    std::memcpy(d8, s8, chunk0_end);
  }
  if (copy_pending_.load(std::memory_order_acquire) != 0) {
    std::unique_lock lock(copy_mu_);
    copy_cv_.wait(lock, [&] {
      return copy_pending_.load(std::memory_order_acquire) == 0;
    });
  }
}

void Hy4NpuOffload::WorkerLoop() {
  for (;;) {
    WorkerJob job{};
    {
      std::unique_lock lock(mu_);
      cv_.wait(lock, [&] { return stop_ || !queue_.empty(); });
      if (stop_) return;
      job = queue_.front();
      queue_.pop_front();
    }

    Slot& s = slots_[job.slot];
    bool err = false;
    try {
      const std::uint32_t bands = (job.rows + kBand - 1u) / kBand;
      const std::uint32_t groups = (job.n + kColGroup - 1u) / kColGroup;
      const std::uint32_t kc = (job.k + 511u) / 512u;
      const std::size_t a_bytes = static_cast<std::size_t>(bands) * 4u * kc *
                                  StripWordsForK(job.k) * 4u;
      const std::size_t c_bytes =
          static_cast<std::size_t>(bands) * 8u * groups * kBand * 128u * 2u;

      CheckHipLocal(hipEventSynchronize(s.ev_packed), "npu sync packed");
      if (!job.zero_copy_a) {
        ParallelMemcpy(s.a_bo.data(), s.pin_a, a_bytes);
      }

      const auto ins_words =
          GetOrBuildInstructions(job.b_words, bands, groups, job.k);
      s.ins.Assign(ins_words);
      s.a_bo.ToDevice(0, a_bytes);

      if (job.zero_copy_c && job.wait_c_consumed) {
        CheckHipLocal(hipEventSynchronize(s.ev_c_consumed),
                      "npu sync c_consumed");
      }
      gufo::npu::Buffer& weight_bo =
          (job.arena_idx == 1u) ? arena2_ : arena_;
      prog_.Start(s.ins, {&s.a_bo, &weight_bo, &s.c_bo}).Wait();
      s.c_bo.FromDevice(0, c_bytes);

      if (!job.zero_copy_c) {
        if (job.wait_c_consumed) {
          CheckHipLocal(hipEventSynchronize(s.ev_c_consumed),
                        "npu sync c_consumed");
        }
        ParallelMemcpy(s.pin_c, s.c_bo.data(), c_bytes);
      }
    } catch (const std::exception& e) {
      err = true;
      permanently_failed_.store(true, std::memory_order_release);
      std::fprintf(stderr, "[npu] event=worker_error slot=%d error=%s\n",
                   job.slot, e.what());
    }

    {
      std::lock_guard lock(mu_);
      s.error = err;
      s.done = true;
    }
    cv_.notify_all();
  }
}

}  // namespace gufo::models::hy4_flash
