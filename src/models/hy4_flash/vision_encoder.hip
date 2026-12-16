#include "src/models/hy4_flash/vision_encoder.hpp"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/core/crypto/sha256.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/hip/host_allocations.hpp"
#include "src/core/hip/managed_alloc.hpp"
#include "src/core/logging/logging.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/communicator.hpp"

namespace gufo::models::hy4_flash {
namespace {

using Bf16 = hip_bfloat16;
constexpr unsigned kHidden = 1152;
constexpr unsigned kHeads = 16;
constexpr unsigned kHeadDim = 72;
constexpr unsigned kFfn = 4304;
constexpr unsigned kMergeSize = 2;
constexpr unsigned kMergeHidden = kHidden * kMergeSize * kMergeSize;
constexpr unsigned kPatchSize = 16;
constexpr unsigned kPatchDim = 3 * kPatchSize * kPatchSize;
constexpr unsigned kPosSide = 128;
constexpr unsigned kLayers = 27;
constexpr unsigned kThreads = 256;
// Step 25: TP2 splits the ViT across the two ranks. Attention carries 8 heads
// per rank (576 hidden columns, WMMA-aligned) and the FFN is split on a
// 16-element boundary because kFfn = 4304 is not evenly divisible by 32:
// rank 0 runs rows 0..2159 and rank 1 rows 2160..4303 (2160 + 2144 = 4304).
constexpr unsigned kHalfHeads = kHeads / 2;
constexpr unsigned kHalfHidden = kHidden / 2;
constexpr unsigned kTpFfnRank0 = 2160u;
constexpr unsigned kTpFfnRank1 = kFfn - kTpFfnRank0;
static_assert(kHalfHidden % 16 == 0 && kTpFfnRank0 % 16 == 0 &&
              kTpFfnRank1 % 16 == 0);
// Step 26: one TP2 all-reduce packet carries a whole patch row as 18 groups of
// 64 symmetric INT8 values plus 18 F32 group scales and 8 bytes of padding:
// 1,152 + 72 + 8 = 1,232 bytes, an exact multiple of 16 and 46.5% less RDMA
// traffic than the 2,304-byte BF16 partial. The scale is F32, so it keeps the
// full FP32 exponent range and never needs clamping; INT8 * F32 is exact
// enough that the exchanged sum stays far inside the 5e-3 rel-L2 budget.
constexpr unsigned kTpInt8Group = 64u;
constexpr unsigned kTpInt8Groups = kHidden / kTpInt8Group;
constexpr unsigned kTpInt8ScaleBytes = kTpInt8Groups * sizeof(float);
constexpr unsigned kTpInt8RowBytes = kHidden + kTpInt8ScaleBytes + 8u;
static_assert(kHidden % kTpInt8Group == 0u, "TP2 INT8 group must divide 1,152");
static_assert(kTpInt8RowBytes == 1232u && kTpInt8RowBytes % 16u == 0u,
              "TP2 INT8 packet is 1,232 bytes, 16-byte aligned");

void Check(hipError_t error) {
  if (error != hipSuccess) {
    throw std::runtime_error(hipGetErrorString(error));
  }
}

void CheckBlas(hipblasStatus_t status) {
  if (status != HIPBLAS_STATUS_SUCCESS) {
    throw std::runtime_error("hy4 vision hipBLAS failure: " +
                             std::to_string(status));
  }
}

struct Allocation {
  void* data{nullptr};
  Allocation() = default;
  explicit Allocation(std::size_t bytes) { Check(hipMalloc(&data, bytes)); }
  static Allocation Weight(std::size_t bytes) {
    Allocation allocation;
    Check(gufo::hip::AllocateDevice(&allocation.data, bytes));
    return allocation;
  }
  ~Allocation() {
    if (data != nullptr) (void)hipFree(data);
  }
  Allocation(const Allocation&) = delete;
  Allocation& operator=(const Allocation&) = delete;
  Allocation(Allocation&& other) noexcept
      : data(std::exchange(other.data, nullptr)) {}
  Allocation& operator=(Allocation&& other) noexcept {
    if (this != &other) {
      if (data != nullptr) (void)hipFree(data);
      data = std::exchange(other.data, nullptr);
    }
    return *this;
  }
  template <class T>
  T* As() const {
    return static_cast<T*>(data);
  }
};

class PinnedUpload {
 public:
  explicit PinnedUpload(hipStream_t stream, std::size_t bytes = kBytes)
      : capacity_(std::min(bytes, kBytes)), stream_(stream) {
    Check(allocations_.Allocate(&data_, capacity_));
  }
  PinnedUpload(const PinnedUpload&) = delete;
  PinnedUpload& operator=(const PinnedUpload&) = delete;

  void Copy(void* destination, const void* source, std::size_t bytes,
            bool sync_after = true) {
    auto* out = static_cast<std::byte*>(destination);
    const auto* in = static_cast<const std::byte*>(source);
    for (std::size_t offset = 0; offset < bytes;) {
      const auto count = std::min(capacity_, bytes - offset);
      std::memcpy(data_, in + offset, count);
      Check(hipMemcpyAsync(out + offset, data_, count, hipMemcpyHostToDevice,
                           stream_));
      offset += count;
      if (sync_after || offset < bytes) {
        Check(hipStreamSynchronize(stream_));
      }
    }
  }

  std::size_t capacity() const noexcept { return capacity_; }

 private:
  static constexpr std::size_t kBytes = 16ULL << 20;
  gufo::hip::HostAllocations allocations_;
  void* data_{nullptr};
  std::size_t capacity_;
  hipStream_t stream_;
};

bool VisionWorkspacePoolEnabled() {
  if (const char* v = std::getenv("HY4_NO_STEP21")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (const char* v = std::getenv("HY4_NO_STEP21_VISWS")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step21", "r")) {
    std::fclose(f);
    return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step21-visws", "r")) {
    std::fclose(f);
    return false;
  }
  return true;
}

// Step 22: compute the fused attention P×V with the gfx1151 WMMA BF16 engine
// instead of the scalar fmaf loop. Purely a dispatch toggle: the scalar kernel
// stays compiled in as the fallback.
bool VisionWmmaPvEnabled() {
  if (const char* v = std::getenv("HY4_NO_STEP22")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (const char* v = std::getenv("HY4_NO_STEP22_VIT")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step22", "r")) {
    std::fclose(f);
    return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step22-vit", "r")) {
    std::fclose(f);
    return false;
  }
  return true;
}

// Step 22.2: let the ViT projections run on a gfx1151 WMMA BF16 kernel instead
// of hipBLAS, which dispatches these shapes to its generic scalar-FMA kernel.
bool VisionWmmaGemmEnabled() {
  if (const char* v = std::getenv("HY4_NO_STEP22")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (const char* v = std::getenv("HY4_NO_STEP22_VIT")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (const char* v = std::getenv("HY4_NO_STEP22_VITGEMM")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step22", "r")) {
    std::fclose(f);
    return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step22-vit", "r")) {
    std::fclose(f);
    return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step22-vitgemm", "r")) {
    std::fclose(f);
    return false;
  }
  return true;
}

// Step 24: the workspace pool topped out at 8192 patches, so a 2048x2048 image
// (16,384 patches) missed it and paid six hipMalloc + one hipHostMalloc + a
// fully synchronous upload + six hipFree per call. CachedBuffer::Ensure()
// grows lazily, so raising the cap costs nothing until a 2048x2048 image
// actually arrives. Escape hatch restores the Step 21 cap.
bool VisionWorkspacePool16kEnabled() {
  if (const char* v = std::getenv("HY4_NO_STEP24")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (const char* v = std::getenv("HY4_NO_STEP24_VITPOOL")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step24", "r")) {
    std::fclose(f);
    return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step24-vitpool", "r")) {
    std::fclose(f);
    return false;
  }
  return true;
}

// Step 24: cross-request embedding LRU (256 MiB device cap). The cache is only
// a memo of a pure function: every kernel dispatch toggle and the adapter
// width are part of the key, so an ABBA toggle can never return an embedding
// produced by the other code path. Escape hatch disables the cache entirely.
bool VisionEmbedCacheEnabled() {
  if (const char* v = std::getenv("HY4_NO_STEP24")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (const char* v = std::getenv("HY4_NO_STEP24_VITCACHE")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step24", "r")) {
    std::fclose(f);
    return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step24-vitcache", "r")) {
    std::fclose(f);
    return false;
  }
  return true;
}

// Step 24: the embedding cache key covers the resized pixel buffer, the grid,
// the adapter width and every ViT kernel toggle, so it is exactly as narrow as
// the inputs Encode() actually reads.
std::string EmbeddingCacheKey(const core::Image& image,
                              std::uint32_t output_width, bool use_wmma_gemm,
                              bool use_wmma_pv, bool use_wmma_v3,
                              bool use_wmma_v35, bool use_tp2 = false,
                              bool use_int8_ar = false,
                              bool use_wmma_v4 = false,
                              bool use_wmma_v5 = false,
                              bool use_gemm_v2 = false,
                              std::uint8_t step31_flags = 0) {
  crypto::Sha256Hasher hasher;
  const std::uint64_t shape[3] = {image.width, image.height,
                                  image.pixels.size()};
  hasher.Update({reinterpret_cast<const std::uint8_t*>(shape), sizeof(shape)});
  hasher.Update({image.pixels.data(), image.pixels.size()});
  const std::uint32_t width = output_width;
  hasher.Update({reinterpret_cast<const std::uint8_t*>(&width), sizeof(width)});
  // Step 26: the INT8 TP2 all-reduce and the V4 attention tile change the
  // numbers, so both are key bytes: toggling either escape hatch can never
  // return an embedding the other precision/geometry path produced. Step 29
  // adds the V5 attention bit for the same reason, so flipping
  // /tmp/hy4-no-step29-vit-v5 between two runs of the same boot can never
  // serve a V4-built embedding to a V5 run (or the other way round).
  // Step 30 adds the fused-epilogue GEMM bit for exactly the same reason: the
  // V2 kernel is bit-identical to "V1 GEMM + epilogue kernel", but a live flip
  // of /tmp/hy4-no-step30-vit-gemm must still never serve one path's embedding
  // to the other (it also has to re-run the shape guards that pick V1).
  // Step 31 packs its four independent dispatch toggles into one bitmask byte
  // (bit 0 QKV-split epilogue, bit 1 LN fusion, bit 2 TP2 merger, bit 3
  // attention V6), so flipping any /tmp/hy4-no-step31-vit-* hatch mid-boot
  // can never return an embedding produced by the other path.
  const std::array<std::uint8_t, 10> kernel{
      static_cast<std::uint8_t>(use_wmma_gemm ? 1 : 0),
      static_cast<std::uint8_t>(use_wmma_pv ? 1 : 0),
      static_cast<std::uint8_t>(use_wmma_v3 ? 1 : 0),
      static_cast<std::uint8_t>(use_wmma_v35 ? 1 : 0),
      static_cast<std::uint8_t>(use_tp2 ? 1 : 0),
      static_cast<std::uint8_t>(use_int8_ar ? 1 : 0),
      static_cast<std::uint8_t>(use_wmma_v4 ? 1 : 0),
      static_cast<std::uint8_t>(use_wmma_v5 ? 1 : 0),
      static_cast<std::uint8_t>(use_gemm_v2 ? 1 : 0), step31_flags};
  hasher.Update({kernel.data(), kernel.size()});
  return hasher.FinishHex();
}

// Step 23: run the fused ViT attention as the 256x64 16-wave V3 kernel, whose
// online softmax stays entirely in VGPRs (no p_lds.f32 round trip, 2 barriers
// per K tile). Dispatch toggle only: V2 (64x64) and the scalar kernel stay
// compiled in as fallbacks.
bool VisionWmmaAttnV3Enabled() {
  if (const char* v = std::getenv("HY4_NO_STEP23")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (const char* v = std::getenv("HY4_NO_STEP23_VITV3")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step23", "r")) {
    std::fclose(f);
    return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step23-vitv3", "r")) {
    std::fclose(f);
    return false;
  }
  return true;
}

// Step 26: exchange each rank's TP2 partial as per-group-64 symmetric INT8
// (1,232 B/patch instead of 2,304 B) through the overlapped
// StartPartial/FinishPartial pair, so the GPU keeps computing the second half
// of the patch rows while the first half travels. Dispatch toggle only: the
// BF16 path stays compiled in and is byte-identical when this is off.
bool Step26VitInt8ArEnabled() {
  if (const char* v = std::getenv("HY4_NO_STEP26")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (const char* v = std::getenv("HY4_NO_STEP26_VITAR")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step26", "r")) {
    std::fclose(f);
    return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step26-vitar", "r")) {
    std::fclose(f);
    return false;
  }
  return true;
}

// Step 26: the 320x64 V4 attention tile (DPP row-max, interior K tiles,
// wave-uniform accumulator-rescale skip). Dispatch toggle only: V3 stays
// compiled in and byte-identical as the fallback.
bool VisionWmmaAttnV4Enabled() {
  if (const char* v = std::getenv("HY4_NO_STEP26")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (const char* v = std::getenv("HY4_NO_STEP26_VITV4")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step26", "r")) {
    std::fclose(f);
    return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step26-vitv4", "r")) {
    std::fclose(f);
    return false;
  }
  return true;
}

// Step 29 Track 4: the V5 attention tile (8-VGPR global K/V prefetch +
// zero-extra-LDS softmax / P×V interleaving) is a dispatch toggle of its own,
// so same-boot ABBA against V4 needs nothing but
// `/tmp/hy4-no-step29-vit-v5`. It is gated independently of V4's hatch on
// purpose: disabling V4 must not disable V5, and disabling V5 must fall back to
// the still-compiled V4.
bool VisionWmmaAttnV5Enabled() {
  if (const char* v = std::getenv("HY4_NO_STEP29")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (const char* v = std::getenv("HY4_NO_STEP29_VIT_V5")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (const char* v = std::getenv("HY4_NO_VISION_WMMA_V5")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step29", "r")) {
    std::fclose(f);
    return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step29-vit-v5", "r")) {
    std::fclose(f);
    return false;
  }
  return true;
}

// Step 30: a single global hatch that disables every Track 4 dispatch toggle of
// this step, so the whole step can be A/B'd against its fallbacks without a
// restart. `HY4_NO_STEP30` (or /tmp/hy4-no-step30) wins over the per-kernel
// hatch below, matching the Step 26/29 convention where the step-wide kill
// switch sits above the individual kernel switches.
bool NoStep30() {
  if (const char* v = std::getenv("HY4_NO_STEP30")) {
    if (v[0] != '\0' && v[0] != '0') return true;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step30", "r")) {
    std::fclose(f);
    return true;
  }
  return false;
}

// Step 30 Track 4: the fused-epilogue ViT GEMM (Bf16GemmWmmaHy4V2) is gated on
// its own hatch, so same-boot ABBA against the untouched V1 GEMM plus the
// standalone epilogue kernels needs nothing but /tmp/hy4-no-step30-vit-gemm.
// Sampled live per Encode()/EncodeTp2() call and recorded as an embedding cache
// key byte, so a mid-boot flip can never mix V1 and V2 LRU entries.
bool VisionWmmaGemmV2Enabled() {
  if (NoStep30()) return false;
  if (const char* v = std::getenv("HY4_NO_STEP30_VIT_GEMM")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (const char* v = std::getenv("HY4_NO_VISION_WMMA_GEMM_V2")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step30-vit-gemm", "r")) {
    std::fclose(f);
    return false;
  }
  return true;
}

// Step 31: the global Step 31 hatch disables every Track 2A/2B ViT toggle at
// once, so the whole step can be A/B'd against its untouched fallbacks without
// a restart. Honesty Gate results on dual Strix Halo:
//   - Track 2A-1 (kQkvSplitBf16, default ON): 0-bit diff, VGPR=205 PRIV=0,
//     eliminates QkvSplit (43.6 ms -> 0 ms), -29.7 ms (-5.4%) on GEMM+QKV
//     single-GPU and -70.8 ms idle / -191..-457 ms under load on TP2.
//   - Track 2A-2 (AddInt8+LN / LayerNormReg, opt-in default OFF): regressed
//     TP2 2048^2 by +136 ms (delayed start_partial(half1) RDMA overlap) and
//     introduced 7.58e-3 rel_l2 across 27 layers.
//   - Track 2A-3 (TP2 row-parallel merger, opt-in default OFF): regressed
//     TP2 2048^2 by +118 ms (25..57 MB FP32 RDMA exchange > local WMMA V2).
//   - Track 2B (FusedAttentionHy4WmmaV6, opt-in default OFF): 0-bit diff and
//     VGPR=228 PRIV=0, but half-warp odd-lane divergence in sVt commit cost
//     +44.4 ms (+3.1%) vs V5 under rocprofv3 ABBA.
bool NoStep31() {
  if (const char* v = std::getenv("HY4_NO_STEP31")) {
    if (v[0] != '\0' && std::strcmp(v, "0") != 0) return true;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step31", "r")) {
    std::fclose(f);
    return true;
  }
  return false;
}

bool Step31OptIn(const char* env_name, const char* path) {
  if (NoStep31()) return false;
  if (const char* v = std::getenv(env_name)) {
    if (v[0] != '\0' && std::strcmp(v, "0") != 0) return true;
  }
  if (std::FILE* f = std::fopen(path, "r")) {
    std::fclose(f);
    return true;
  }
  return false;
}

// Step 31 Track 2A-1 (default ON): fold QkvSplitHy4/QkvSplitHalfHy4 into the
// V2 GEMM epilogue. Dispatch toggle only: the standalone split kernels stay
// compiled in and are bit-identical when this is off.
bool Step31VitQkvFuseEnabled() {
  if (NoStep31()) return false;
  if (const char* v = std::getenv("HY4_NO_STEP31_VIT_QKV")) {
    if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step31-vit-qkv", "r")) {
    std::fclose(f);
    return false;
  }
  return true;
}

// Step 31 Track 2A-2 (opt-in, default OFF): fuse the TP2 INT8 all-reduce add
// with LayerNorm and use the register-cached standalone LayerNormHy4.
bool Step31VitLnFuseEnabled() {
  return Step31OptIn("HY4_STEP31_VIT_LN", "/tmp/hy4-step31-vit-ln");
}

// Step 31 Track 2A-3 (opt-in, default OFF): split the merger mm.0/mm.2 rows
// across the two TP2 ranks and exchange the exact FP32 halves.
bool Step31VitMergerTp2Enabled() {
  return Step31OptIn("HY4_STEP31_VIT_MERGER", "/tmp/hy4-step31-vit-merger");
}

// Step 31 Track 2B (opt-in, default OFF): vectorized sVt transpose attention.
bool Step31VitAttnV6Enabled() {
  return Step31OptIn("HY4_STEP31_VIT_V6", "/tmp/hy4-step31-vit-v6");
}

struct PtrView {
  void* data;
  template <class T>
  T* As() const {
    return static_cast<T*>(data);
  }
};

struct CachedBuffer {
  Allocation alloc;
  std::size_t capacity{0};
  void* Ensure(std::size_t bytes) {
    if (bytes > capacity) {
      alloc = Allocation{};
      capacity = 0;
      alloc = Allocation(bytes);
      capacity = bytes;
    }
    return alloc.data;
  }
  void Reset() noexcept {
    alloc = Allocation{};
    capacity = 0;
  }
};

std::uint16_t ToBf16(float value) {
  const auto bits = std::bit_cast<std::uint32_t>(value);
  return static_cast<std::uint16_t>((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

__global__ void PatchifyHy4(const std::uint8_t* pixels, Bf16* patches,
                            unsigned width, unsigned grid_width,
                            unsigned count, float mean0, float mean1,
                            float mean2, float std0, float std1, float std2) {
  const std::uint64_t i =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::uint64_t>(count) * kPatchDim) return;
  const unsigned patch = static_cast<unsigned>(i / kPatchDim);
  const unsigned elem = static_cast<unsigned>(i % kPatchDim);
  const unsigned py = patch / grid_width;
  const unsigned px = patch % grid_width;
  const unsigned c = elem / (kPatchSize * kPatchSize);
  const unsigned spatial = elem % (kPatchSize * kPatchSize);
  const unsigned ky = spatial / kPatchSize;
  const unsigned kx = spatial % kPatchSize;
  const std::uint64_t pixel =
      (static_cast<std::uint64_t>(py * kPatchSize + ky) * width +
       (px * kPatchSize + kx)) *
      3;
  const float m = c == 0 ? mean0 : (c == 1 ? mean1 : mean2);
  const float s = c == 0 ? std0 : (c == 1 ? std1 : std2);
  patches[i] = Bf16(
      (static_cast<float>(pixels[pixel + c]) * (1.0F / 255.0F) - m) / s);
}

__global__ void PatchPositionHy4(float* hidden, const float* bias,
                                 const float* positions, unsigned grid_height,
                                 unsigned grid_width, unsigned count) {
  const std::uint64_t i =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::uint64_t>(count) * kHidden) return;
  const unsigned patch = static_cast<unsigned>(i / kHidden);
  const unsigned dim = static_cast<unsigned>(i % kHidden);
  const unsigned py = patch / grid_width;
  const unsigned px = patch % grid_width;
  const float sx =
      static_cast<float>(grid_width + 0.1F) / static_cast<float>(kPosSide);
  const float sy =
      static_cast<float>(grid_height + 0.1F) / static_cast<float>(kPosSide);
  const float fy = (static_cast<float>(py) + 0.5F) / sy - 0.5F;
  const int iy0_raw = static_cast<int>(floorf(fy));
  const int y0 = max(0, min(iy0_raw, static_cast<int>(kPosSide) - 1));
  const int y1 = max(0, min(iy0_raw + 1, static_cast<int>(kPosSide) - 1));
  const float wy1 = fminf(fmaxf(fy - static_cast<float>(y0), 0.0F), 1.0F);
  const float wy0 = 1.0F - wy1;
  const float fx = (static_cast<float>(px) + 0.5F) / sx - 0.5F;
  const int ix0_raw = static_cast<int>(floorf(fx));
  const int x0 = max(0, min(ix0_raw, static_cast<int>(kPosSide) - 1));
  const int x1 = max(0, min(ix0_raw + 1, static_cast<int>(kPosSide) - 1));
  const float wx1 = fminf(fmaxf(fx - static_cast<float>(x0), 0.0F), 1.0F);
  const float wx0 = 1.0F - wx1;
  const float pos =
      wy0 * wx0 * positions[(y0 * kPosSide + x0) * kHidden + dim] +
      wy0 * wx1 * positions[(y0 * kPosSide + x1) * kHidden + dim] +
      wy1 * wx0 * positions[(y1 * kPosSide + x0) * kHidden + dim] +
      wy1 * wx1 * positions[(y1 * kPosSide + x1) * kHidden + dim];
  hidden[i] = hidden[i] + bias[dim] + pos;
}

__global__ void LayerNormHy4(const float* input, Bf16* output,
                             const float* weight, const float* bias,
                             unsigned width, float eps) {
  const unsigned row = blockIdx.x;
  __shared__ float sum[kThreads];
  float value = 0;
  for (unsigned j = threadIdx.x; j < width; j += kThreads) {
    value += input[static_cast<std::size_t>(row) * width + j];
  }
  sum[threadIdx.x] = value;
  __syncthreads();
  for (unsigned stride = kThreads / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) sum[threadIdx.x] += sum[threadIdx.x + stride];
    __syncthreads();
  }
  const float mean = sum[0] / width;
  __syncthreads();
  value = 0;
  for (unsigned j = threadIdx.x; j < width; j += kThreads) {
    const float centered = input[static_cast<std::size_t>(row) * width + j] - mean;
    value += centered * centered;
  }
  sum[threadIdx.x] = value;
  __syncthreads();
  for (unsigned stride = kThreads / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) sum[threadIdx.x] += sum[threadIdx.x + stride];
    __syncthreads();
  }
  const float scale = rsqrtf(sum[0] / width + eps);
  for (unsigned j = threadIdx.x; j < width; j += kThreads) {
    output[static_cast<std::size_t>(row) * width + j] = Bf16(
        (input[static_cast<std::size_t>(row) * width + j] - mean) * scale *
            weight[j] +
        bias[j]);
  }
}

// Fast 2^x for the online softmax: one v_exp_f32 instead of the ~7
// instructions of exp2f's denormal/out-of-range fixup. Every argument here is
// non-positive (d - rowmax, m_prev - m_new), so clamping at -60 only folds the
// -inf of a masked-out key into an exactly-negligible probability.
__device__ __forceinline__ float Exp2Fast(float x) {
  float out;
  asm("v_exp_f32 %0, %1" : "=v"(out) : "v"(fmaxf(x, -60.0F)));
  return out;
}

// Round-to-nearest-even pair of F32 -> BF16 packed in one dword, matching the
// rounding of the hip_bfloat16 constructor with ~7 instructions instead of ~18.
__device__ __forceinline__ unsigned int PackBf16Pair(float low, float high) {
  unsigned int a = __float_as_uint(low);
  unsigned int b = __float_as_uint(high);
  a += 0x7FFFu + ((a >> 16) & 1u);
  b += 0x7FFFu + ((b >> 16) & 1u);
  return (a >> 16) | (b & 0xFFFF0000u);
}

__global__ void QkvSplitHy4(const float* input, const float* bias, Bf16* q,
                            Bf16* k, Bf16* v, unsigned count) {
  const std::uint64_t i =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::uint64_t>(count) * kHidden) return;
  const unsigned token = static_cast<unsigned>(i / kHidden);
  const unsigned head = static_cast<unsigned>((i % kHidden) / kHeadDim);
  const unsigned d = static_cast<unsigned>(i % kHeadDim);
  const unsigned src = head * kHeadDim + d;
  const std::size_t base = static_cast<std::size_t>(token) * 3 * kHidden;
  const std::size_t target =
      (static_cast<std::size_t>(head) * count + token) * kHeadDim + d;
  q[target] = Bf16(input[base + src] + bias[src]);
  k[target] = Bf16(input[base + kHidden + src] + bias[kHidden + src]);
  v[target] = Bf16(input[base + 2 * kHidden + src] + bias[2 * kHidden + src]);
}

// Step 25: the TP2 Q|K|V split for this rank's 8 heads (576 columns). Identical
// math to QkvSplitHy4, only the head count and hidden slice shrink; each rank's
// q/k/v are compact [8, count, 72] tiles for the kHalfHidden attention kernels.
// Step 26: `patch_off`/`patch_n` let the overlapped TP2 pipeline split a layer
// into two patch halves, so `QKV(half0)` and `QKV(half1)` write disjoint rows
// of `work` and one call keeps `q/k/v` in the full [head, count, 72] layout.
__global__ void QkvSplitHalfHy4(const float* input, const float* bias, Bf16* q,
                                Bf16* k, Bf16* v, unsigned count,
                                unsigned patch_off, unsigned patch_n) {
  const std::uint64_t i =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= std::uint64_t{patch_n} * kHalfHidden) return;
  // `input` points at the first row of this patch range, so rows are local.
  const unsigned patch_local = static_cast<unsigned>(i / kHalfHidden);
  const unsigned src = static_cast<unsigned>(i % kHalfHidden);
  const unsigned head = src / kHeadDim;
  const unsigned d = src % kHeadDim;
  const std::size_t base = std::uint64_t{patch_local} * 3 * kHalfHidden;
  const unsigned patch = patch_off + patch_local;
  const std::size_t target =
      (std::uint64_t{head} * count + patch) * kHeadDim + d;
  q[target] = Bf16(input[base + src] + bias[src]);
  k[target] = Bf16(input[base + kHalfHidden + src] + bias[kHalfHidden + src]);
  v[target] =
      Bf16(input[base + 2 * kHalfHidden + src] + bias[2 * kHalfHidden + src]);
}

// Step 25: pack one rank's F32 partial into the BF16 exchange buffer. BF16
// keeps the full FP32 exponent range, so no overflow is possible.
__global__ void PackF32ToBf16Hy4(const float* __restrict__ src,
                                 Bf16* __restrict__ dst, std::uint64_t n) {
  const std::uint64_t i =
      std::uint64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = Bf16(src[i]);
}

// Keeps -ffast-math from reassociating `local + peer` across `bias` or
// `hidden[g]`, so IEEE-754 float addition commutativity holds strictly on both
// ranks across future ROCm/LLVM upgrades.
__device__ __forceinline__ float MaterializeFp32(float v) {
  asm volatile("" : "+v"(v));
  return v;
}

// Step 25: both ranks add local + peer + bias in the same order. IEEE-754 float
// addition is commutative, so materializing `local + peer` before adding `bias`
// and `hidden` guarantees `hidden` stays bit-identical on both ranks even under
// -ffast-math. Templating kWidth = kHidden turns `g % kWidth` into a 3-inst
// magic multiply instead of a 64-bit software division (EncodeTp2 caps image
// area at 16,777,216 px -> max g = 65,536 * 1,152 = 75.5M << 2^32).
template <unsigned kWidth = kHidden>
__global__ void AddBf16PairBiasResidualHy4(
    float* __restrict__ hidden, const Bf16* __restrict__ local_bf16,
    const Bf16* __restrict__ peer_bf16, const float* __restrict__ bias,
    std::uint64_t elem_offset, std::uint64_t chunk_elems) {
  const std::uint64_t i =
      std::uint64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i < chunk_elems) {
    const std::uint64_t g = elem_offset + i;
    const float pair = MaterializeFp32(static_cast<float>(local_bf16[i]) +
                                       static_cast<float>(peer_bf16[i]));
    const float with_bias =
        MaterializeFp32(pair + bias[static_cast<std::uint32_t>(g) % kWidth]);
    hidden[g] = MaterializeFp32(hidden[g] + with_bias);
  }
}

// Step 26: pack one patch row of F32 partials into the 1,232-byte INT8 packet.
// One warp owns one 64-value group (18 warps / 576 threads per patch), so two
// values per lane and a width-32 max-abs butterfly is all the reduction the
// scale needs: no LDS, no scratch, and every group gets its own symmetric
// scale = maxabs / 127. `scale == 0` (an all-zero group) quantizes to zeros.
__global__ __launch_bounds__(18 * 32) void PackF32ToInt8Group64Hy4(
    const float* __restrict__ src, std::uint8_t* __restrict__ dst) {
  const unsigned group = threadIdx.x >> 5;
  const unsigned lane = threadIdx.x & 31u;
  const std::size_t base =
      std::size_t{blockIdx.x} * kHidden + group * kTpInt8Group;
  const float v0 = src[base + lane];
  const float v1 = src[base + lane + 32u];
  float maxabs = fmaxf(fabsf(v0), fabsf(v1));
  maxabs = fmaxf(maxabs, __shfl_xor(maxabs, 16));
  maxabs = fmaxf(maxabs, __shfl_xor(maxabs, 8));
  maxabs = fmaxf(maxabs, __shfl_xor(maxabs, 4));
  maxabs = fmaxf(maxabs, __shfl_xor(maxabs, 2));
  maxabs = fmaxf(maxabs, __shfl_xor(maxabs, 1));
  const float scale = maxabs > 0.0F ? maxabs / 127.0F : 0.0F;
  const float inv_scale = scale > 0.0F ? 1.0F / scale : 0.0F;
  std::uint8_t* row = dst + std::size_t{blockIdx.x} * kTpInt8RowBytes;
  const auto quantize = [&](float value) {
    const float clamped = fminf(127.0F, fmaxf(-127.0F, value * inv_scale));
    return static_cast<std::uint8_t>(static_cast<std::int8_t>(rintf(clamped)));
  };
  row[group * kTpInt8Group + lane] = quantize(v0);
  row[group * kTpInt8Group + lane + 32u] = quantize(v1);
  if (lane == 0) {
    reinterpret_cast<float*>(row + kHidden)[group] = scale;
  }
}

// Step 26: both ranks dequantize their own and the peer's group-64 INT8 packet
// with the packet's own F32 scales and then follow the exact Step 25 addition
// order. Every operate-and-materialize step is IEEE-754 commutative, so
// `hidden` stays bit-identical on both ranks even under -ffast-math, and the
// F32 scale means the dequantized product can never overflow.
template <unsigned kWidth = kHidden>
__global__ void AddInt8PairBiasResidualHy4(
    float* __restrict__ hidden, const std::uint8_t* __restrict__ local_packet,
    const std::uint8_t* __restrict__ peer_packet, const float* __restrict__ bias,
    std::uint64_t elem_offset, std::uint64_t chunk_elems) {
  const std::uint64_t i =
      std::uint64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= chunk_elems) return;
  // `elem_offset` is always a multiple of kWidth, so `c` is the column and the
  // packet row is chunk-local.
  const std::uint64_t patch = i / kWidth;
  const unsigned c = static_cast<unsigned>(i - patch * kWidth);
  const unsigned group = c / kTpInt8Group;
  const std::uint8_t* local_row = local_packet + patch * kTpInt8RowBytes;
  const std::uint8_t* peer_row = peer_packet + patch * kTpInt8RowBytes;
  const float local_scale =
      reinterpret_cast<const float*>(local_row + kHidden)[group];
  const float peer_scale =
      reinterpret_cast<const float*>(peer_row + kHidden)[group];
  // Both products are materialized too: -ffast-math would otherwise contract
  // `local = q * scale` into the `local + peer` add, and rank 0 would then
  // compute fma(q_local, scale_local, peer) while rank 1 computes
  // fma(q_peer, scale_peer, local) - no longer commutative.
  const float local =
      MaterializeFp32(static_cast<float>(
                          reinterpret_cast<const std::int8_t*>(local_row)[c]) *
                      local_scale);
  const float peer =
      MaterializeFp32(static_cast<float>(
                          reinterpret_cast<const std::int8_t*>(peer_row)[c]) *
                      peer_scale);
  const std::uint64_t g = elem_offset + i;
  const float pair = MaterializeFp32(local + peer);
  const float with_bias = MaterializeFp32(pair + bias[c]);
  hidden[g] = MaterializeFp32(hidden[g] + with_bias);
}

// Step 31 Track 2A-2: register-cached standalone LayerNorm for width ==
// kHidden (1,152). 256 threads handle 5 values each, read global `input`
// once into registers, and reduce sum/variance through a wave32 butterfly
// plus one 8-float shared slot per reduction. Output is within 1 ULP of the
// untouched LayerNormHy4 fallback.
__global__ __launch_bounds__(kThreads) void LayerNormRegHy4(
    const float* __restrict__ input, Bf16* __restrict__ output,
    const float* __restrict__ weight, const float* __restrict__ bias,
    float eps) {
  constexpr unsigned kValues = (kHidden + kThreads - 1) / kThreads;
  static_assert(kValues == 5, "expected 5 values per thread");
  __shared__ float wsum[8];
  __shared__ float wvar[8];
  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31u;
  const unsigned wave = tid >> 5;
  const std::size_t base = std::size_t{blockIdx.x} * kHidden;
  float vals[kValues];
  float sum_val = 0.0F;
#pragma unroll
  for (unsigned k = 0; k < kValues; ++k) {
    const unsigned j = tid + k * kThreads;
    if (j < kHidden) {
      const float v = input[base + j];
      vals[k] = v;
      sum_val += v;
    } else {
      vals[k] = 0.0F;
    }
  }
  sum_val += __shfl_xor(sum_val, 16, 32);
  sum_val += __shfl_xor(sum_val, 8, 32);
  sum_val += __shfl_xor(sum_val, 4, 32);
  sum_val += __shfl_xor(sum_val, 2, 32);
  sum_val += __shfl_xor(sum_val, 1, 32);
  if (lane == 0) wsum[wave] = sum_val;
  __syncthreads();
  const float total = ((wsum[0] + wsum[1]) + (wsum[2] + wsum[3])) +
                      ((wsum[4] + wsum[5]) + (wsum[6] + wsum[7]));
  const float mean = total / static_cast<float>(kHidden);
  float var_val = 0.0F;
#pragma unroll
  for (unsigned k = 0; k < kValues; ++k) {
    const unsigned j = tid + k * kThreads;
    if (j < kHidden) {
      const float centered = vals[k] - mean;
      var_val += centered * centered;
    }
  }
  var_val += __shfl_xor(var_val, 16, 32);
  var_val += __shfl_xor(var_val, 8, 32);
  var_val += __shfl_xor(var_val, 4, 32);
  var_val += __shfl_xor(var_val, 2, 32);
  var_val += __shfl_xor(var_val, 1, 32);
  if (lane == 0) wvar[wave] = var_val;
  __syncthreads();
  const float total_var = ((wvar[0] + wvar[1]) + (wvar[2] + wvar[3])) +
                          ((wvar[4] + wvar[5]) + (wvar[6] + wvar[7]));
  const float inv_std =
      rsqrtf(total_var / static_cast<float>(kHidden) + eps);
#pragma unroll
  for (unsigned k = 0; k < kValues; ++k) {
    const unsigned j = tid + k * kThreads;
    if (j < kHidden) {
      output[base + j] =
          Bf16((vals[k] - mean) * inv_std * weight[j] + bias[j]);
    }
  }
}

// Step 31 Track 2A-2: fuse the TP2 INT8 pair add, bias/residual and LayerNorm
// into one launch. Each block owns one patch row; 256 threads hold all 1,152
// hidden values in `float vals[5]` registers, so LayerNorm never re-reads
// `hidden` from global memory. `hidden` follows AddInt8PairBiasResidualHy4's
// exact materialized commutative sequence, keeping both ranks bit-identical.
__global__ __launch_bounds__(kThreads) void AddInt8PairBiasResidualLayerNormHy4(
    float* __restrict__ hidden, Bf16* __restrict__ normalized,
    const std::uint8_t* __restrict__ local_packet,
    const std::uint8_t* __restrict__ peer_packet,
    const float* __restrict__ proj_bias, const float* __restrict__ ln_weight,
    const float* __restrict__ ln_bias, unsigned patch_off, float eps) {
  constexpr unsigned kValues = (kHidden + kThreads - 1) / kThreads;
  static_assert(kValues == 5, "expected 5 values per thread");
  __shared__ float wsum[8];
  __shared__ float wvar[8];
  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31u;
  const unsigned wave = tid >> 5;
  const unsigned patch_local = blockIdx.x;
  const unsigned patch = patch_off + patch_local;
  const std::uint8_t* const local_row =
      local_packet + std::size_t{patch_local} * kTpInt8RowBytes;
  const std::uint8_t* const peer_row =
      peer_packet + std::size_t{patch_local} * kTpInt8RowBytes;
  const auto* const local_i8 =
      reinterpret_cast<const std::int8_t*>(local_row);
  const auto* const peer_i8 =
      reinterpret_cast<const std::int8_t*>(peer_row);
  const auto* const local_scales =
      reinterpret_cast<const float*>(local_row + kHidden);
  const auto* const peer_scales =
      reinterpret_cast<const float*>(peer_row + kHidden);
  float vals[kValues];
  float sum_val = 0.0F;
#pragma unroll
  for (unsigned k = 0; k < kValues; ++k) {
    const unsigned j = tid + k * kThreads;
    if (j < kHidden) {
      const unsigned group = j / kTpInt8Group;
      const float local = MaterializeFp32(
          static_cast<float>(local_i8[j]) * local_scales[group]);
      const float peer = MaterializeFp32(
          static_cast<float>(peer_i8[j]) * peer_scales[group]);
      const std::size_t g = std::size_t{patch} * kHidden + j;
      const float pair = MaterializeFp32(local + peer);
      const float with_bias = MaterializeFp32(pair + proj_bias[j]);
      const float h = MaterializeFp32(hidden[g] + with_bias);
      hidden[g] = h;
      vals[k] = h;
      sum_val += h;
    } else {
      vals[k] = 0.0F;
    }
  }
  sum_val += __shfl_xor(sum_val, 16, 32);
  sum_val += __shfl_xor(sum_val, 8, 32);
  sum_val += __shfl_xor(sum_val, 4, 32);
  sum_val += __shfl_xor(sum_val, 2, 32);
  sum_val += __shfl_xor(sum_val, 1, 32);
  if (lane == 0) wsum[wave] = sum_val;
  __syncthreads();
  const float total = ((wsum[0] + wsum[1]) + (wsum[2] + wsum[3])) +
                      ((wsum[4] + wsum[5]) + (wsum[6] + wsum[7]));
  const float mean = total / static_cast<float>(kHidden);
  float var_val = 0.0F;
#pragma unroll
  for (unsigned k = 0; k < kValues; ++k) {
    const unsigned j = tid + k * kThreads;
    if (j < kHidden) {
      const float centered = vals[k] - mean;
      var_val += centered * centered;
    }
  }
  var_val += __shfl_xor(var_val, 16, 32);
  var_val += __shfl_xor(var_val, 8, 32);
  var_val += __shfl_xor(var_val, 4, 32);
  var_val += __shfl_xor(var_val, 2, 32);
  var_val += __shfl_xor(var_val, 1, 32);
  if (lane == 0) wvar[wave] = var_val;
  __syncthreads();
  const float total_var = ((wvar[0] + wvar[1]) + (wvar[2] + wvar[3])) +
                          ((wvar[4] + wvar[5]) + (wvar[6] + wvar[7]));
  const float inv_std =
      rsqrtf(total_var / static_cast<float>(kHidden) + eps);
#pragma unroll
  for (unsigned k = 0; k < kValues; ++k) {
    const unsigned j = tid + k * kThreads;
    if (j < kHidden) {
      normalized[std::size_t{patch} * kHidden + j] =
          Bf16((vals[k] - mean) * inv_std * ln_weight[j] + ln_bias[j]);
    }
  }
}

using Fragment = __attribute__((ext_vector_type(16))) short;
using Accumulator = __attribute__((ext_vector_type(8))) float;

__device__ __forceinline__ Fragment LoadRow(const Bf16* row, unsigned d) {
  union {
    Fragment f;
    uint4 u[2];
  } value;
  const auto* x = reinterpret_cast<const uint4*>(row + d);
  value.u[0] = x[0];
  value.u[1] = d + 16 <= kHeadDim ? x[1] : uint4{0, 0, 0, 0};
  return value.f;
}

// Loads one 16-wide, 16-byte-aligned BF16 tile row into a WMMA fragment.
__device__ __forceinline__ Fragment LoadShared16(const Bf16* row) {
  union {
    Fragment f;
    uint4 u[2];
  } value;
  const auto* x = reinterpret_cast<const uint4*>(row);
  value.u[0] = x[0];
  value.u[1] = x[1];
  return value.f;
}

// Step 22.2: BF16×BF16→F32 GEMM for the ViT projections, i.e.
//   output[r][o] = sum_k float(input[r][k]) * float(weight[o][k])
// with the exact scalar order hipblasGemmEx used (OP_T weight, ld = in). Every
// ViT shape has in % 16 == 0, so each BK chunk loads with 16-byte uint4 reads;
// the 40-BF16 (80 B) LDS stride keeps both k_off = 0 and k_off = 16 aligned.
__global__ __launch_bounds__(256) void Bf16GemmWmmaHy4(
    const Bf16* __restrict__ input, const Bf16* __restrict__ weight,
    float* __restrict__ output, unsigned rows, unsigned out, unsigned in) {
  constexpr unsigned kM = 128, kN = 128, kK = 32, kStride = 40;
  __shared__ __attribute__((aligned(16))) Bf16 sA[kM][kStride];
  __shared__ __attribute__((aligned(16))) Bf16 sB[kN][kStride];
  const unsigned tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
  const unsigned w_m = wave / 2, w_n = wave % 2;
  const unsigned block_m = blockIdx.y * kM, block_n = blockIdx.x * kN;
  Accumulator acc[2][4]{};
  for (unsigned k0 = 0; k0 < in; k0 += kK) {
    // 128 rows x 4 uint4 = 512 chunks over 256 threads, two per thread.
#pragma unroll
    for (unsigned pass = 0; pass < 2; ++pass) {
      const unsigned idx = tid + pass * 256u;
      const unsigned r_loc = idx >> 2, c_vec = (idx & 3u) << 3;
      const unsigned gk = k0 + c_vec;
      auto* dst_a = reinterpret_cast<uint4*>(&sA[r_loc][c_vec]);
      auto* dst_b = reinterpret_cast<uint4*>(&sB[r_loc][c_vec]);
      const unsigned gr = block_m + r_loc;
      if (gr < rows && gk < in) {
        *dst_a = *reinterpret_cast<const uint4*>(
            input + std::size_t{gr} * in + gk);
      } else {
        *dst_a = uint4{0, 0, 0, 0};
      }
      const unsigned go = block_n + r_loc;
      if (go < out && gk < in) {
        *dst_b = *reinterpret_cast<const uint4*>(
            weight + std::size_t{go} * in + gk);
      } else {
        *dst_b = uint4{0, 0, 0, 0};
      }
    }
    __syncthreads();
#pragma unroll
    for (unsigned kb = 0; kb < 2; ++kb) {
      const unsigned k_off = kb * 16;
      Fragment a[2];
      Fragment b[4];
#pragma unroll
      for (unsigned mi = 0; mi < 2; ++mi) {
        a[mi] = LoadShared16(&sA[w_m * 32 + mi * 16 + lane % 16][k_off]);
      }
#pragma unroll
      for (unsigned ni = 0; ni < 4; ++ni) {
        b[ni] = LoadShared16(&sB[w_n * 64 + ni * 16 + lane % 16][k_off]);
      }
#pragma unroll
      for (unsigned mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (unsigned ni = 0; ni < 4; ++ni) {
          acc[mi][ni] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
              a[mi], b[ni], acc[mi][ni]);
        }
      }
    }
    __syncthreads();
  }
  const unsigned col = lane % 16;
#pragma unroll
  for (unsigned mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      const unsigned row = block_m + w_m * 32 + mi * 16 + 2 * i + lane / 16;
      if (row >= rows) continue;
      float* dst = output + std::size_t{row} * out + block_n + w_n * 64 + col;
#pragma unroll
      for (unsigned ni = 0; ni < 4; ++ni) {
        if (block_n + w_n * 64 + ni * 16 + col < out) {
          dst[ni * 16] = acc[mi][ni][i];
        }
      }
    }
  }
}

// Step 30 Track 4: the ViT GEMM with the projection's epilogue folded in, so
// one launch replaces "WMMA GEMM into an F32 workspace + separate elementwise
// pass". The WMMA tile (128x128, kK = 32), the wave mapping, the LDS footprint
// (2 x 128 x 40 BF16 = 20,480 B) and therefore the occupancy are identical to
// Bf16GemmWmmaHy4; the only structural change is that the next kK tile is
// prefetched into 16 VGPRs while the current tile's 16 WMMAs retire, so global
// load latency hides behind tensor work instead of a barrier stall. Every
// epilogue reproduces the standalone kernel's arithmetic verbatim and in the
// same operand order, so V2 output is bit-identical to "V1 GEMM + epilogue".
enum class VitGemmEpilogue : unsigned {
  // float[rows, out]: identical store to Bf16GemmWmmaHy4.
  kPlainF32 = 0,
  // Bf16[rows, out] = Bf16(tanh GELU(acc + bias)): ActivateHy4(approximate).
  kBiasGeluBf16 = 1,
  // Bf16[rows, out] = Bf16(acc + bias).
  kBiasBf16 = 2,
  // hidden[rows, out] += acc + bias: BiasResidualHy4.
  kBiasResidualF32 = 3,
  // 1,232-byte TP2 group-64 INT8 packet: PackF32ToInt8Group64Hy4.
  kInt8Group64 = 4,
  // Bf16[rows, out] = Bf16(erf GELU(acc + bias)): ActivateHy4(!approximate),
  // i.e. the exact-erf GELU the merger mm.0 projection uses.
  kBiasErfGeluBf16 = 5,
  // QkvSplitHy4/QkvSplitHalfHy4 folded into the store: Bf16(acc + bias)
  // transposed into [q|k|v][head, total_count, 72] planes.
  kQkvSplitBf16 = 6,
};

template <VitGemmEpilogue kMode>
__global__ __launch_bounds__(256) void Bf16GemmWmmaHy4V2(
    const Bf16* __restrict__ input, const Bf16* __restrict__ weight,
    void* __restrict__ output, const float* __restrict__ bias, unsigned rows,
    unsigned out, unsigned in, unsigned qkv_total_count,
    unsigned qkv_patch_off) {
  constexpr unsigned kM = 128, kN = 128, kK = 32, kStride = 40;
  __shared__ __attribute__((aligned(16))) Bf16 sA[kM][kStride];
  __shared__ __attribute__((aligned(16))) Bf16 sB[kN][kStride];
  const unsigned tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
  const unsigned w_m = wave / 2, w_n = wave % 2;
  const unsigned block_m = blockIdx.y * kM, block_n = blockIdx.x * kN;
  Accumulator acc[2][4]{};

  // Prologue: the k0 = 0 tile goes straight to LDS, because there is nothing to
  // overlap its latency with yet.
#pragma unroll
  for (unsigned pass = 0; pass < 2; ++pass) {
    const unsigned idx = tid + pass * 256u;
    const unsigned r_loc = idx >> 2, c_vec = (idx & 3u) << 3;
    const unsigned gk = c_vec;  // k0 == 0
    const unsigned gr = block_m + r_loc, go = block_n + r_loc;
    auto* const dst_a = reinterpret_cast<uint4*>(&sA[r_loc][c_vec]);
    auto* const dst_b = reinterpret_cast<uint4*>(&sB[r_loc][c_vec]);
    if (gr < rows && gk < in) {
      *dst_a =
          *reinterpret_cast<const uint4*>(input + std::size_t{gr} * in + gk);
    } else {
      *dst_a = uint4{0, 0, 0, 0};
    }
    if (go < out && gk < in) {
      *dst_b = *reinterpret_cast<const uint4*>(weight +
                                               std::size_t{go} * in + gk);
    } else {
      *dst_b = uint4{0, 0, 0, 0};
    }
  }
  __syncthreads();

  // k0 + kK < in guarantees a successor tile, so both barriers below are
  // unconditional; the final (possibly 16-column) tile is peeled after the loop
  // and reuses the LDS contents the last iteration committed. That keeps the
  // loop body free of any conditional __syncthreads(), which is what kept the
  // Step 29 kernels spill-free (negative #15).
  unsigned k0 = 0;
  for (; k0 + kK < in; k0 += kK) {
    const unsigned k_next = k0 + kK;
    // The next tile's global loads start before the fragment loads of the
    // current one, so their VMEM latency retires behind 16 WMMAs.
    uint4 pa[2], pb[2];
#pragma unroll
    for (unsigned pass = 0; pass < 2; ++pass) {
      const unsigned idx = tid + pass * 256u;
      const unsigned r_loc = idx >> 2, c_vec = (idx & 3u) << 3;
      const unsigned gk = k_next + c_vec;
      const unsigned gr = block_m + r_loc, go = block_n + r_loc;
      if (gr < rows && gk < in) {
        pa[pass] = *reinterpret_cast<const uint4*>(input +
                                                   std::size_t{gr} * in + gk);
      } else {
        pa[pass] = uint4{0, 0, 0, 0};
      }
      if (go < out && gk < in) {
        pb[pass] = *reinterpret_cast<const uint4*>(weight +
                                                   std::size_t{go} * in + gk);
      } else {
        pb[pass] = uint4{0, 0, 0, 0};
      }
    }
#pragma unroll
    for (unsigned kb = 0; kb < 2; ++kb) {
      const unsigned k_off = kb * 16;
      Fragment a[2];
      Fragment b[4];
#pragma unroll
      for (unsigned mi = 0; mi < 2; ++mi) {
        a[mi] = LoadShared16(&sA[w_m * 32 + mi * 16 + lane % 16][k_off]);
      }
#pragma unroll
      for (unsigned ni = 0; ni < 4; ++ni) {
        b[ni] = LoadShared16(&sB[w_n * 64 + ni * 16 + lane % 16][k_off]);
      }
#pragma unroll
      for (unsigned mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (unsigned ni = 0; ni < 4; ++ni) {
          acc[mi][ni] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
              a[mi], b[ni], acc[mi][ni]);
        }
      }
    }
    __syncthreads();  // every wave has finished reading sA/sB
#pragma unroll
    for (unsigned pass = 0; pass < 2; ++pass) {
      const unsigned idx = tid + pass * 256u;
      const unsigned r_loc = idx >> 2, c_vec = (idx & 3u) << 3;
      *reinterpret_cast<uint4*>(&sA[r_loc][c_vec]) = pa[pass];
      *reinterpret_cast<uint4*>(&sB[r_loc][c_vec]) = pb[pass];
    }
    __syncthreads();  // sA/sB hold the next tile
  }
  // Peeled final tile: sA/sB already hold it (k0 == 0 when in <= kK, so the
  // prologue's tile is the one consumed here).
#pragma unroll
  for (unsigned kb = 0; kb < 2; ++kb) {
    const unsigned k_off = kb * 16;
    Fragment a[2];
    Fragment b[4];
#pragma unroll
    for (unsigned mi = 0; mi < 2; ++mi) {
      a[mi] = LoadShared16(&sA[w_m * 32 + mi * 16 + lane % 16][k_off]);
    }
#pragma unroll
    for (unsigned ni = 0; ni < 4; ++ni) {
      b[ni] = LoadShared16(&sB[w_n * 64 + ni * 16 + lane % 16][k_off]);
    }
#pragma unroll
    for (unsigned mi = 0; mi < 2; ++mi) {
#pragma unroll
      for (unsigned ni = 0; ni < 4; ++ni) {
        acc[mi][ni] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            a[mi], b[ni], acc[mi][ni]);
      }
    }
  }

  const unsigned col = lane % 16;
  const unsigned half = lane / 16;
  if constexpr (kMode == VitGemmEpilogue::kInt8Group64) {
    // Precondition (checked by the launcher): out == kHidden, so every 128-wide
    // block covers exactly two 64-wide groups and this wave owns the one its 64
    // columns fall in: one wave == one packet group, and no reduction, scale or
    // quantized store ever crosses a group boundary.
    const unsigned group = blockIdx.x * 2u + w_n;
    auto* const packets = static_cast<std::uint8_t*>(output);
#pragma unroll
    for (unsigned mi = 0; mi < 2; ++mi) {
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        float local_max =
            fmaxf(fmaxf(fabsf(acc[mi][0][i]), fabsf(acc[mi][1][i])),
                  fmaxf(fabsf(acc[mi][2][i]), fabsf(acc[mi][3][i])));
        // Width-16 butterfly: lane ^ 8/4/2/1 never sets bit 4, so the 16 lanes
        // that own row 2*i + 0 and the 16 that own row 2*i + 1 reduce strictly
        // within their own row. A __shfl_xor(..., 16) would mix the two rows
        // and corrupt every scale.
        local_max = fmaxf(local_max, __shfl_xor(local_max, 8, 32));
        local_max = fmaxf(local_max, __shfl_xor(local_max, 4, 32));
        local_max = fmaxf(local_max, __shfl_xor(local_max, 2, 32));
        local_max = fmaxf(local_max, __shfl_xor(local_max, 1, 32));
        const unsigned row = block_m + w_m * 32 + mi * 16 + 2 * i + half;
        if (row >= rows) continue;
        // Exact PackF32ToInt8Group64Hy4 arithmetic: symmetric group-64 scale
        // from the group max-abs, and an all-zero group quantizes to zeros.
        const float scale = local_max > 0.0F ? local_max / 127.0F : 0.0F;
        const float inv_scale = scale > 0.0F ? 1.0F / scale : 0.0F;
        std::uint8_t* const packet_row =
            packets + std::size_t{row} * kTpInt8RowBytes;
        const unsigned g_col = group * kTpInt8Group + col;
#pragma unroll
        for (unsigned ni = 0; ni < 4; ++ni) {
          const float clamped =
              fminf(127.0F, fmaxf(-127.0F, acc[mi][ni][i] * inv_scale));
          packet_row[g_col + ni * 16u] = static_cast<std::uint8_t>(
              static_cast<std::int8_t>(rintf(clamped)));
        }
        if (col == 0) {
          // AddInt8PairBiasResidualHy4 reads the 18 F32 scales at this offset.
          reinterpret_cast<float*>(packet_row + kHidden)[group] = scale;
        }
      }
    }
  } else if constexpr (kMode == VitGemmEpilogue::kQkvSplitBf16) {
    // Precondition (checked by the launcher): out == 3 * stride_hidden with
    // stride_hidden either kHalfHidden (576, TP2) or kHidden (1,152, single
    // GPU). Precompute the column-only decomposition once per wave: it is
    // invariant across mi and i, so no integer division remains in the inner
    // store loop. The store order and Bf16(raw + bias) arithmetic reproduce
    // QkvSplitHy4/QkvSplitHalfHy4 bit-for-bit identically.
    auto* const out_bf16 = static_cast<Bf16*>(output);
    const unsigned stride_hidden = out / 3u;
    const std::size_t plane_elems =
        std::size_t{qkv_total_count} * stride_hidden;
    unsigned col_idx_arr[4];
    unsigned which_arr[4], head_arr[4], d_arr[4];
    float bias_arr[4];
#pragma unroll
    for (unsigned ni = 0; ni < 4; ++ni) {
      const unsigned ci = block_n + w_n * 64 + ni * 16 + col;
      col_idx_arr[ni] = ci;
      if (ci < out) {
        const unsigned which = ci / stride_hidden;
        const unsigned src = ci - which * stride_hidden;
        const unsigned head = src / kHeadDim;
        const unsigned d = src - head * kHeadDim;
        which_arr[ni] = which;
        head_arr[ni] = head;
        d_arr[ni] = d;
        bias_arr[ni] = bias[ci];
      } else {
        which_arr[ni] = 0;
        head_arr[ni] = 0;
        d_arr[ni] = 0;
        bias_arr[ni] = 0.0F;
      }
    }
#pragma unroll
    for (unsigned mi = 0; mi < 2; ++mi) {
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        const unsigned row = block_m + w_m * 32 + mi * 16 + 2 * i + half;
        if (row >= rows) continue;
        const unsigned patch = qkv_patch_off + row;
#pragma unroll
        for (unsigned ni = 0; ni < 4; ++ni) {
          if (col_idx_arr[ni] >= out) continue;
          const std::size_t dst =
              std::size_t{which_arr[ni]} * plane_elems +
              (std::size_t{head_arr[ni]} * qkv_total_count + patch) *
                  kHeadDim +
              d_arr[ni];
          out_bf16[dst] = Bf16(acc[mi][ni][i] + bias_arr[ni]);
        }
      }
    }
  } else if constexpr (kMode == VitGemmEpilogue::kBiasResidualF32) {
    auto* const hidden = static_cast<float*>(output);
#pragma unroll
    for (unsigned mi = 0; mi < 2; ++mi) {
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        const unsigned row = block_m + w_m * 32 + mi * 16 + 2 * i + half;
        if (row >= rows) continue;
        float* const dst =
            hidden + std::size_t{row} * out + block_n + w_n * 64 + col;
#pragma unroll
        for (unsigned ni = 0; ni < 4; ++ni) {
          const unsigned col_idx = block_n + w_n * 64 + ni * 16 + col;
          if (col_idx < out) {
            // Exactly BiasResidualHy4's `hidden + projection + bias` order.
            dst[ni * 16] =
                (dst[ni * 16] + acc[mi][ni][i]) + bias[col_idx];
          }
        }
      }
    }
  } else {
    auto* const out_f32 = static_cast<float*>(output);
    auto* const out_bf16 = static_cast<Bf16*>(output);
#pragma unroll
    for (unsigned mi = 0; mi < 2; ++mi) {
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        const unsigned row = block_m + w_m * 32 + mi * 16 + 2 * i + half;
        if (row >= rows) continue;
        const std::size_t base =
            std::size_t{row} * out + block_n + w_n * 64 + col;
#pragma unroll
        for (unsigned ni = 0; ni < 4; ++ni) {
          const unsigned col_idx = block_n + w_n * 64 + ni * 16 + col;
          if (col_idx >= out) continue;
          const float raw = acc[mi][ni][i];
          if constexpr (kMode == VitGemmEpilogue::kPlainF32) {
            out_f32[base + ni * 16] = raw;
          } else {
            // ActivateHy4's `input[i] + bias[i % width]`, same operand order.
            const float x = raw + bias[col_idx];
            if constexpr (kMode == VitGemmEpilogue::kBiasGeluBf16) {
              // Verbatim ActivateHy4(approximate = true) tanh GELU.
              const float gelu = 0.5F * x *
                                 (1.0F + tanhf(0.7978845608028654F *
                                               (x + 0.044715F * x * x * x)));
              out_bf16[base + ni * 16] = Bf16(gelu);
            } else if constexpr (kMode ==
                                 VitGemmEpilogue::kBiasErfGeluBf16) {
              // Verbatim ActivateHy4(approximate = false) erf GELU.
              const float gelu =
                  0.5F * x * (1.0F + erff(x * 0.7071067811865475F));
              out_bf16[base + ni * 16] = Bf16(gelu);
            } else {
              out_bf16[base + ni * 16] = Bf16(x);
            }
          }
        }
      }
    }
  }
}

// Step 25: `kOutStride` templates only the final output row stride, so the
// single-GPU Encode() path (kOutStride = kHidden) compiles to the identical
// machine code while TP2 writes a compact [count, kHalfHidden] tile.
template <unsigned kOutStride = kHidden>
__global__ __launch_bounds__(256) void FusedAttentionHy4(
    const Bf16* q, const Bf16* k, const Bf16* v, Bf16* output, unsigned count) {
  constexpr unsigned kQueries = 128, kKeys = 32;
  __shared__ float p[kKeys][kQueries + 1], values[kKeys][kHeadDim + 1],
      stats[kQueries][3];
  const unsigned tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
  const unsigned first = blockIdx.x * kQueries, head = blockIdx.y;
  const std::size_t offset = std::size_t{head} * count * kHeadDim;
  q += offset;
  k += offset;
  v += offset;
  if (tid < kQueries) {
    stats[tid][0] = -INFINITY;
    stats[tid][1] = 0;
  }
  float accum[4][9]{};
  const float scale = rsqrtf(static_cast<float>(kHeadDim));
  for (unsigned base = 0; base < count; base += kKeys) {
    for (unsigned qoff = 0; qoff < kQueries; qoff += 64) {
      Accumulator dot{};
      const unsigned qr = first + qoff + (wave / 2) * 16 + lane % 16;
      const unsigned kr = base + (wave % 2) * 16 + lane % 16;
#pragma unroll
      for (unsigned d = 0; d < kHeadDim; d += 16) {
        const Fragment a = qr < count
                               ? LoadRow(q + std::size_t{qr} * kHeadDim, d)
                               : Fragment{};
        const Fragment b = kr < count
                               ? LoadRow(k + std::size_t{kr} * kHeadDim, d)
                               : Fragment{};
        dot = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, dot);
      }
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        const unsigned row = qoff + (wave / 2) * 16 + 2 * i + lane / 16;
        const unsigned key = (wave % 2) * 16 + lane % 16;
        p[key][row] = base + key < count ? dot[i] * scale : -INFINITY;
      }
    }
    for (unsigned i = tid; i < kKeys * kHeadDim; i += blockDim.x) {
      const unsigned key = i / kHeadDim, d = i % kHeadDim;
      values[key][d] =
          base + key < count
              ? static_cast<float>(v[std::size_t{base + key} * kHeadDim + d])
              : 0.0F;
    }
    __syncthreads();
    for (unsigned qoff = 0; qoff < kQueries; qoff += 64) {
      const unsigned row = qoff + tid / 4, l = tid % 4;
      float maximum = -INFINITY;
#pragma unroll
      for (unsigned key = l; key < kKeys; key += 4) {
        maximum = fmaxf(maximum, p[key][row]);
      }
      maximum = fmaxf(maximum, __shfl_xor(maximum, 2, 4));
      maximum = fmaxf(maximum, __shfl_xor(maximum, 1, 4));
      const float previous = stats[row][0];
      maximum = fmaxf(maximum, previous);
      const float correction = expf(previous - maximum);
      float sum = 0;
#pragma unroll
      for (unsigned key = l; key < kKeys; key += 4) {
        const float e = expf(p[key][row] - maximum);
        p[key][row] = e;
        sum += e;
      }
      sum += __shfl_xor(sum, 2, 4);
      sum += __shfl_xor(sum, 1, 4);
      if (l == 0) {
        stats[row][0] = maximum;
        stats[row][1] = stats[row][1] * correction + sum;
        stats[row][2] = correction;
      }
    }
    __syncthreads();
#pragma unroll
    for (unsigned y = 0; y < 4; ++y) {
      const float correction = stats[tid / 8 + y * 32][2];
#pragma unroll
      for (unsigned x = 0; x < 9; ++x) accum[y][x] *= correction;
    }
#pragma unroll 4
    for (unsigned key = 0; key < kKeys; ++key) {
#pragma unroll
      for (unsigned y = 0; y < 4; ++y) {
        const float probability = p[key][tid / 8 + y * 32];
#pragma unroll
        for (unsigned x = 0; x < 9; ++x) {
          accum[y][x] =
              fmaf(values[key][tid % 8 + x * 8], probability, accum[y][x]);
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (unsigned y = 0; y < 4; ++y) {
    const unsigned row = tid / 8 + y * 32, query = first + row;
    if (query >= count) continue;
    const float denominator = stats[row][1];
#pragma unroll
    for (unsigned x = 0; x < 9; ++x) {
      output[std::size_t{query} * kOutStride + head * kHeadDim + tid % 8 +
             x * 8] = Bf16(accum[y][x] / denominator);
    }
  }
}

// Step 22: 64x64 online-softmax flash attention on the gfx1151 WMMA BF16 engine
// (4 waves / 128 threads, 28.25 KiB LDS -> 2 WGs/CU). Each wave hoists its 16 Q
// rows into registers once; K and V share a 16-byte-aligned LDS union loaded
// with 128-bit uint4 vectors; softmax uses base-2 hardware exp2f (v_exp_f32).
template <unsigned kOutStride = kHidden>
__global__ __launch_bounds__(128) void FusedAttentionHy4Wmma(
    const Bf16* q, const Bf16* k, const Bf16* v, Bf16* output, unsigned count) {
  constexpr unsigned kQueries = 64, kKeys = 64, kHeadPad = 5 * 16,
                     kKeyStride = 72, kHeadStride = 88;
  union alignas(16) PLds {
    float f32[kQueries][kKeys + 1];    // 64 * 65 * 4 = 16,640 B
    Bf16 bf16[kQueries][kKeyStride];   // 64 * 72 * 2 =  9,216 B (16B-aligned)
  };
  union alignas(16) KvLds {
    Bf16 k[kKeys][kHeadStride];        // 64 * 88 * 2 = 11,264 B (16B-aligned)
    Bf16 v_t[kHeadPad][kKeyStride];    // 80 * 72 * 2 = 11,520 B (16B-aligned)
  };
  __shared__ PLds p_lds;
  __shared__ KvLds kv_lds;
  __shared__ float stats[kQueries][3]; // 64 * 3 * 4 = 768 B (total 28,928 B)
  const unsigned tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
  const unsigned first = blockIdx.x * kQueries, head = blockIdx.y;
  const unsigned q_base = wave * 16;
  const std::size_t offset = std::size_t{head} * count * kHeadDim;
  q += offset;
  k += offset;
  v += offset;
  if (tid < kQueries) {
    stats[tid][0] = -INFINITY;
    stats[tid][1] = 0.0F;
  }
  Fragment q_reg[5];
  {
    const unsigned qr = first + q_base + lane % 16;
#pragma unroll
    for (unsigned db = 0; db < 5; ++db) {
      q_reg[db] = qr < count
                      ? LoadRow(q + std::size_t{qr} * kHeadDim, db * 16)
                      : Fragment{};
    }
  }
  Accumulator acc[5]{};
  // Pre-multiply scale by log2(e) so softmax uses single-cycle hardware exp2f.
  const float scale_log2 =
      rsqrtf(static_cast<float>(kHeadDim)) * 1.4426950408889634F;
  for (unsigned base = 0; base < count; base += kKeys) {
    // 1) Load 64x72 K tile with coalesced 128-bit uint4 vectors + zero pad.
    {
      constexpr unsigned kVecs = kKeys * (kHeadDim / 8);  // 576
      for (unsigned idx = tid; idx < kVecs; idx += 128u) {
        const unsigned key = idx / (kHeadDim / 8);
        const unsigned seg = idx % (kHeadDim / 8);
        auto* dst = reinterpret_cast<uint4*>(&kv_lds.k[key][seg * 8]);
        const unsigned gr = base + key;
        if (gr < count) {
          *dst = *reinterpret_cast<const uint4*>(
              k + std::size_t{gr} * kHeadDim + seg * 8);
        } else {
          *dst = uint4{0, 0, 0, 0};
        }
      }
      {
        const unsigned key = tid >> 1, seg = kHeadDim / 8 + (tid & 1u);
        *reinterpret_cast<uint4*>(&kv_lds.k[key][seg * 8]) = uint4{0, 0, 0, 0};
      }
    }
    __syncthreads();
    // 2) Q×K (64x64) via WMMA from hoisted Q registers and LDS K.
#pragma unroll 1
    for (unsigned kb = 0; kb < 4; ++kb) {
      Accumulator dot{};
      const unsigned key = kb * 16 + lane % 16;
#pragma unroll
      for (unsigned db = 0; db < 5; ++db) {
        const Fragment b = LoadShared16(&kv_lds.k[key][db * 16]);
        dot = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(q_reg[db], b, dot);
      }
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        const unsigned row = q_base + 2 * i + lane / 16;
        p_lds.f32[row][key] =
            base + key < count ? dot[i] * scale_log2 : -INFINITY;
      }
    }
    __syncthreads();
    // 3) Load transposed V into kv_lds.v_t via 128-bit uint4 global loads.
    {
      constexpr unsigned kVVecs = kKeys * (kHeadDim / 8);  // 576
      for (unsigned idx = tid; idx < kVVecs; idx += 128u) {
        const unsigned key = idx / (kHeadDim / 8);
        const unsigned seg = idx % (kHeadDim / 8);
        const unsigned gr = base + key;
        union {
          uint4 u;
          Bf16 b[8];
        } tmp;
        if (gr < count) {
          tmp.u = *reinterpret_cast<const uint4*>(
              v + std::size_t{gr} * kHeadDim + seg * 8);
        } else {
          tmp.u = uint4{0, 0, 0, 0};
        }
        const unsigned d0 = seg * 8;
#pragma unroll
        for (unsigned u = 0; u < 8; ++u) {
          kv_lds.v_t[d0 + u][key] = tmp.b[u];
        }
      }
      for (unsigned idx = tid; idx < 8u * kKeys; idx += 128u) {
        kv_lds.v_t[kHeadDim + (idx >> 6)][idx & 63u] = Bf16(0.0F);
      }
    }
    // 4) Online softmax (2 threads/row, 32 keys/thread, hardware exp2f).
    // Fully unroll prob_reg indexing so it stays 100% in VGPRs (SCR=0).
    const unsigned srow = tid >> 1, l = tid & 1u;
    float maximum = -INFINITY;
#pragma unroll
    for (unsigned j = 0; j < 32; ++j) {
      maximum = fmaxf(maximum, p_lds.f32[srow][l + j * 2]);
    }
    maximum = fmaxf(maximum, __shfl_xor(maximum, 1, 2));
    const float previous = stats[srow][0];
    maximum = fmaxf(maximum, previous);
    const float correction = exp2f(previous - maximum);
    float sum = 0.0F;
    Bf16 prob_reg[32];
#pragma unroll
    for (unsigned j = 0; j < 32; ++j) {
      const float e = exp2f(p_lds.f32[srow][l + j * 2] - maximum);
      prob_reg[j] = Bf16(e);
      sum += e;
    }
    sum += __shfl_xor(sum, 1, 2);
    if (l == 0) {
      stats[srow][0] = maximum;
      stats[srow][1] = stats[srow][1] * correction + sum;
      stats[srow][2] = correction;
    }
    __syncthreads();
#pragma unroll
    for (unsigned j = 0; j < 32; ++j) {
      p_lds.bf16[srow][l + j * 2] = prob_reg[j];
    }
    __syncthreads();
    // 5) Rescale accumulators and compute P×V (64x64x72) on WMMA engine.
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      const float corr = stats[q_base + 2 * i + lane / 16][2];
#pragma unroll
      for (unsigned db = 0; db < 5; ++db) {
        acc[db][i] *= corr;
      }
    }
#pragma unroll 1
    for (unsigned kb = 0; kb < 4; ++kb) {
      const unsigned k_off = kb * 16;
      const Fragment a = LoadShared16(&p_lds.bf16[q_base + lane % 16][k_off]);
#pragma unroll
      for (unsigned db = 0; db < 5; ++db) {
        const Fragment b =
            LoadShared16(&kv_lds.v_t[db * 16 + lane % 16][k_off]);
        acc[db] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc[db]);
      }
    }
    __syncthreads();
  }
  const unsigned col_in_tile = lane % 16;
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    const unsigned row = q_base + 2 * i + lane / 16;
    const unsigned query = first + row;
    if (query >= count) continue;
    const float inv_denom = 1.0F / stats[row][1];
#pragma unroll
    for (unsigned db = 0; db < 5; ++db) {
      const unsigned d = db * 16 + col_in_tile;
      if (d < kHeadDim) {
        output[std::size_t{query} * kOutStride + head * kHeadDim + d] =
            Bf16(acc[db][i] * inv_denom);
      }
    }
  }
}

// Step 23 geometry: 256 Q rows per workgroup (16 waves of 16 rows each). One
// 512-thread workgroup per CU re-reads each K/V tile for a quarter of the
// queries, which halves both the global K/V traffic and the number of tile
// barriers per query versus 128 rows, and it measured fastest on gfx1151.
constexpr unsigned kV3Queries = 256;
constexpr unsigned kV3Threads = 512;

// Step 23: 256x64 in-register Wave32 online-softmax flash attention on the
// gfx1151 WMMA BF16 engine (16 waves / 512 threads, 35,072 B LDS -> 1 WG/CU).
// Compared with the 64x64 V2 kernel: 16 waves amortise the two per-tile
// barriers over four times as many Q rows, the QK scores never leave VGPRs (V2
// round-trips 16 KiB of p_lds.f32 per K tile), the softmax reduces 16 lanes per
// row with 4 butterfly shuffles per tile instead of 32 serial exp2f + 32 Bf16
// casts per row with 2 lanes, and the probabilities are transposed through a
// wave-private sP[wave][16][24] tile so P×V needs no __syncthreads() at all.
template <unsigned kOutStride = kHidden>
__global__ __launch_bounds__(kV3Threads) void FusedAttentionHy4WmmaV3(
    const Bf16* q, const Bf16* k, const Bf16* v, Bf16* output, unsigned count) {
  constexpr unsigned kQueries = kV3Queries, kKeys = 64, kHeadPad = 5 * 16,
                     kKeyStride = 88, kVtStride = 72, kPStride = 24,
                     kSegs = kHeadDim / 8,  // 9
                     kWaves = kQueries / 16;
  __shared__ alignas(16) Bf16 sK[kKeys][kKeyStride];     // 64*88*2 = 11,264
  __shared__ alignas(16) Bf16 sVt[kHeadPad][kVtStride];  // 80*72*2 = 11,520
  __shared__ alignas(16) Bf16 sP[kWaves][16][kPStride];  // 16*16*24*2=12,288
  const unsigned tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
  const unsigned first = blockIdx.x * kQueries, head = blockIdx.y;
  const unsigned q_base = wave * 16;
  const std::size_t offset = std::size_t{head} * count * kHeadDim;
  q += offset;
  k += offset;
  v += offset;
  // Zero the WMMA padding once: sK columns 72..79, sVt rows 72..79.
  if (tid < kKeys) {
    *reinterpret_cast<uint4*>(&sK[tid][kHeadDim]) = uint4{0, 0, 0, 0};
  }
  if (tid < 64u) {
    *reinterpret_cast<uint4*>(&sVt[kHeadDim + (tid >> 3)][(tid & 7u) * 8]) =
        uint4{0, 0, 0, 0};
  }
  Fragment q_reg[5];
  {
    const unsigned qr = first + q_base + lane % 16;
#pragma unroll
    for (unsigned db = 0; db < 5; ++db) {
      q_reg[db] = qr < count ? LoadRow(q + std::size_t{qr} * kHeadDim, db * 16)
                             : Fragment{};
    }
  }
  Accumulator acc[5]{};
  float m_prev[8], l_prev[8];
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    m_prev[i] = -INFINITY;
    l_prev[i] = 0.0F;
  }
  // Pre-multiply the scale by log2(e) so the softmax uses hardware exp2f.
  const float scale_log2 =
      rsqrtf(static_cast<float>(kHeadDim)) * 1.4426950408889634F;
  const unsigned col_in_tile = lane % 16;
  for (unsigned base = 0; base < count; base += kKeys) {
    // 1) Co-load the 64x72 K tile and the transposed 72x64 V tile with
    //    coalesced 128-bit uint4 global loads (1..2 vectors per thread).
    {
      constexpr unsigned kVecs = kKeys * kSegs;  // 576
      constexpr unsigned kPasses = (kVecs + kV3Threads - 1) / kV3Threads;
#pragma unroll
      for (unsigned pass = 0; pass < kPasses; ++pass) {
        const unsigned idx = tid + pass * kV3Threads;
        if (idx >= kVecs) continue;
        const unsigned key = idx / kSegs, seg = idx % kSegs;
        const unsigned gr = base + key;
        if (gr < count) {
          *reinterpret_cast<uint4*>(&sK[key][seg * 8]) =
              *reinterpret_cast<const uint4*>(k +
                                              std::size_t{gr} * kHeadDim +
                                              seg * 8);
        } else {
          *reinterpret_cast<uint4*>(&sK[key][seg * 8]) = uint4{0, 0, 0, 0};
        }
        union {
          uint4 u;
          Bf16 b[8];
        } tmp;
        if (gr < count) {
          tmp.u = *reinterpret_cast<const uint4*>(
              v + std::size_t{gr} * kHeadDim + seg * 8);
        } else {
          tmp.u = uint4{0, 0, 0, 0};
        }
        const unsigned d0 = seg * 8;
#pragma unroll
        for (unsigned u = 0; u < 8; ++u) {
          sVt[d0 + u][key] = tmp.b[u];
        }
      }
    }
    __syncthreads();
    // 2) Q×K^T for all four 16-key blocks straight into VGPRs (32 floats).
    //    Lanes 0..15 carry the even rows of this wave and lanes 16..31 the odd
    //    ones, so a width-16 butterfly covers all 64 keys of a row.
    Accumulator dot[4];
#pragma unroll
    for (unsigned kb = 0; kb < 4; ++kb) {
      const unsigned key = kb * 16 + col_in_tile;
      Accumulator d{};
#pragma unroll
      for (unsigned db = 0; db < 5; ++db) {
        d = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            q_reg[db], LoadShared16(&sK[key][db * 16]), d);
      }
      // Out-of-range tail keys read zero padding; a single fma bias of -inf
      // masks them and applies the scale in the same instruction.
      const float bias = base + key < count ? 0.0F : -INFINITY;
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        dot[kb][i] = fmaf(d[i], scale_log2, bias);
      }
    }
    // 3) One row-max butterfly per K tile (4 shuffles per row instead of 32),
    //    then rescale the accumulators and the per-lane partial denominators.
    float maximum[8];
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      float m =
          fmaxf(fmaxf(dot[0][i], dot[1][i]), fmaxf(dot[2][i], dot[3][i]));
      m = fmaxf(m, __shfl_xor(m, 8, 16));
      m = fmaxf(m, __shfl_xor(m, 4, 16));
      m = fmaxf(m, __shfl_xor(m, 2, 16));
      m = fmaxf(m, __shfl_xor(m, 1, 16));
      const float mn = fmaxf(m_prev[i], m);
      const float correction = Exp2Fast(m_prev[i] - mn);
      maximum[i] = mn;
      m_prev[i] = mn;
      l_prev[i] *= correction;
#pragma unroll
      for (unsigned db = 0; db < 5; ++db) {
        acc[db][i] *= correction;
      }
    }
    // 4) P×V (16x64x72 per wave) through the wave-private sP tile. The
    //    denominator is only reduced once after the whole loop: every tile
    //    rescales the per-lane partial sums by the same per-row factor, so
    //    their cross-lane sum is exact in the final scale.
#pragma unroll
    for (unsigned kb = 0; kb < 4; ++kb) {
#pragma unroll
      for (unsigned i = 0; i < 8; i += 2) {
        const float e0 = Exp2Fast(dot[kb][i] - maximum[i]);
        const float e1 = Exp2Fast(dot[kb][i + 1] - maximum[i + 1]);
        l_prev[i] += e0;
        l_prev[i + 1] += e1;
        const unsigned int packed = PackBf16Pair(e0, e1);
        *reinterpret_cast<unsigned short*>(&sP[wave][2u * i + (lane >> 4)]
                                          [col_in_tile]) =
            static_cast<unsigned short>(packed);
        *reinterpret_cast<unsigned short*>(&sP[wave][2u * (i + 1) + (lane >> 4)]
                                          [col_in_tile]) =
            static_cast<unsigned short>(packed >> 16);
      }
      // A wave barrier is enough here: sP is replicated per wave and a Wave32
      // front sees its own LDS writes after s_waitcnt lgkmcnt(0), so this never
      // needs a __syncthreads().
      __builtin_amdgcn_wave_barrier();
      const Fragment a = LoadShared16(&sP[wave][lane % 16][0]);
#pragma unroll
      for (unsigned db = 0; db < 5; ++db) {
        const Fragment b = LoadShared16(&sVt[db * 16 + lane % 16][kb * 16]);
        acc[db] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc[db]);
      }
    }
    // 5) Barrier #2: nobody may overwrite sK/sVt before all 16 waves are done.
    __syncthreads();
  }
  // Reduce the per-lane partial denominators once, then write the output.
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    float s = l_prev[i];
    s += __shfl_xor(s, 8, 16);
    s += __shfl_xor(s, 4, 16);
    s += __shfl_xor(s, 2, 16);
    s += __shfl_xor(s, 1, 16);
    l_prev[i] = s;
  }
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    const unsigned query = first + q_base + 2 * i + (lane >> 4);
    if (query >= count) continue;
    const float inv_denom = 1.0F / l_prev[i];
#pragma unroll
    for (unsigned db = 0; db < 5; ++db) {
      const unsigned d = db * 16 + col_in_tile;
      if (d < kHeadDim) {
        output[std::size_t{query} * kOutStride + head * kHeadDim + d] =
            Bf16(acc[db][i] * inv_denom);
      }
    }
  }
}

// Step 26: the V3 4-step 16-lane row-max butterfly as gfx1151 DPP row_xor
// (0x161/0x162/0x164/0x168 = xor 1/2/4/8): one single-issue VALU op per step
// with no LDS, no SGPR/scratch use. Every other target keeps the equivalent
// width-16 shuffle.
__device__ __forceinline__ float RowMaxXor1(float m) {
#if defined(__gfx1151__)
  return __builtin_amdgcn_update_dpp(0.0F, m, 0x161, 0xF, 0xF, false);
#else
  return __shfl_xor(m, 1, 16);
#endif
}

__device__ __forceinline__ float RowMaxXor2(float m) {
#if defined(__gfx1151__)
  return __builtin_amdgcn_update_dpp(0.0F, m, 0x162, 0xF, 0xF, false);
#else
  return __shfl_xor(m, 2, 16);
#endif
}

__device__ __forceinline__ float RowMaxXor4(float m) {
#if defined(__gfx1151__)
  return __builtin_amdgcn_update_dpp(0.0F, m, 0x164, 0xF, 0xF, false);
#else
  return __shfl_xor(m, 4, 16);
#endif
}

__device__ __forceinline__ float RowMaxXor8(float m) {
#if defined(__gfx1151__)
  return __builtin_amdgcn_update_dpp(0.0F, m, 0x168, 0xF, 0xF, false);
#else
  return __shfl_xor(m, 8, 16);
#endif
}

// Step 26: V4 is V3 with three changes: the DPP row-max above, an
// interior/tail K-tile split (an interior tile carries no `gr < count` load
// predicate and no -inf bias fma), and the wave-uniform accumulator-rescale
// skip. Same-build ABBA on gfx1151 at 2048x2048 attention time, 7 rounds each,
// V4 minus the shared tile split: 256 rows/16 waves 3.3%, 128 rows/8 waves
// 5.1%, 192 rows/12 waves 7.2%, 320 rows/20 waves 7.4-7.7% (both head counts).
// The shipped geometry is therefore 320 rows (20 waves / 640 threads /
// 38,400 B LDS, 224 VGPRs, SCR=0): one workgroup re-reads each K/V tile a fifth
// as often as the 128-row tile, which is what the 2048x2048 weights want.
// Output is bit-identical to V3 on 1024x1024, 992x992 (partial tail) and
// 2048x2048.
constexpr unsigned kV4Queries = 320;
constexpr unsigned kV4Threads = (kV4Queries / 16) * 32;

template <unsigned kOutStride = kHidden, unsigned kQueries = kV4Queries>
__global__ __launch_bounds__((kQueries / 16) * 32) void FusedAttentionHy4WmmaV4(
    const Bf16* q, const Bf16* k, const Bf16* v, Bf16* output, unsigned count) {
  constexpr unsigned kKeys = 64, kHeadPad = 5 * 16, kKeyStride = 88,
                     kVtStride = 72, kPStride = 24,
                     kSegs = kHeadDim / 8,  // 9
                     kWaves = kQueries / 16, kThreads = kWaves * 32;
  __shared__ alignas(16) Bf16 sK[kKeys][kKeyStride];
  __shared__ alignas(16) Bf16 sVt[kHeadPad][kVtStride];
  __shared__ alignas(16) Bf16 sP[kWaves][16][kPStride];
  const unsigned tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
  const unsigned first = blockIdx.x * kQueries, head = blockIdx.y;
  const unsigned q_base = wave * 16;
  const std::size_t offset = std::size_t{head} * count * kHeadDim;
  q += offset;
  k += offset;
  v += offset;
  // Zero the WMMA padding once: sK columns 72..79, sVt rows 72..79.
  if (tid < kKeys) {
    *reinterpret_cast<uint4*>(&sK[tid][kHeadDim]) = uint4{0, 0, 0, 0};
  }
  if (tid < 64u) {
    *reinterpret_cast<uint4*>(&sVt[kHeadDim + (tid >> 3)][(tid & 7u) * 8]) =
        uint4{0, 0, 0, 0};
  }
  Fragment q_reg[5];
  {
    const unsigned qr = first + q_base + lane % 16;
#pragma unroll
    for (unsigned db = 0; db < 5; ++db) {
      q_reg[db] = qr < count ? LoadRow(q + std::size_t{qr} * kHeadDim, db * 16)
                             : Fragment{};
    }
  }
  Accumulator acc[5]{};
  float m_prev[8], l_prev[8];
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    m_prev[i] = -INFINITY;
    l_prev[i] = 0.0F;
  }
  const float scale_log2 =
      rsqrtf(static_cast<float>(kHeadDim)) * 1.4426950408889634F;
  const unsigned col_in_tile = lane % 16;
  for (unsigned base = 0; base < count; base += kKeys) {
    // An interior tile has all 64 keys inside `count`, so it needs neither the
    // load predicate nor the -inf key mask; only the last tile can be partial.
    const bool tail = base + kKeys > count;
    {
      constexpr unsigned kVecs = kKeys * kSegs;  // 576
      constexpr unsigned kPasses = (kVecs + kThreads - 1) / kThreads;
      union {
        uint4 u;
        Bf16 b[8];
      } tmp;
#pragma unroll
      for (unsigned pass = 0; pass < kPasses; ++pass) {
        const unsigned idx = tid + pass * kThreads;
        if (idx >= kVecs) continue;
        const unsigned key = idx / kSegs, seg = idx % kSegs;
        const unsigned gr = base + key;
        const std::size_t from = std::size_t{gr} * kHeadDim + seg * 8;
        // An interior tile has every key in range: no load predicate at all.
        if (!tail || gr < count) {
          *reinterpret_cast<uint4*>(&sK[key][seg * 8]) =
              *reinterpret_cast<const uint4*>(k + from);
          tmp.u = *reinterpret_cast<const uint4*>(v + from);
        } else {
          *reinterpret_cast<uint4*>(&sK[key][seg * 8]) = uint4{0, 0, 0, 0};
          tmp.u = uint4{0, 0, 0, 0};
        }
        const unsigned d0 = seg * 8;
#pragma unroll
        for (unsigned u = 0; u < 8; ++u) {
          sVt[d0 + u][key] = tmp.b[u];
        }
      }
    }
    __syncthreads();
    // 2) Q×K^T for all four 16-key blocks straight into VGPRs (32 floats).
    Accumulator dot[4];
#pragma unroll
    for (unsigned kb = 0; kb < 4; ++kb) {
      const unsigned key = kb * 16 + col_in_tile;
      Accumulator d{};
#pragma unroll
      for (unsigned db = 0; db < 5; ++db) {
        d = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            q_reg[db], LoadShared16(&sK[key][db * 16]), d);
      }
      if (tail) {
        const float bias = base + key < count ? 0.0F : -INFINITY;
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
          dot[kb][i] = fmaf(d[i], scale_log2, bias);
        }
      } else {
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
          // Materialized so -ffast-math cannot contract the scale into the
          // `dot - m_prev` of the softmax: that keeps the interior tile
          // bit-identical to V3's fmaf(dot, scale, 0).
          dot[kb][i] = MaterializeFp32(d[i] * scale_log2);
        }
      }
    }
    // 3) One row-max butterfly per K tile, then the rescale. The running
    //    maximum only grows, so a tile that raises no row's maximum would
    //    rescale every accumulator by exactly 1.0: the 40 accumulator
    //    multiplies are skipped wave-uniformly (~75-85% of tiles after the
    //    first few), which is exact. The `m_prev`/`l_prev` update stays
    //    unconditional on purpose: LLVM contracts `l_prev * correction` with
    //    the `l_prev += e0` of the P×V step, so keeping that multiply in the
    //    same shape as V3 is what makes V4 bit-identical to V3.
    float m_tile[8];
    bool grow = false;
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      float m =
          fmaxf(fmaxf(dot[0][i], dot[1][i]), fmaxf(dot[2][i], dot[3][i]));
      m = fmaxf(m, RowMaxXor8(m));
      m = fmaxf(m, RowMaxXor4(m));
      m = fmaxf(m, RowMaxXor2(m));
      m = fmaxf(m, RowMaxXor1(m));
      m_tile[i] = m;
      if (m > m_prev[i]) grow = true;
    }
    const bool rescale = __any(grow);
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      const float mn = fmaxf(m_prev[i], m_tile[i]);
      const float correction = Exp2Fast(m_prev[i] - mn);
      m_prev[i] = mn;
      l_prev[i] *= correction;
      if (rescale) {
#pragma unroll
        for (unsigned db = 0; db < 5; ++db) {
          acc[db][i] *= correction;
        }
      }
    }
    // 4) P×V (16x64x72 per wave) through the wave-private sP tile.
#pragma unroll
    for (unsigned kb = 0; kb < 4; ++kb) {
#pragma unroll
      for (unsigned i = 0; i < 8; i += 2) {
        const float e0 = Exp2Fast(dot[kb][i] - m_prev[i]);
        const float e1 = Exp2Fast(dot[kb][i + 1] - m_prev[i + 1]);
        l_prev[i] += e0;
        l_prev[i + 1] += e1;
        const unsigned int packed = PackBf16Pair(e0, e1);
        *reinterpret_cast<unsigned short*>(&sP[wave][2u * i + (lane >> 4)]
                                          [col_in_tile]) =
            static_cast<unsigned short>(packed);
        *reinterpret_cast<unsigned short*>(&sP[wave][2u * (i + 1) + (lane >> 4)]
                                          [col_in_tile]) =
            static_cast<unsigned short>(packed >> 16);
      }
      __builtin_amdgcn_wave_barrier();
      const Fragment a = LoadShared16(&sP[wave][lane % 16][0]);
#pragma unroll
      for (unsigned db = 0; db < 5; ++db) {
        const Fragment b = LoadShared16(&sVt[db * 16 + lane % 16][kb * 16]);
        acc[db] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc[db]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    float s = l_prev[i];
    s += __shfl_xor(s, 8, 16);
    s += __shfl_xor(s, 4, 16);
    s += __shfl_xor(s, 2, 16);
    s += __shfl_xor(s, 1, 16);
    l_prev[i] = s;
  }
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    const unsigned query = first + q_base + 2 * i + (lane >> 4);
    if (query >= count) continue;
    const float inv_denom = 1.0F / l_prev[i];
#pragma unroll
    for (unsigned db = 0; db < 5; ++db) {
      const unsigned d = db * 16 + col_in_tile;
      if (d < kHeadDim) {
        output[std::size_t{query} * kOutStride + head * kHeadDim + d] =
            Bf16(acc[db][i] * inv_denom);
      }
    }
  }
}

// Step 29 Track 4: V5 keeps V4's exact geometry (320 queries = 20 waves / 640
// threads, 64 keys), exact LDS footprint (38,144 B), and exact P×V arithmetic
// (bit-identical to V4 == V3 == scalar), while adding two measured zero-spill
// improvements:
//   1) 8-VGPR global K/V prefetch (`kp`/`vp` issued right after the tile
//      barrier for tile `base + 64` and committed at the top of the next
//      iteration), hiding LPDDR5X/L2 latency behind the ~1,500-cycle Q×K^T +
//      softmax + P×V tile compute;
//   2) `seg`-major staging (`key = tid % 64`, `seg = tid / 64`) so adjacent
//      lanes write consecutive columns of the same `sVt[d0 + u]` row instead of
//      hitting a 9-way LDS bank conflict on every `ds_store_b16`.
// Keeping the loop-bottom `__syncthreads()` unconditional preserves a single
// loop latch so LLVM allocates zero scratch (`PRIV=0, VSP=0, SSP=0`).
template <unsigned kOutStride = kHidden, unsigned kQueries = kV4Queries>
__global__ __launch_bounds__((kQueries / 16) * 32) void FusedAttentionHy4WmmaV5(
    const Bf16* q, const Bf16* k, const Bf16* v, Bf16* output, unsigned count) {
  constexpr unsigned kKeys = 64, kHeadPad = 5 * 16, kKeyStride = 88,
                     kVtStride = 72, kPStride = 24,
                     kSegs = kHeadDim / 8,  // 9
                     kVecs = kKeys * kSegs,  // 576
                     kWaves = kQueries / 16, kThreads = kWaves * 32;
  static_assert(kVecs <= kThreads, "one K/V vector per thread");
  __shared__ alignas(16) Bf16 sK[kKeys][kKeyStride];
  __shared__ alignas(16) Bf16 sVt[kHeadPad][kVtStride];
  __shared__ alignas(16) Bf16 sP[kWaves][16][kPStride];
  const unsigned tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
  const unsigned first = blockIdx.x * kQueries, head = blockIdx.y;
  const unsigned q_base = wave * 16;
  const std::size_t offset = std::size_t{head} * count * kHeadDim;
  q += offset;
  k += offset;
  v += offset;
  // Zero the WMMA padding once: sK columns 72..79, sVt rows 72..79.
  if (tid < kKeys) {
    *reinterpret_cast<uint4*>(&sK[tid][kHeadDim]) = uint4{0, 0, 0, 0};
  }
  if (tid < 64u) {
    *reinterpret_cast<uint4*>(&sVt[kHeadDim + (tid >> 3)][(tid & 7u) * 8]) =
        uint4{0, 0, 0, 0};
  }
  Fragment q_reg[5];
  {
    const unsigned qr = first + q_base + lane % 16;
#pragma unroll
    for (unsigned db = 0; db < 5; ++db) {
      q_reg[db] = qr < count ? LoadRow(q + std::size_t{qr} * kHeadDim, db * 16)
                             : Fragment{};
    }
  }
  Accumulator acc[5]{};
  float m_prev[8], l_prev[8];
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    m_prev[i] = -INFINITY;
    l_prev[i] = 0.0F;
  }
  const float scale_log2 =
      rsqrtf(static_cast<float>(kHeadDim)) * 1.4426950408889634F;
  const unsigned col_in_tile = lane % 16;
  // Prologue: prefetch tile 0 into 8 VGPRs (`kp`/`vp`).
  uint4 kp{0, 0, 0, 0}, vp{0, 0, 0, 0};
  if (tid < kVecs) {
    const unsigned key = tid % kKeys;
    const unsigned seg = tid / kKeys;
    if (key < count) {
      const std::size_t from = std::size_t{key} * kHeadDim + seg * 8u;
      kp = *reinterpret_cast<const uint4*>(k + from);
      vp = *reinterpret_cast<const uint4*>(v + from);
    }
  }
  for (unsigned base = 0; base < count; base += kKeys) {
    const bool tail = base + kKeys > count;
    // 1) Commit prefetched K/V tile into LDS (conflict-free `sVt` columns).
    if (tid < kVecs) {
      const unsigned key = tid % kKeys;
      const unsigned seg = tid / kKeys;
      const unsigned d0 = seg * 8u;
      *reinterpret_cast<uint4*>(&sK[key][d0]) = kp;
      *reinterpret_cast<unsigned short*>(&sVt[d0 + 0u][key]) =
          static_cast<unsigned short>(vp.x);
      *reinterpret_cast<unsigned short*>(&sVt[d0 + 1u][key]) =
          static_cast<unsigned short>(vp.x >> 16);
      *reinterpret_cast<unsigned short*>(&sVt[d0 + 2u][key]) =
          static_cast<unsigned short>(vp.y);
      *reinterpret_cast<unsigned short*>(&sVt[d0 + 3u][key]) =
          static_cast<unsigned short>(vp.y >> 16);
      *reinterpret_cast<unsigned short*>(&sVt[d0 + 4u][key]) =
          static_cast<unsigned short>(vp.z);
      *reinterpret_cast<unsigned short*>(&sVt[d0 + 5u][key]) =
          static_cast<unsigned short>(vp.z >> 16);
      *reinterpret_cast<unsigned short*>(&sVt[d0 + 6u][key]) =
          static_cast<unsigned short>(vp.w);
      *reinterpret_cast<unsigned short*>(&sVt[d0 + 7u][key]) =
          static_cast<unsigned short>(vp.w >> 16);
    }
    __syncthreads();
    // 2) Prefetch tile `base + kKeys` into `kp`/`vp` while Q×K^T + P×V run.
    if (tid < kVecs && base + kKeys < count) {
      const unsigned key = tid % kKeys;
      const unsigned seg = tid / kKeys;
      const unsigned gr = base + kKeys + key;
      if (base + 2u * kKeys <= count || gr < count) {
        const std::size_t from = std::size_t{gr} * kHeadDim + seg * 8u;
        kp = *reinterpret_cast<const uint4*>(k + from);
        vp = *reinterpret_cast<const uint4*>(v + from);
      } else {
        kp = uint4{0, 0, 0, 0};
        vp = uint4{0, 0, 0, 0};
      }
    }
    // 3) Q×K^T for all four 16-key blocks straight into VGPRs (32 floats).
    Accumulator dot[4];
#pragma unroll
    for (unsigned kb = 0; kb < 4; ++kb) {
      const unsigned key = kb * 16 + col_in_tile;
      Accumulator d{};
#pragma unroll
      for (unsigned db = 0; db < 5; ++db) {
        d = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            q_reg[db], LoadShared16(&sK[key][db * 16]), d);
      }
      if (tail) {
        const float bias = base + key < count ? 0.0F : -INFINITY;
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
          dot[kb][i] = fmaf(d[i], scale_log2, bias);
        }
      } else {
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
          dot[kb][i] = MaterializeFp32(d[i] * scale_log2);
        }
      }
    }
    // 4) One row-max butterfly per K tile, then wave-uniform rescale skip.
    float m_tile[8];
    bool grow = false;
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      float m =
          fmaxf(fmaxf(dot[0][i], dot[1][i]), fmaxf(dot[2][i], dot[3][i]));
      m = fmaxf(m, RowMaxXor8(m));
      m = fmaxf(m, RowMaxXor4(m));
      m = fmaxf(m, RowMaxXor2(m));
      m = fmaxf(m, RowMaxXor1(m));
      m_tile[i] = m;
      if (m > m_prev[i]) grow = true;
    }
    const bool rescale = __any(grow);
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      const float mn = fmaxf(m_prev[i], m_tile[i]);
      const float correction = Exp2Fast(m_prev[i] - mn);
      m_prev[i] = mn;
      l_prev[i] *= correction;
      if (rescale) {
#pragma unroll
        for (unsigned db = 0; db < 5; ++db) {
          acc[db][i] *= correction;
        }
      }
    }
    // 5) P×V (16x64x72 per wave) through the wave-private sP tile.
#pragma unroll
    for (unsigned kb = 0; kb < 4; ++kb) {
#pragma unroll
      for (unsigned i = 0; i < 8; i += 2) {
        const float e0 = Exp2Fast(dot[kb][i] - m_prev[i]);
        const float e1 = Exp2Fast(dot[kb][i + 1] - m_prev[i + 1]);
        l_prev[i] += e0;
        l_prev[i + 1] += e1;
        const unsigned int packed = PackBf16Pair(e0, e1);
        *reinterpret_cast<unsigned short*>(&sP[wave][2u * i + (lane >> 4)]
                                          [col_in_tile]) =
            static_cast<unsigned short>(packed);
        *reinterpret_cast<unsigned short*>(&sP[wave][2u * (i + 1) + (lane >> 4)]
                                          [col_in_tile]) =
            static_cast<unsigned short>(packed >> 16);
      }
      __builtin_amdgcn_wave_barrier();
      const Fragment a = LoadShared16(&sP[wave][lane % 16][0]);
#pragma unroll
      for (unsigned db = 0; db < 5; ++db) {
        const Fragment b = LoadShared16(&sVt[db * 16 + lane % 16][kb * 16]);
        acc[db] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc[db]);
      }
    }
    __syncthreads();
  }
  // Reduce the per-lane partial denominators once, then write the output.
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    float s = l_prev[i];
    s += __shfl_xor(s, 8, 16);
    s += __shfl_xor(s, 4, 16);
    s += __shfl_xor(s, 2, 16);
    s += __shfl_xor(s, 1, 16);
    l_prev[i] = s;
  }
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    const unsigned query = first + q_base + 2 * i + (lane >> 4);
    if (query >= count) continue;
    const float inv_denom = 1.0F / l_prev[i];
#pragma unroll
    for (unsigned db = 0; db < 5; ++db) {
      const unsigned d = db * 16 + col_in_tile;
      if (d < kHeadDim) {
        output[std::size_t{query} * kOutStride + head * kHeadDim + d] =
            Bf16(acc[db][i] * inv_denom);
      }
    }
  }
}

// Step 31 Track 2B: V6 keeps V5's exact geometry (320 queries = 20 waves /
// 640 threads, 64 keys), exact softmax/P×V arithmetic (bit-identical to V5),
// and 1 WG/CU occupancy (60,928 B LDS <= 64 KiB), while double-buffering the K
// and Vt LDS tiles so each K tile needs only one __syncthreads() instead of
// two, and replacing the 8 scalar ds_store_b16 sVt transpose writes with 4
// vectorized ds_write_b32 per lane pair.
//
// The `sVt` transpose pairs lane `lane` with `lane ^ 1` (always the same
// wave32 since kVecs = 576 is an exact multiple of 32). Even lanes own the
// even key and write rows d0+0..d0+3; odd lanes write rows d0+4..d0+7; both
// store 32-bit `[even key, odd key]` BF16 pairs at a 4-byte aligned key_pair.
__device__ __forceinline__ void CommitKvTileV6Hy4(
    Bf16 (&sK_buf)[64][88], Bf16 (&sVt_buf)[80][72], const uint4 kp,
    const uint4 vp, unsigned tid, unsigned lane) {
  constexpr unsigned kKeys = 64;
  const unsigned key = tid % kKeys;
  const unsigned seg = tid / kKeys;
  const unsigned d0 = seg * 8u;
  *reinterpret_cast<uint4*>(&sK_buf[key][d0]) = kp;
  const unsigned odd = lane & 1u;
  const unsigned key_pair = key & ~1u;
  const unsigned int send_a = odd ? vp.x : vp.z;
  const unsigned int send_b = odd ? vp.y : vp.w;
  const unsigned int recv_a = __shfl_xor(send_a, 1, 32);
  const unsigned int recv_b = __shfl_xor(send_b, 1, 32);
  if (odd == 0u) {
    const unsigned int p0 = (vp.x & 0xFFFFu) | ((recv_a & 0xFFFFu) << 16);
    const unsigned int p1 = (vp.x >> 16) | (recv_a & 0xFFFF0000u);
    const unsigned int p2 = (vp.y & 0xFFFFu) | ((recv_b & 0xFFFFu) << 16);
    const unsigned int p3 = (vp.y >> 16) | (recv_b & 0xFFFF0000u);
    *reinterpret_cast<unsigned int*>(&sVt_buf[d0 + 0u][key_pair]) = p0;
    *reinterpret_cast<unsigned int*>(&sVt_buf[d0 + 1u][key_pair]) = p1;
    *reinterpret_cast<unsigned int*>(&sVt_buf[d0 + 2u][key_pair]) = p2;
    *reinterpret_cast<unsigned int*>(&sVt_buf[d0 + 3u][key_pair]) = p3;
  } else {
    const unsigned int p4 = (recv_a & 0xFFFFu) | ((vp.z & 0xFFFFu) << 16);
    const unsigned int p5 = (recv_a >> 16) | (vp.z & 0xFFFF0000u);
    const unsigned int p6 = (recv_b & 0xFFFFu) | ((vp.w & 0xFFFFu) << 16);
    const unsigned int p7 = (recv_b >> 16) | (vp.w & 0xFFFF0000u);
    *reinterpret_cast<unsigned int*>(&sVt_buf[d0 + 4u][key_pair]) = p4;
    *reinterpret_cast<unsigned int*>(&sVt_buf[d0 + 5u][key_pair]) = p5;
    *reinterpret_cast<unsigned int*>(&sVt_buf[d0 + 6u][key_pair]) = p6;
    *reinterpret_cast<unsigned int*>(&sVt_buf[d0 + 7u][key_pair]) = p7;
  }
}

template <unsigned kOutStride = kHidden, unsigned kQueries = kV4Queries>
__global__ __launch_bounds__((kQueries / 16) * 32) void FusedAttentionHy4WmmaV6(
    const Bf16* q, const Bf16* k, const Bf16* v, Bf16* output, unsigned count) {
  constexpr unsigned kKeys = 64, kHeadPad = 5 * 16, kKeyStride = 88,
                     kVtStride = 72, kPStride = 24,
                     kSegs = kHeadDim / 8,  // 9
                     kVecs = kKeys * kSegs,  // 576
                     kWaves = kQueries / 16, kThreads = kWaves * 32;
  static_assert(kVecs <= kThreads, "one K/V vector per thread");
  // Keep V5's constant-base 38,144 B LDS layout (eliminating dynamic `buf`
  // VGPR address inflation that caused 141 VGPR spills on double-buffered LDS)
  // while replacing V5's 8 scalar ds_store_b16 sVt transpose writes with 4
  // vectorized ds_write_b32 via lane^1 shuffle.
  __shared__ alignas(16) Bf16 sK[kKeys][kKeyStride];
  __shared__ alignas(16) Bf16 sVt[kHeadPad][kVtStride];
  __shared__ alignas(16) Bf16 sP[kWaves][16][kPStride];
  const unsigned tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
  const unsigned first = blockIdx.x * kQueries, head = blockIdx.y;
  const unsigned q_base = wave * 16;
  const std::size_t offset = std::size_t{head} * count * kHeadDim;
  q += offset;
  k += offset;
  v += offset;
  // Zero the WMMA padding once: sK columns 72..79, sVt rows 72..79.
  if (tid < kKeys) {
    *reinterpret_cast<uint4*>(&sK[tid][kHeadDim]) = uint4{0, 0, 0, 0};
  }
  if (tid < 64u) {
    *reinterpret_cast<uint4*>(&sVt[kHeadDim + (tid >> 3)][(tid & 7u) * 8]) =
        uint4{0, 0, 0, 0};
  }
  Fragment q_reg[5];
  {
    const unsigned qr = first + q_base + lane % 16;
#pragma unroll
    for (unsigned db = 0; db < 5; ++db) {
      q_reg[db] = qr < count ? LoadRow(q + std::size_t{qr} * kHeadDim, db * 16)
                             : Fragment{};
    }
  }
  Accumulator acc[5]{};
  float m_prev[8], l_prev[8];
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    m_prev[i] = -INFINITY;
    l_prev[i] = 0.0F;
  }
  const float scale_log2 =
      rsqrtf(static_cast<float>(kHeadDim)) * 1.4426950408889634F;
  const unsigned col_in_tile = lane % 16;
  // Prologue: prefetch tile 0 into 8 VGPRs (`kp`/`vp`).
  uint4 kp{0, 0, 0, 0}, vp{0, 0, 0, 0};
  if (tid < kVecs) {
    const unsigned key = tid % kKeys;
    const unsigned seg = tid / kKeys;
    if (key < count) {
      const std::size_t from = std::size_t{key} * kHeadDim + seg * 8u;
      kp = *reinterpret_cast<const uint4*>(k + from);
      vp = *reinterpret_cast<const uint4*>(v + from);
    }
  }
  for (unsigned base = 0; base < count; base += kKeys) {
    const bool tail = base + kKeys > count;
    // 1) Commit prefetched K/V tile into LDS via vectorized ds_write_b32 sVt.
    if (tid < kVecs) {
      CommitKvTileV6Hy4(sK, sVt, kp, vp, tid, lane);
    }
    __syncthreads();
    // 2) Prefetch tile `base + kKeys` into `kp`/`vp` while Q×K^T + P×V run.
    if (tid < kVecs && base + kKeys < count) {
      const unsigned key = tid % kKeys;
      const unsigned seg = tid / kKeys;
      const unsigned gr = base + kKeys + key;
      if (base + 2u * kKeys <= count || gr < count) {
        const std::size_t from = std::size_t{gr} * kHeadDim + seg * 8u;
        kp = *reinterpret_cast<const uint4*>(k + from);
        vp = *reinterpret_cast<const uint4*>(v + from);
      } else {
        kp = uint4{0, 0, 0, 0};
        vp = uint4{0, 0, 0, 0};
      }
    }
    // 3) Q×K^T for all four 16-key blocks straight into VGPRs (32 floats).
    Accumulator dot[4];
#pragma unroll
    for (unsigned kb = 0; kb < 4; ++kb) {
      const unsigned key = kb * 16 + col_in_tile;
      Accumulator d{};
#pragma unroll
      for (unsigned db = 0; db < 5; ++db) {
        d = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            q_reg[db], LoadShared16(&sK[key][db * 16]), d);
      }
      if (tail) {
        const float bias = base + key < count ? 0.0F : -INFINITY;
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
          dot[kb][i] = fmaf(d[i], scale_log2, bias);
        }
      } else {
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
          dot[kb][i] = MaterializeFp32(d[i] * scale_log2);
        }
      }
    }
    // 4) One row-max butterfly per K tile, then wave-uniform rescale skip.
    float m_tile[8];
    bool grow = false;
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      float m =
          fmaxf(fmaxf(dot[0][i], dot[1][i]), fmaxf(dot[2][i], dot[3][i]));
      m = fmaxf(m, RowMaxXor8(m));
      m = fmaxf(m, RowMaxXor4(m));
      m = fmaxf(m, RowMaxXor2(m));
      m = fmaxf(m, RowMaxXor1(m));
      m_tile[i] = m;
      if (m > m_prev[i]) grow = true;
    }
    const bool rescale = __any(grow);
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      const float mn = fmaxf(m_prev[i], m_tile[i]);
      const float correction = Exp2Fast(m_prev[i] - mn);
      m_prev[i] = mn;
      l_prev[i] *= correction;
      if (rescale) {
#pragma unroll
        for (unsigned db = 0; db < 5; ++db) {
          acc[db][i] *= correction;
        }
      }
    }
    // 5) P×V (16x64x72 per wave) through the wave-private sP tile.
#pragma unroll
    for (unsigned kb = 0; kb < 4; ++kb) {
#pragma unroll
      for (unsigned i = 0; i < 8; i += 2) {
        const float e0 = Exp2Fast(dot[kb][i] - m_prev[i]);
        const float e1 = Exp2Fast(dot[kb][i + 1] - m_prev[i + 1]);
        l_prev[i] += e0;
        l_prev[i + 1] += e1;
        const unsigned int packed = PackBf16Pair(e0, e1);
        *reinterpret_cast<unsigned short*>(&sP[wave][2u * i + (lane >> 4)]
                                          [col_in_tile]) =
            static_cast<unsigned short>(packed);
        *reinterpret_cast<unsigned short*>(&sP[wave][2u * (i + 1) + (lane >> 4)]
                                          [col_in_tile]) =
            static_cast<unsigned short>(packed >> 16);
      }
      __builtin_amdgcn_wave_barrier();
      const Fragment a = LoadShared16(&sP[wave][lane % 16][0]);
#pragma unroll
      for (unsigned db = 0; db < 5; ++db) {
        const Fragment b = LoadShared16(&sVt[db * 16 + lane % 16][kb * 16]);
        acc[db] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc[db]);
      }
    }
    __syncthreads();
  }
  // Reduce the per-lane partial denominators once, then write the output.
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    float s = l_prev[i];
    s += __shfl_xor(s, 8, 16);
    s += __shfl_xor(s, 4, 16);
    s += __shfl_xor(s, 2, 16);
    s += __shfl_xor(s, 1, 16);
    l_prev[i] = s;
  }
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    const unsigned query = first + q_base + 2 * i + (lane >> 4);
    if (query >= count) continue;
    const float inv_denom = 1.0F / l_prev[i];
#pragma unroll
    for (unsigned db = 0; db < 5; ++db) {
      const unsigned d = db * 16 + col_in_tile;
      if (d < kHeadDim) {
        output[std::size_t{query} * kOutStride + head * kHeadDim + d] =
            Bf16(acc[db][i] * inv_denom);
      }
    }
  }
}

__global__ void BiasResidualHy4(float* hidden, const float* projection,
                                const float* bias, std::uint64_t size,
                                unsigned width) {
  const std::uint64_t i =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < size) {
    hidden[i] = hidden[i] + projection[i] + bias[i % width];
  }
}

__global__ void ActivateHy4(const float* input, const float* bias, Bf16* output,
                            std::uint64_t size, unsigned width,
                            bool approximate) {
  const std::uint64_t i =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= size) return;
  const float x = input[i] + bias[i % width];
  const float gelu = approximate
                         ? 0.5F * x *
                               (1.0F + tanhf(0.7978845608028654F *
                                             (x + 0.044715F * x * x * x)))
                         : 0.5F * x * (1.0F + erff(x * 0.7071067811865475F));
  output[i] = Bf16(gelu);
}

__global__ void Merge2x2RmsNormHy4(const float* input, const float* weight,
                                    Bf16* output, unsigned pw, unsigned ow,
                                    float eps) {
  const unsigned patch = blockIdx.x;
  const float* row = input + static_cast<std::size_t>(patch) * kHidden;
  __shared__ float sum[kThreads];
  float ss = 0.0F;
  for (unsigned j = threadIdx.x; j < kHidden; j += kThreads) {
    const float v = row[j];
    ss += v * v;
  }
  sum[threadIdx.x] = ss;
  __syncthreads();
  for (unsigned stride = kThreads / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) sum[threadIdx.x] += sum[threadIdx.x + stride];
    __syncthreads();
  }
  const float scale = rsqrtf(sum[0] / kHidden + eps);
  const unsigned py = patch / pw;
  const unsigned px = patch % pw;
  const unsigned my = py / kMergeSize;
  const unsigned mx = px / kMergeSize;
  const unsigned ky = py % kMergeSize;
  const unsigned kx = px % kMergeSize;
  const std::size_t dst_base =
      (static_cast<std::size_t>(my) * ow + mx) * kMergeHidden +
      (ky * kMergeSize + kx) * kHidden;
  for (unsigned j = threadIdx.x; j < kHidden; j += kThreads) {
    output[dst_base + j] = Bf16(row[j] * scale * weight[j]);
  }
}

__global__ void AppendNewlineHy4(const float* merged_out, const float* bias,
                                  const float* newline, float* output,
                                  unsigned ow, unsigned oh, unsigned out_w) {
  const std::uint64_t total =
      static_cast<std::uint64_t>(oh) * (ow + 1) * out_w;
  const std::uint64_t i =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const std::uint64_t row = i / out_w;
  const unsigned d = static_cast<unsigned>(i % out_w);
  const unsigned y = static_cast<unsigned>(row / (ow + 1));
  const unsigned x = static_cast<unsigned>(row % (ow + 1));
  if (x == ow) {
    output[i] = newline[d];
  } else {
    output[i] =
        merged_out[(static_cast<std::size_t>(y) * ow + x) * out_w + d] + bias[d];
  }
}

std::array<float, 3> ReadTriplet(const core::GgufReader& reader,
                                 const char* key) {
  const auto* value = reader.FindMetadata(key);
  const auto* array =
      value ? std::get_if<std::vector<double>>(&value->value) : nullptr;
  if (!array || array->size() != 3) {
    throw std::invalid_argument(std::string("invalid Hy4 vision metadata: ") +
                                key);
  }
  return {static_cast<float>((*array)[0]), static_cast<float>((*array)[1]),
          static_cast<float>((*array)[2])};
}

}  // namespace

Hy4VisionEncoder::Embedding::~Embedding() {
  if (data_ != nullptr) (void)hipFree(data_);
}

struct Hy4VisionEncoder::Impl {
  std::unique_ptr<core::GgufReader> reader;
  std::uint32_t output_width{0};
  Hy4VisionConfig config{};
  float layer_norm_eps{1e-5F};
  bool pos_has_cls{false};
  std::string identity;
  std::once_flag identity_once;
  std::atomic<std::size_t> resident_bytes{0};
  std::unordered_map<std::string, Allocation> weights;
  // Persistent cached Encode() workspace, eliminating 6 hipMalloc/hipFree + 1
  // hipHostMalloc/hipHostFree syscalls and page-table flushes per image. Step
  // 24 raises the pooled ceiling from 8192 to 16384 patches (2048x2048) when
  // Step 24 is enabled; CachedBuffer::Ensure() still grows lazily, so a
  // 1024x1024 image never touches the larger buffers.
  static constexpr unsigned kWorkspacePoolMaxPatches = 8192u;
  static constexpr unsigned kWorkspacePool16kMaxPatches = 16384u;
  unsigned ws_max_patches{kWorkspacePoolMaxPatches};
  CachedBuffer ws_pixels;
  CachedBuffer ws_hidden;
  CachedBuffer ws_work;
  CachedBuffer ws_normalized;
  CachedBuffer ws_qkv;
  CachedBuffer ws_attention;
  std::unique_ptr<PinnedUpload> ws_upload;
  // Step 25 TP2: per-rank weight slices (8 heads of Q|K|V, the attn_out input
  // columns) plus the 2160/2144 ffn_up and ffn_down row slices. Built lazily
  // once per rank under encode_mu; the shared ffn_up rows are pointer-sliced
  // from `weights`, so only the four true slices are duplicated.
  std::unordered_map<std::string, Allocation> tp_weights;
  bool tp_weights_ready{false};
  std::uint32_t tp_rank{0};
  std::size_t tp_resident_bytes{0};
  CachedBuffer ws_tp_bf16;
  // Step 26: the INT8 exchange packet (1,232 B/patch, kTpInt8RowBytes) lives
  // on the default stream next to the other TP2 scratch.
  CachedBuffer ws_tp_int8;
  // Bound to the default stream (nullptr), unlike ws_upload, because every
  // TP2 collective and kernel runs there (communicator.hpp stream invariant).
  std::unique_ptr<PinnedUpload> ws_tp_upload;
  hipStream_t stream{nullptr};
  hipblasHandle_t blas{nullptr};
  // Cached once per Encode(): the ViT runs 111 GEMMs per image.
  bool use_wmma_gemm{false};
  // Step 24: the remaining ViT dispatch toggles are cached too, because the
  // cross-request embedding cache key has to record every kernel path.
  bool use_wmma_pv{false};
  bool use_wmma_v3{false};
  bool use_wmma_v35{false};
  // Step 26: the TP2 INT8 all-reduce and the V4 attention tile are toggles too,
  // and both change the numbers, so both are part of the embedding cache key.
  bool use_int8_ar{false};
  bool use_wmma_v4{false};
  // Step 29 Track 4: the V5 attention tile changes nothing numerically but is
  // still a key byte, so a live toggle flip can never reuse the other kernel's
  // cached embedding.
  bool use_wmma_v5{false};
  // Step 30 Track 4: the fused-epilogue GEMM. Bit-identical to the V1 GEMM plus
  // the standalone epilogue kernels, but still a key byte so same-boot ABBA via
  // /tmp/hy4-no-step30-vit-gemm can never mix V1 and V2 cache entries.
  bool use_gemm_v2{false};
  // Step 31: the four independent Track 2A/2B dispatch toggles, sampled live
  // per call and packed into one embedding-cache-key byte.
  bool step31_qkv_fuse{false};
  bool step31_ln_fuse{false};
  bool step31_merger_tp2{false};
  bool step31_attn_v6{false};
  std::uint8_t step31_flags{0};
  // Step 24: cross-request embedding LRU, MRU at the front, protected by
  // encode_mu. Each entry charges the exact device bytes of its embedding and
  // the list is trimmed from the back until the 256 MiB cap holds again.
  struct EmbedCacheEntry {
    std::string key;
    std::shared_ptr<const Embedding> embedding;
    std::size_t bytes{0};
  };
  static constexpr std::size_t kEmbedCacheMaxBytes = std::size_t{256} << 20;
  std::list<EmbedCacheEntry> embed_cache;
  std::unordered_map<std::string, std::list<EmbedCacheEntry>::iterator>
      embed_cache_index;
  std::size_t embed_cache_bytes{0};
  std::mutex encode_mu;
  bool uploaded{false};

  Impl(const std::filesystem::path& path, std::uint32_t width,
       std::uint32_t max_pixels)
      : output_width(width) {
    std::string error;
    reader = core::GgufReader::OpenFile(path, &error);
    if (!reader) throw std::invalid_argument(error);
    const auto expect = [&](std::string_view key, std::uint64_t expected) {
      if (reader->GetMetadataUint64(key) != expected) {
        throw std::invalid_argument("incompatible Hy4 vision metadata: " +
                                    std::string(key));
      }
    };
    if (reader->GetMetadataString("general.architecture") != "clip" ||
        reader->GetMetadataString("general.type") != "mmproj" ||
        reader->GetMetadataBool("clip.has_vision_encoder") != true ||
        reader->GetMetadataString("clip.projector_type") != "hy_v4_flash" ||
        reader->GetMetadataBool("clip.use_gelu") != true) {
      throw std::invalid_argument(
          "vision sidecar does not match hy_v4_flash");
    }
    expect("clip.vision.projection_dim", width);
    expect("clip.vision.patch_size", kPatchSize);
    expect("clip.vision.embedding_length", kHidden);
    expect("clip.vision.feed_forward_length", kFfn);
    expect("clip.vision.block_count", kLayers);
    expect("clip.vision.attention.head_count", kHeads);
    expect("clip.vision.spatial_merge_size", kMergeSize);
    expect("clip.vision.image_size", kPosSide * kPatchSize);
    if (const auto eps =
            reader->GetMetadataFloat32("clip.vision.attention.layer_norm_epsilon")) {
      layer_norm_eps = *eps;
    }
    config.patch_size = kPatchSize;
    config.merge_size = kMergeSize;
    config.min_pixels = static_cast<std::uint32_t>(
        reader->GetMetadataUint64("clip.vision.image_min_pixels")
            .value_or(4096));
    config.max_pixels = static_cast<std::uint32_t>(
        reader->GetMetadataUint64("clip.vision.image_max_pixels")
            .value_or(4194304));
    if (max_pixels != 0) {
      // One token per ResizeFactor^2 pixels, so a larger cap is exactly a
      // larger token budget for the image.
      if (max_pixels < config.min_pixels ||
          max_pixels > core::kMaxImagePixels) {
        throw std::invalid_argument(
            "--vision-max-pixels must be between " +
            std::to_string(config.min_pixels) + " and " +
            std::to_string(core::kMaxImagePixels));
      }
      config.max_pixels = max_pixels;
    }
    config.image_mean = ReadTriplet(*reader, "clip.vision.image_mean");
    config.image_std = ReadTriplet(*reader, "clip.vision.image_std");

    const auto require = [&](const std::string& name,
                             std::initializer_list<std::uint64_t> shape,
                             core::GgmlType type) {
      const auto* tensor = reader->FindTensor(name);
      if (tensor == nullptr ||
          tensor->dimensions != std::vector<std::uint64_t>(shape) ||
          tensor->type != type) {
        throw std::invalid_argument("invalid Hy4 vision tensor: " + name);
      }
      const std::size_t bytes =
          tensor->ElementCount() * (type == core::GgmlType::kF32 ? 4 : 2);
      const auto address = reinterpret_cast<std::uintptr_t>(tensor->data);
      const bool mapped = std::any_of(
          reader->GetMappedRegions().begin(), reader->GetMappedRegions().end(),
          [&](const auto& region) {
            const auto begin = reinterpret_cast<std::uintptr_t>(region.data);
            return address >= begin && address - begin <= region.size &&
                   bytes <= region.size - (address - begin);
          });
      if (!mapped) {
        throw std::invalid_argument("truncated Hy4 vision tensor: " + name);
      }
      return tensor;
    };

    for (unsigned layer = 0; layer < kLayers; ++layer) {
      const auto prefix = "v.blk." + std::to_string(layer) + ".";
      for (const auto* norm : {"ln1", "ln2"}) {
        require(prefix + norm + ".weight", {kHidden}, core::GgmlType::kF32);
        require(prefix + norm + ".bias", {kHidden}, core::GgmlType::kF32);
      }
      for (const auto* name : {"attn_q", "attn_k", "attn_v", "attn_out"}) {
        require(prefix + name + ".weight", {kHidden, kHidden},
                core::GgmlType::kBF16);
        require(prefix + name + ".bias", {kHidden}, core::GgmlType::kF32);
      }
      require(prefix + "ffn_up.weight", {kHidden, kFfn}, core::GgmlType::kBF16);
      require(prefix + "ffn_up.bias", {kFfn}, core::GgmlType::kF32);
      require(prefix + "ffn_down.weight", {kFfn, kHidden},
              core::GgmlType::kBF16);
      require(prefix + "ffn_down.bias", {kHidden}, core::GgmlType::kF32);
    }
    require("v.patch_embd.weight", {kPatchSize, kPatchSize, 3, kHidden},
            core::GgmlType::kF32);
    require("v.patch_embd.bias", {kHidden}, core::GgmlType::kF32);
    const auto* pos = reader->FindTensor("v.position_embd.weight");
    if (pos == nullptr || pos->type != core::GgmlType::kF32 ||
        pos->dimensions.size() != 2 || pos->dimensions[0] != kHidden ||
        (pos->dimensions[1] != kPosSide * kPosSide &&
         pos->dimensions[1] != kPosSide * kPosSide + 1)) {
      throw std::invalid_argument("invalid Hy4 position_embd tensor");
    }
    pos_has_cls = (pos->dimensions[1] == kPosSide * kPosSide + 1);
    require("v.position_embd.weight", {kHidden, pos->dimensions[1]},
            core::GgmlType::kF32);
    require("mm.pre_norm.weight", {kHidden}, core::GgmlType::kF32);
    require("mm.0.weight", {kMergeSize, kMergeSize, kHidden, kMergeHidden},
            core::GgmlType::kF32);
    require("mm.0.bias", {kMergeHidden}, core::GgmlType::kF32);
    require("mm.2.weight", {1, 1, kMergeHidden, width}, core::GgmlType::kF32);
    require("mm.2.bias", {width}, core::GgmlType::kF32);
    require("v.image_newline", {width}, core::GgmlType::kF32);

    if (VisionWorkspacePool16kEnabled()) {
      ws_max_patches = kWorkspacePool16kMaxPatches;
    }
    RefreshKernelToggles();
  }

  /// Step 24: snapshot every ViT dispatch toggle. Called from the constructor
  /// (so CacheEmbedding() keys match before the first Encode()) and at the top
  /// of every Encode()/CacheEmbedding() call.
  void RefreshKernelToggles() {
    use_wmma_gemm = VisionWmmaGemmEnabled();
    use_wmma_pv = VisionWmmaPvEnabled();
    use_wmma_v3 = use_wmma_pv && VisionWmmaAttnV3Enabled();
    // Step 24: reserved slot for the ping-pong V3.5 attention experiment. It
    // measured 121.3-124.0 ms against V3's 113.9-115.5 ms at 1024x1024 (SCR=0,
    // VGPR=208, LDS=47,616 B, bit-identical output), so it is not dispatched
    // and V3 stays the only WMMA attention path. The bit stays in the cache
    // key so re-enabling the slot can never reuse an embedding built by V3.
    use_wmma_v35 = false;
    // Step 26: INT8 overlapped TP2 all-reduce and the V4 attention tile, both
    // gated by their own escape hatch so same-boot ABBA stays possible.
    use_int8_ar = Step26VitInt8ArEnabled();
    use_wmma_v4 = use_wmma_pv && VisionWmmaAttnV4Enabled();
    // Step 29 Track 4: V5 is gated on its own hatch only, so
    // /tmp/hy4-no-step29-vit-v5 falls back to V4 without touching V4's bit.
    use_wmma_v5 = use_wmma_pv && VisionWmmaAttnV5Enabled();
    // Step 30 Track 4: the fused-epilogue GEMM keeps V1 as its fallback, so it
    // is only ever dispatched on top of an enabled WMMA GEMM.
    use_gemm_v2 = use_wmma_gemm && VisionWmmaGemmV2Enabled();
    step31_qkv_fuse = Step31VitQkvFuseEnabled();
    step31_ln_fuse = Step31VitLnFuseEnabled();
    step31_merger_tp2 = Step31VitMergerTp2Enabled();
    step31_attn_v6 = Step31VitAttnV6Enabled();
    step31_flags = static_cast<std::uint8_t>(
        (step31_qkv_fuse ? 1u : 0u) | (step31_ln_fuse ? 2u : 0u) |
        (step31_merger_tp2 ? 4u : 0u) | (step31_attn_v6 ? 8u : 0u));
  }

  [[nodiscard]] std::string EmbedKey(const core::Image& image,
                                     bool use_tp2 = false,
                                     bool use_int8_ar = false) const {
    return EmbeddingCacheKey(image, output_width, use_wmma_gemm, use_wmma_pv,
                             use_wmma_v3, use_wmma_v35, use_tp2, use_int8_ar,
                             use_wmma_v4, use_wmma_v5, use_gemm_v2,
                             step31_flags);
  }

  /// Moves a hit to the MRU front and returns it, or an empty pointer.
  [[nodiscard]] std::shared_ptr<const Embedding> EmbedCacheHit(
      const std::string& key) {
    const auto it = embed_cache_index.find(key);
    if (it == embed_cache_index.end()) return {};
    embed_cache.splice(embed_cache.begin(), embed_cache, it->second);
    return embed_cache.front().embedding;
  }

  void EmbedCacheStore(const std::string& key,
                       const std::shared_ptr<const Embedding>& embedding,
                       std::size_t bytes) {
    // A single embedding larger than the whole budget would evict everything
    // and then itself, so it is never cached.
    if (!embedding || bytes == 0 || bytes > kEmbedCacheMaxBytes) return;
    if (const auto stale = embed_cache_index.find(key);
        stale != embed_cache_index.end()) {
      embed_cache_bytes -= stale->second->bytes;
      embed_cache.erase(stale->second);
      embed_cache_index.erase(stale);
    }
    embed_cache.push_front(EmbedCacheEntry{key, embedding, bytes});
    embed_cache_index[key] = embed_cache.begin();
    embed_cache_bytes += bytes;
    while (embed_cache_bytes > kEmbedCacheMaxBytes && !embed_cache.empty()) {
      const auto& victim = embed_cache.back();
      embed_cache_bytes -= victim.bytes;
      embed_cache_index.erase(victim.key);
      embed_cache.pop_back();
    }
  }

  ~Impl() {
    if (stream != nullptr) (void)hipStreamSynchronize(stream);
    embed_cache.clear();
    embed_cache_index.clear();
    embed_cache_bytes = 0;
    ws_upload.reset();
    ws_pixels.Reset();
    ws_hidden.Reset();
    ws_work.Reset();
    ws_normalized.Reset();
    ws_qkv.Reset();
    ws_attention.Reset();
    // Step 25: the TP2 scratch lives on the default stream; drain it before
    // releasing the TP2 weight slices and their pinned staging buffer.
    if (tp_weights_ready) (void)hipStreamSynchronize(nullptr);
    ws_tp_upload.reset();
    ws_tp_bf16.Reset();
    ws_tp_int8.Reset();
    tp_weights.clear();
    tp_weights_ready = false;
    weights.clear();
    if (blas != nullptr) (void)hipblasDestroy(blas);
    if (stream != nullptr) (void)hipStreamDestroy(stream);
  }

  void Upload() {
    std::lock_guard lock(encode_mu);
    UploadLocked();
  }

  void UploadLocked() {
    if (uploaded) return;
    if (stream == nullptr) {
      Check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    }
    Check(hipStreamSynchronize(stream));
    weights.clear();
    resident_bytes.store(0);
    std::size_t bytes_uploaded = 0;
    if (blas == nullptr) CheckBlas(hipblasCreate(&blas));
    CheckBlas(hipblasSetStream(blas, stream));
    PinnedUpload upload(stream);

    const auto upload_raw = [&](const std::string& key, const void* src,
                                std::size_t bytes) {
      Allocation buf = Allocation::Weight(bytes);
      upload.Copy(buf.data, src, bytes);
      weights.emplace(key, std::move(buf));
      bytes_uploaded += bytes;
    };

    const auto upload_f32_tensor = [&](const std::string& name,
                                       std::size_t elem_offset = 0) {
      const auto* t = reader->FindTensor(name);
      const std::size_t bytes = (t->ElementCount() - elem_offset) * sizeof(float);
      upload_raw(name, static_cast<const float*>(t->data) + elem_offset, bytes);
    };

    const auto upload_f32_to_bf16 = [&](const std::string& key,
                                        const float* src, std::size_t count) {
      std::vector<std::uint16_t> bf(count);
      for (std::size_t i = 0; i < count; ++i) bf[i] = ToBf16(src[i]);
      upload_raw(key, bf.data(), count * sizeof(std::uint16_t));
    };

    // v.patch_embd.weight is [oc=1152, c=3, ky=16, kx=16] F32 on disk.
    {
      const auto* t = reader->FindTensor("v.patch_embd.weight");
      upload_f32_to_bf16("patch", static_cast<const float*>(t->data),
                         t->ElementCount());
    }
    upload_f32_tensor("v.patch_embd.bias");
    upload_f32_tensor("v.position_embd.weight",
                      pos_has_cls ? kHidden : std::size_t{0});

    for (unsigned layer = 0; layer < kLayers; ++layer) {
      const std::string prefix = "v.blk." + std::to_string(layer) + ".";
      upload_f32_tensor(prefix + "ln1.weight");
      upload_f32_tensor(prefix + "ln1.bias");
      upload_f32_tensor(prefix + "ln2.weight");
      upload_f32_tensor(prefix + "ln2.bias");

      // Merge separate Q, K, V matrices and biases into contiguous QKV.
      std::vector<std::uint16_t> qkv_w(3ULL * kHidden * kHidden);
      std::vector<float> qkv_b(3ULL * kHidden);
      const char* qkv_names[3] = {"attn_q", "attn_k", "attn_v"};
      for (unsigned part = 0; part < 3; ++part) {
        const auto* tw = reader->FindTensor(prefix + qkv_names[part] + ".weight");
        const auto* tb = reader->FindTensor(prefix + qkv_names[part] + ".bias");
        std::memcpy(qkv_w.data() + static_cast<std::size_t>(part) * kHidden * kHidden,
                    tw->data, std::size_t{kHidden} * kHidden * sizeof(std::uint16_t));
        std::memcpy(qkv_b.data() + static_cast<std::size_t>(part) * kHidden,
                    tb->data, kHidden * sizeof(float));
      }
      upload_raw(prefix + "attn_qkv.weight", qkv_w.data(),
                 qkv_w.size() * sizeof(std::uint16_t));
      upload_raw(prefix + "attn_qkv.bias", qkv_b.data(),
                 qkv_b.size() * sizeof(float));

      for (const char* proj : {"attn_out", "ffn_up", "ffn_down"}) {
        const auto* tw = reader->FindTensor(prefix + proj + ".weight");
        upload_raw(prefix + proj + ".weight", tw->data,
                   tw->ElementCount() * sizeof(std::uint16_t));
        upload_f32_tensor(prefix + proj + ".bias");
      }
    }

    upload_f32_tensor("mm.pre_norm.weight");
    // mm.0.weight is [oc=4608, ic=1152, ky=2, kx=2] F32 -> [4608, 2, 2, 1152] BF16.
    {
      const auto* mm0 = reader->FindTensor("mm.0.weight");
      const auto* src = static_cast<const float*>(mm0->data);
      std::vector<std::uint16_t> dst(kMergeHidden * kMergeHidden);
      for (unsigned oc = 0; oc < kMergeHidden; ++oc) {
        for (unsigned ic = 0; ic < kHidden; ++ic) {
          for (unsigned ky = 0; ky < kMergeSize; ++ky) {
            for (unsigned kx = 0; kx < kMergeSize; ++kx) {
              const std::size_t sidx =
                  ((static_cast<std::size_t>(oc) * kHidden + ic) * kMergeSize +
                   ky) *
                      kMergeSize +
                  kx;
              const std::size_t didx =
                  static_cast<std::size_t>(oc) * kMergeHidden +
                  (ky * kMergeSize + kx) * kHidden + ic;
              dst[didx] = ToBf16(src[sidx]);
            }
          }
        }
      }
      upload_raw("mm.0.weight", dst.data(), dst.size() * sizeof(std::uint16_t));
    }
    upload_f32_tensor("mm.0.bias");
    {
      const auto* mm2 = reader->FindTensor("mm.2.weight");
      upload_f32_to_bf16("mm.2.weight", static_cast<const float*>(mm2->data),
                         mm2->ElementCount());
    }
    upload_f32_tensor("mm.2.bias");
    upload_f32_tensor("v.image_newline");

    Check(hipStreamSynchronize(stream));
    resident_bytes.store(bytes_uploaded);
    uploaded = true;
  }

  const float* FloatWeight(const std::string& name) const {
    return weights.at(name).As<float>();
  }

  /// Step 25: a GEMM on a caller-chosen stream, so the TP2 path can run every
  /// projection on the default stream (where the collective exchange lives).
  /// The WMMA kernel already takes `out`/`in` explicitly, so only the hipBLAS
  /// fallback needs its handle's stream swapped and restored.
  void GemmPtr(const Bf16* w, const Bf16* input, float* output, unsigned rows,
               unsigned out, unsigned in, hipStream_t run_stream) {
    if (use_wmma_gemm && (in % 16u) == 0u && rows >= 16u) {
      Bf16GemmWmmaHy4<<<dim3((out + 127u) / 128u, (rows + 127u) / 128u), 256, 0,
                        run_stream>>>(input, w, output, rows, out, in);
      return;
    }
    const bool restore_stream = run_stream != stream;
    struct BlasStreamGuard {
      BlasStreamGuard(hipblasHandle_t handle, hipStream_t target, bool on)
          : blas(handle), restore(target), active(on) {}
      ~BlasStreamGuard() {
        if (active) (void)hipblasSetStream(blas, restore);
      }
      hipblasHandle_t blas{nullptr};
      hipStream_t restore{nullptr};
      bool active{false};
    } guard{blas, stream, restore_stream};
    if (restore_stream) CheckBlas(hipblasSetStream(blas, run_stream));
    constexpr float alpha = 1.0F, beta = 0.0F;
    CheckBlas(hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, out, rows, in,
                            &alpha, w, HIP_R_16BF, in, input, HIP_R_16BF, in,
                            &beta, output, HIP_R_32F, out, HIPBLAS_COMPUTE_32F,
                            HIPBLAS_GEMM_DEFAULT));
  }

  void Gemm(const std::string& weight, const Bf16* input, float* output,
            unsigned rows, unsigned out, unsigned in) {
    const Bf16* w = weights.at(weight).As<Bf16>();
    if (GemmPlainV2(w, input, output, rows, out, in, stream)) return;
    GemmPtr(w, input, output, rows, out, in, stream);
  }

  /// Step 30 Track 4: the V2 GEMM's shape guards. `in % 16 == 0` is exactly the
  /// V1 guard: every ViT projection is 16-aligned, and the 16-aligned ones
  /// (kFfn = 4,304, kTpFfnRank0 = 2,160, kTpFfnRank1 = 2,144) leave a trailing
  /// 16-column tile that the kernel zero-pads exactly like V1 does. The patch
  /// embedding (in = 588) is not 16-aligned and falls back to V1/hipBLAS.
  [[nodiscard]] bool GemmV2Eligible(unsigned rows, unsigned in) const {
    return use_gemm_v2 && (in % 16u) == 0u && rows >= 16u;
  }

  template <VitGemmEpilogue kMode>
  void LaunchGemmWmmaV2(const Bf16* w, const Bf16* input, void* output,
                        const float* bias, unsigned rows, unsigned out,
                        unsigned in, hipStream_t run_stream,
                        unsigned qkv_total_count = 0,
                        unsigned qkv_patch_off = 0) {
    Bf16GemmWmmaHy4V2<kMode><<<dim3((out + 127u) / 128u, (rows + 127u) / 128u),
                               256, 0, run_stream>>>(
        input, w, output, bias, rows, out, in, qkv_total_count, qkv_patch_off);
  }

  // Each helper launches the fused kernel and reports whether it did; when it
  // returns false the caller runs the untouched V1 GEMM plus its standalone
  // epilogue, which is bit-identical by construction.
  bool GemmPlainV2(const Bf16* w, const Bf16* input, float* output,
                   unsigned rows, unsigned out, unsigned in,
                   hipStream_t run_stream) {
    if (!GemmV2Eligible(rows, in)) return false;
    LaunchGemmWmmaV2<VitGemmEpilogue::kPlainF32>(w, input, output, nullptr,
                                                 rows, out, in, run_stream);
    return true;
  }

  bool GemmBiasBf16V2(const Bf16* w, const Bf16* input, Bf16* output,
                      const float* bias, unsigned rows, unsigned out,
                      unsigned in, hipStream_t run_stream) {
    if (!GemmV2Eligible(rows, in)) return false;
    LaunchGemmWmmaV2<VitGemmEpilogue::kBiasBf16>(w, input, output, bias, rows,
                                                 out, in, run_stream);
    return true;
  }

  /// Tanh GELU: the ffn_up activation (ActivateHy4 with approximate = true).
  bool GemmGeluBf16V2(const Bf16* w, const Bf16* input, Bf16* output,
                      const float* bias, unsigned rows, unsigned out,
                      unsigned in, hipStream_t run_stream) {
    if (!GemmV2Eligible(rows, in)) return false;
    LaunchGemmWmmaV2<VitGemmEpilogue::kBiasGeluBf16>(w, input, output, bias,
                                                     rows, out, in, run_stream);
    return true;
  }

  /// erf GELU: the merger mm.0 activation (ActivateHy4 with approximate = false).
  bool GemmErfGeluBf16V2(const Bf16* w, const Bf16* input, Bf16* output,
                         const float* bias, unsigned rows, unsigned out,
                         unsigned in, hipStream_t run_stream) {
    if (!GemmV2Eligible(rows, in)) return false;
    LaunchGemmWmmaV2<VitGemmEpilogue::kBiasErfGeluBf16>(
        w, input, output, bias, rows, out, in, run_stream);
    return true;
  }

  bool GemmResidualV2(const Bf16* w, const Bf16* input, float* hidden,
                      const float* bias, unsigned rows, unsigned out,
                      unsigned in, hipStream_t run_stream) {
    if (!GemmV2Eligible(rows, in)) return false;
    LaunchGemmWmmaV2<VitGemmEpilogue::kBiasResidualF32>(w, input, hidden, bias,
                                                        rows, out, in,
                                                        run_stream);
    return true;
  }

  /// The TP2 all-reduce packet is always kHidden wide, so `out` is implicit and
  /// the group index is fully determined by the block and the wave.
  bool GemmInt8Group64V2(const Bf16* w, const Bf16* input, std::uint8_t* packets,
                         unsigned rows, unsigned in, hipStream_t run_stream) {
    if (!GemmV2Eligible(rows, in)) return false;
    LaunchGemmWmmaV2<VitGemmEpilogue::kInt8Group64>(w, input, packets, nullptr,
                                                    rows, kHidden, in,
                                                    run_stream);
    return true;
  }

  /// Step 31 Track 2A-1: QkvSplit folded into the V2 GEMM store. The
  /// standalone split layout is shared by both single-GPU and TP2.
  bool GemmQkvSplitBf16V2(const Bf16* w, const Bf16* input, Bf16* qkv_dst,
                          const float* bias, unsigned rows, unsigned out,
                          unsigned in, unsigned total_count,
                          unsigned patch_off, hipStream_t run_stream) {
    if (!step31_qkv_fuse || !GemmV2Eligible(rows, in)) return false;
    if (out != 3u * kHalfHidden && out != 3u * kHidden) return false;
    LaunchGemmWmmaV2<VitGemmEpilogue::kQkvSplitBf16>(
        w, input, qkv_dst, bias, rows, out, in, run_stream, total_count,
        patch_off);
    return true;
  }

  /// Step 25: build (once per rank) the TP2 weight slices from the uploaded
  /// full-precision weights. Idempotent for a given rank so repeated encodes
  /// never re-upload or double-count resident bytes.
  void PrepareTpWeightsLocked(std::uint32_t rank) {
    if (tp_weights_ready && tp_rank == rank) return;
    if (stream == nullptr) {
      Check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    }
    tp_weights.clear();
    if (tp_resident_bytes != 0) {
      resident_bytes.store(resident_bytes.load() - tp_resident_bytes);
      tp_resident_bytes = 0;
    }
    const unsigned h_off = rank * kHalfHidden;
    const unsigned ffn_off = rank == 0 ? 0u : kTpFfnRank0;
    const unsigned ffn_local = rank == 0 ? kTpFfnRank0 : kTpFfnRank1;
    PinnedUpload upload(stream);
    std::size_t bytes_uploaded = 0;
    const auto upload_raw = [&](const std::string& key, const void* src,
                                std::size_t bytes) {
      Allocation buf = Allocation::Weight(bytes);
      upload.Copy(buf.data, src, bytes);
      tp_weights.emplace(key, std::move(buf));
      bytes_uploaded += bytes;
    };
    for (unsigned layer = 0; layer < kLayers; ++layer) {
      const std::string prefix = "v.blk." + std::to_string(layer) + ".";
      // Q|K|V: this rank's 576 head rows of each [1152, 1152] matrix.
      {
        std::vector<std::uint16_t> qkv_w(
            std::size_t{3} * kHalfHidden * kHidden);
        std::vector<float> qkv_b(std::size_t{3} * kHalfHidden);
        const char* qkv_names[3] = {"attn_q", "attn_k", "attn_v"};
        for (unsigned part = 0; part < 3; ++part) {
          const auto* tw =
              reader->FindTensor(prefix + qkv_names[part] + ".weight");
          const auto* tb = reader->FindTensor(prefix + qkv_names[part] + ".bias");
          std::memcpy(
              qkv_w.data() + std::size_t{part} * kHalfHidden * kHidden,
              static_cast<const std::uint16_t*>(tw->data) +
                  std::size_t{h_off} * kHidden,
              std::size_t{kHalfHidden} * kHidden * sizeof(std::uint16_t));
          std::memcpy(qkv_b.data() + std::size_t{part} * kHalfHidden,
                      static_cast<const float*>(tb->data) + h_off,
                      kHalfHidden * sizeof(float));
        }
        upload_raw(prefix + "tp_qkv.weight", qkv_w.data(),
                   qkv_w.size() * sizeof(std::uint16_t));
        upload_raw(prefix + "tp_qkv.bias", qkv_b.data(),
                   qkv_b.size() * sizeof(float));
      }
      // attn_out: this rank's 576 input columns of each [1152, 1152] row.
      {
        const auto* tw = reader->FindTensor(prefix + "attn_out.weight");
        const auto* src = static_cast<const std::uint16_t*>(tw->data);
        std::vector<std::uint16_t> dst(std::size_t{kHidden} * kHalfHidden);
        for (unsigned o = 0; o < kHidden; ++o) {
          std::memcpy(dst.data() + std::size_t{o} * kHalfHidden,
                      src + std::size_t{o} * kHidden + h_off,
                      kHalfHidden * sizeof(std::uint16_t));
        }
        upload_raw(prefix + "tp_attn_out.weight", dst.data(),
                   dst.size() * sizeof(std::uint16_t));
      }
      // ffn_down: this rank's 2160/2144 input columns of [1152, 4304].
      {
        const auto* tw = reader->FindTensor(prefix + "ffn_down.weight");
        const auto* src = static_cast<const std::uint16_t*>(tw->data);
        std::vector<std::uint16_t> dst(std::size_t{kHidden} * ffn_local);
        for (unsigned o = 0; o < kHidden; ++o) {
          std::memcpy(dst.data() + std::size_t{o} * ffn_local,
                      src + std::size_t{o} * kFfn + ffn_off,
                      std::size_t{ffn_local} * sizeof(std::uint16_t));
        }
        upload_raw(prefix + "tp_ffn_down.weight", dst.data(),
                   dst.size() * sizeof(std::uint16_t));
      }
      // ffn_up ([4304, 1152]) and its bias are already contiguous along `out`,
      // so they are pointer-sliced from `weights` with no duplication.
    }
    Check(hipStreamSynchronize(stream));
    tp_resident_bytes = bytes_uploaded;
    resident_bytes.store(resident_bytes.load() + tp_resident_bytes);
    tp_rank = rank;
    tp_weights_ready = true;
  }
};

Hy4VisionEncoder::Hy4VisionEncoder(const std::filesystem::path& path,
                                   std::uint32_t output_width,
                                   std::uint32_t max_pixels)
    : impl_(std::make_unique<Impl>(path, output_width, max_pixels)) {}

Hy4VisionEncoder::~Hy4VisionEncoder() = default;

std::shared_ptr<Hy4VisionEncoder> Hy4VisionEncoder::Open(
    const std::filesystem::path& model_path,
    const std::filesystem::path& sidecar, std::uint32_t output_width,
    std::uint32_t max_pixels) {
  if (!sidecar.empty()) {
    return std::make_shared<Hy4VisionEncoder>(sidecar, output_width,
                                              max_pixels);
  }
  auto directory = model_path.parent_path();
  for (unsigned level = 0; level < 2; ++level) {
    if (directory.empty()) break;
    for (const char* name : {"mmproj-Hy4-flash-bf16.gguf", "mmproj-BF16.gguf"}) {
      const auto path = directory / name;
      if (!std::filesystem::is_regular_file(path)) continue;
      std::string err;
      auto probe = core::GgufReader::OpenFile(path, &err);
      if (probe &&
          probe->GetMetadataString("clip.projector_type") == "hy_v4_flash") {
        probe.reset();
        return std::make_shared<Hy4VisionEncoder>(path, output_width,
                                                  max_pixels);
      }
    }
    directory = directory.parent_path();
  }
  return {};
}

const Hy4VisionConfig& Hy4VisionEncoder::config() const noexcept {
  return impl_->config;
}

const std::string& Hy4VisionEncoder::identity() const {
  std::call_once(impl_->identity_once, [&] {
    crypto::Sha256Hasher hasher;
    for (const auto& region : impl_->reader->GetMappedRegions()) {
      hasher.Update({static_cast<const std::uint8_t*>(region.data),
                     region.size});
    }
    const auto digest = hasher.Finish();
    constexpr std::string_view hex = "0123456789abcdef";
    impl_->identity.reserve(digest.size() * 2);
    for (const auto byte : digest) {
      impl_->identity.push_back(hex[byte >> 4]);
      impl_->identity.push_back(hex[byte & 15]);
    }
  });
  return impl_->identity;
}

std::size_t Hy4VisionEncoder::ResidentBytes() const noexcept {
  return impl_->resident_bytes.load();
}

void Hy4VisionEncoder::Upload() { impl_->Upload(); }

void Hy4VisionEncoder::PrepareForServing() {
  using Clock = std::chrono::steady_clock;
  const auto started = Clock::now();
  (void)identity();
  const auto hashed = Clock::now();
  try {
    Upload();
  } catch (const std::exception& e) {
    throw std::runtime_error(
        std::string("could not upload the Hy4 vision sidecar: ") + e.what());
  }
  const auto uploaded = Clock::now();
  std::size_t heap_free = 0, heap_total = 0;
  (void)hipMemGetInfo(&heap_free, &heap_total);
  using Milliseconds = std::chrono::duration<double, std::milli>;
  server::Logger::Info(
      "loader",
      "event=vision_prepared resident_bytes=" +
          std::to_string(ResidentBytes()) + " identity_ms=" +
          std::to_string(Milliseconds(hashed - started).count()) +
          " upload_ms=" +
          std::to_string(Milliseconds(uploaded - hashed).count()) +
          " device_heap_free_bytes=" + std::to_string(heap_free) + " " +
          server::Logger::MemoryStatus());
}

std::shared_ptr<const Hy4VisionEncoder::Embedding> Hy4VisionEncoder::Encode(
    const core::Image& image, const Observer& observer) {
  if (image.width == 0 || image.height == 0 || image.width % 32 != 0 ||
      image.height % 32 != 0 ||
      std::uint64_t{image.width} * image.height > 16777216 ||
      image.pixels.size() != std::size_t{image.width} * image.height * 3) {
    throw std::invalid_argument(
        "hy4 vision encoder requires a resized RGB32 grid");
  }
  std::lock_guard lock(impl_->encode_mu);
  impl_->UploadLocked();
  impl_->RefreshKernelToggles();
  // Step 24: whole-image embedding memo. Skipped whenever an observer asks for
  // the per-stage trace, which has to see every kernel run.
  const bool use_embed_cache = !observer && VisionEmbedCacheEnabled();
  std::string embed_key;
  if (use_embed_cache) {
    embed_key = impl_->EmbedKey(image);
    if (auto hit = impl_->EmbedCacheHit(embed_key)) return hit;
  }
  const auto stream = impl_->stream;
  const unsigned pw = image.width / kPatchSize;
  const unsigned ph = image.height / kPatchSize;
  const unsigned count = pw * ph;
  const unsigned ow = pw / kMergeSize;
  const unsigned oh = ph / kMergeSize;
  const unsigned merged = ow * oh;
  const unsigned out_rows = oh * (ow + 1);

  const std::size_t pixels_bytes = image.pixels.size();
  const std::size_t hidden_bytes =
      std::size_t{count} * kHidden * sizeof(float);
  const std::size_t work_bytes =
      std::max(std::size_t{count} * std::max(kFfn, 3 * kHidden),
               std::size_t{merged} * kMergeHidden) *
      sizeof(float);
  const std::size_t norm_bytes =
      std::max(std::size_t{count} * std::max(kFfn, kPatchDim),
               std::size_t{merged} * kMergeHidden) *
      sizeof(Bf16);
  const std::size_t qkv_bytes = std::size_t{3} * count * kHidden * sizeof(Bf16);
  const std::size_t attn_bytes = std::size_t{count} * kHidden * sizeof(Bf16);

  const bool use_pool = VisionWorkspacePoolEnabled() &&
                        count <= impl_->ws_max_patches;
  Allocation tmp_pixels, tmp_hidden, tmp_work, tmp_normalized, tmp_qkv,
      tmp_attention;
  // Synchronize stream before freeing tmp_* buffers or unlocking encode_mu on
  // any exception exit so a subsequent Encode() never overwrites ws_upload or
  // ws_* while async H2D/ViT kernels are still running.
  struct StreamSyncGuard {
    hipStream_t stream;
    bool synced{false};
    ~StreamSyncGuard() {
      if (!synced && stream != nullptr) {
        (void)hipStreamSynchronize(stream);
      }
    }
  } sync_guard{stream};
  void* pixels_ptr = nullptr;
  void* hidden_ptr = nullptr;
  void* work_ptr = nullptr;
  void* norm_ptr = nullptr;
  void* qkv_ptr = nullptr;
  void* attn_ptr = nullptr;
  if (use_pool) {
    pixels_ptr = impl_->ws_pixels.Ensure(pixels_bytes);
    hidden_ptr = impl_->ws_hidden.Ensure(hidden_bytes);
    work_ptr = impl_->ws_work.Ensure(work_bytes);
    norm_ptr = impl_->ws_normalized.Ensure(norm_bytes);
    qkv_ptr = impl_->ws_qkv.Ensure(qkv_bytes);
    attn_ptr = impl_->ws_attention.Ensure(attn_bytes);
    const std::size_t need_upload =
        std::min<std::size_t>(pixels_bytes, 16ULL << 20);
    if (!impl_->ws_upload || impl_->ws_upload->capacity() < need_upload) {
      impl_->ws_upload = std::make_unique<PinnedUpload>(stream, need_upload);
    }
    impl_->ws_upload->Copy(pixels_ptr, image.pixels.data(), pixels_bytes,
                           /*sync_after=*/false);
  } else {
    tmp_pixels = Allocation(pixels_bytes);
    tmp_hidden = Allocation(hidden_bytes);
    tmp_work = Allocation(work_bytes);
    tmp_normalized = Allocation(norm_bytes);
    tmp_qkv = Allocation(qkv_bytes);
    tmp_attention = Allocation(attn_bytes);
    pixels_ptr = tmp_pixels.data;
    hidden_ptr = tmp_hidden.data;
    work_ptr = tmp_work.data;
    norm_ptr = tmp_normalized.data;
    qkv_ptr = tmp_qkv.data;
    attn_ptr = tmp_attention.data;
    PinnedUpload upload(stream, pixels_bytes);
    upload.Copy(pixels_ptr, image.pixels.data(), pixels_bytes);
  }
  const PtrView pixels{pixels_ptr};
  const PtrView hidden{hidden_ptr};
  const PtrView work{work_ptr};
  const PtrView normalized{norm_ptr};
  const PtrView qkv{qkv_ptr};
  const PtrView attention{attn_ptr};

  const auto grid_for = [](std::uint64_t total) -> unsigned {
    return static_cast<unsigned>((total + kThreads - 1) / kThreads);
  };
  const auto& cfg = impl_->config;
  PatchifyHy4<<<grid_for(std::uint64_t{count} * kPatchDim), kThreads, 0,
                stream>>>(
      pixels.As<std::uint8_t>(), normalized.As<Bf16>(), image.width, pw, count,
      cfg.image_mean[0], cfg.image_mean[1], cfg.image_mean[2],
      cfg.image_std[0], cfg.image_std[1], cfg.image_std[2]);
  impl_->Gemm("patch", normalized.As<Bf16>(), hidden.As<float>(), count,
              kHidden, kPatchDim);
  PatchPositionHy4<<<grid_for(std::uint64_t{count} * kHidden), kThreads, 0,
                     stream>>>(
      hidden.As<float>(), impl_->FloatWeight("v.patch_embd.bias"),
      impl_->FloatWeight("v.position_embd.weight"), ph, pw, count);

  const auto observe = [&](const std::string& stage, const float* data,
                           std::size_t size) {
    if (!observer) return;
    std::vector<float> copy(size);
    Check(hipMemcpyAsync(copy.data(), data, size * sizeof(float),
                         hipMemcpyDeviceToHost, stream));
    Check(hipStreamSynchronize(stream));
    observer(stage, copy);
  };
  observe("patch", hidden.As<float>(), std::size_t{count} * kHidden);

  const float eps = impl_->layer_norm_eps;
  const bool use_wmma_pv = impl_->use_wmma_pv;
  const bool use_wmma_v3 = impl_->use_wmma_v3;
  const bool use_wmma_v4 = impl_->use_wmma_v4;
  const bool use_wmma_v5 = impl_->use_wmma_v5;
  const bool use_wmma_v6 = use_wmma_v5 && impl_->step31_attn_v6;
  const bool ln_fuse = impl_->step31_ln_fuse;
  const auto run_ln = [&](const std::string& weight, const std::string& bias) {
    if (ln_fuse) {
      LayerNormRegHy4<<<count, kThreads, 0, stream>>>(
          hidden.As<float>(), normalized.As<Bf16>(), impl_->FloatWeight(weight),
          impl_->FloatWeight(bias), eps);
    } else {
      LayerNormHy4<<<count, kThreads, 0, stream>>>(
          hidden.As<float>(), normalized.As<Bf16>(), impl_->FloatWeight(weight),
          impl_->FloatWeight(bias), kHidden, eps);
    }
  };
  for (unsigned layer = 0; layer < kLayers; ++layer) {
    const auto prefix = "v.blk." + std::to_string(layer) + ".";
    run_ln(prefix + "ln1.weight", prefix + "ln1.bias");
    auto* q = qkv.As<Bf16>();
    auto* k = q + std::size_t{count} * kHidden;
    auto* v = k + std::size_t{count} * kHidden;
    const auto* const qkv_w =
        impl_->weights.at(prefix + "attn_qkv.weight").As<Bf16>();
    const float* const qkv_b =
        impl_->FloatWeight(prefix + "attn_qkv.bias");
    if (!impl_->GemmQkvSplitBf16V2(qkv_w, normalized.As<Bf16>(), q, qkv_b,
                                   count, 3 * kHidden, kHidden, count, 0u,
                                   stream)) {
      impl_->Gemm(prefix + "attn_qkv.weight", normalized.As<Bf16>(),
                  work.As<float>(), count, 3 * kHidden, kHidden);
      QkvSplitHy4<<<grid_for(std::uint64_t{count} * kHidden), kThreads, 0,
                    stream>>>(work.As<float>(), qkv_b, q, k, v, count);
    }
    if (use_wmma_v6) {
      FusedAttentionHy4WmmaV6<kHidden>
          <<<dim3((count + kV4Queries - 1) / kV4Queries, kHeads), kV4Threads, 0,
             stream>>>(q, k, v, attention.As<Bf16>(), count);
    } else if (use_wmma_v5) {
      FusedAttentionHy4WmmaV5<kHidden>
          <<<dim3((count + kV4Queries - 1) / kV4Queries, kHeads), kV4Threads, 0,
             stream>>>(q, k, v, attention.As<Bf16>(), count);
    } else if (use_wmma_v4) {
      FusedAttentionHy4WmmaV4<kHidden>
          <<<dim3((count + kV4Queries - 1) / kV4Queries, kHeads), kV4Threads, 0,
             stream>>>(q, k, v, attention.As<Bf16>(), count);
    } else if (use_wmma_v3) {
      FusedAttentionHy4WmmaV3<kHidden>
          <<<dim3((count + kV3Queries - 1) / kV3Queries, kHeads), kV3Threads, 0,
             stream>>>(q, k, v, attention.As<Bf16>(), count);
    } else if (use_wmma_pv) {
      FusedAttentionHy4Wmma<kHidden><<<dim3((count + 63) / 64, kHeads), 128, 0,
                                       stream>>>(q, k, v,
                                                 attention.As<Bf16>(), count);
    } else {
      FusedAttentionHy4<kHidden><<<dim3((count + 127) / 128, kHeads), 256, 0,
                                   stream>>>(q, k, v, attention.As<Bf16>(),
                                             count);
    }
    // Step 30 Track 4: fold the bias+residual epilogue into the GEMM. One
    // launch instead of GEMM(work) + BiasResidualHy4, bit-identical because the
    // epilogue keeps BiasResidualHy4's operand order.
    if (!impl_->GemmResidualV2(
            impl_->weights.at(prefix + "attn_out.weight").As<Bf16>(),
            attention.As<Bf16>(), hidden.As<float>(),
            impl_->FloatWeight(prefix + "attn_out.bias"), count, kHidden,
            kHidden, stream)) {
      impl_->Gemm(prefix + "attn_out.weight", attention.As<Bf16>(),
                  work.As<float>(), count, kHidden, kHidden);
      BiasResidualHy4<<<grid_for(std::uint64_t{count} * kHidden), kThreads, 0,
                        stream>>>(
          hidden.As<float>(), work.As<float>(),
          impl_->FloatWeight(prefix + "attn_out.bias"),
          std::uint64_t{count} * kHidden, kHidden);
    }
    run_ln(prefix + "ln2.weight", prefix + "ln2.bias");
    // Step 30 Track 4: the ffn_up tanh-GELU epilogue writes its BF16 activation
    // straight into the F32 workspace viewed as BF16, because `normalized` is
    // also the ffn_up *input* and an in-place launch would race across blocks.
    // ffn_down then reads that activation and closes the layer with its own
    // fused bias+residual epilogue, so the pair only fuses together.
    const bool fuse_ffn =
        impl_->GemmV2Eligible(count, kHidden) &&
        impl_->GemmV2Eligible(count, kFfn);
    if (fuse_ffn) {
      impl_->LaunchGemmWmmaV2<VitGemmEpilogue::kBiasGeluBf16>(
          impl_->weights.at(prefix + "ffn_up.weight").As<Bf16>(),
          normalized.As<Bf16>(), work.As<Bf16>(),
          impl_->FloatWeight(prefix + "ffn_up.bias"), count, kFfn, kHidden,
          stream);
      impl_->LaunchGemmWmmaV2<VitGemmEpilogue::kBiasResidualF32>(
          impl_->weights.at(prefix + "ffn_down.weight").As<Bf16>(),
          work.As<Bf16>(), hidden.As<float>(),
          impl_->FloatWeight(prefix + "ffn_down.bias"), count, kHidden, kFfn,
          stream);
    } else {
      impl_->Gemm(prefix + "ffn_up.weight", normalized.As<Bf16>(),
                  work.As<float>(), count, kFfn, kHidden);
      ActivateHy4<<<grid_for(std::uint64_t{count} * kFfn), kThreads, 0,
                    stream>>>(
          work.As<float>(), impl_->FloatWeight(prefix + "ffn_up.bias"),
          normalized.As<Bf16>(), std::uint64_t{count} * kFfn, kFfn, true);
      impl_->Gemm(prefix + "ffn_down.weight", normalized.As<Bf16>(),
                  work.As<float>(), count, kHidden, kFfn);
      BiasResidualHy4<<<grid_for(std::uint64_t{count} * kHidden), kThreads, 0,
                        stream>>>(
          hidden.As<float>(), work.As<float>(),
          impl_->FloatWeight(prefix + "ffn_down.bias"),
          std::uint64_t{count} * kHidden, kHidden);
    }
    observe("layer" + std::to_string(layer), hidden.As<float>(),
            std::size_t{count} * kHidden);
  }

  Merge2x2RmsNormHy4<<<count, kThreads, 0, stream>>>(
      hidden.As<float>(), impl_->FloatWeight("mm.pre_norm.weight"),
      normalized.As<Bf16>(), pw, ow, eps);
  // Step 30 Track 4: fuse the mm.0 erf-GELU epilogue too, but write it into the
  // QKV workspace (exactly count * kHidden * 3 BF16 bytes, and count = 4 *
  // merged, so it always covers merged * kMergeHidden BF16) because `normalized`
  // is mm.0's own input and every block reads the full k range of its rows.
  // `qkv` is dead once the last layer's attention has run, and mm.2 keeps
  // writing the F32 workspace, so neither buffer is aliased at that point.
  const Bf16* merge_activation = normalized.As<Bf16>();
  {
    auto* const fused = qkv.As<Bf16>();
    if (impl_->GemmErfGeluBf16V2(
            impl_->weights.at("mm.0.weight").As<Bf16>(), normalized.As<Bf16>(),
            fused, impl_->FloatWeight("mm.0.bias"), merged, kMergeHidden,
            kMergeHidden, stream)) {
      merge_activation = fused;
    } else {
      impl_->Gemm("mm.0.weight", normalized.As<Bf16>(), work.As<float>(),
                  merged, kMergeHidden, kMergeHidden);
      ActivateHy4<<<grid_for(std::uint64_t{merged} * kMergeHidden), kThreads, 0,
                    stream>>>(
          work.As<float>(), impl_->FloatWeight("mm.0.bias"),
          normalized.As<Bf16>(), std::uint64_t{merged} * kMergeHidden,
          kMergeHidden, false);
    }
  }
  impl_->Gemm("mm.2.weight", merge_activation, work.As<float>(), merged,
              impl_->output_width, kMergeHidden);

  auto embedding = std::shared_ptr<Embedding>(new Embedding);
  embedding->rows_ = out_rows;
  embedding->width_ = impl_->output_width;
  Check(hipMalloc(&embedding->data_,
                  std::size_t{out_rows} * embedding->width_ * sizeof(float)));
  AppendNewlineHy4<<<grid_for(std::uint64_t{out_rows} * embedding->width_),
                     kThreads, 0, stream>>>(
      work.As<float>(), impl_->FloatWeight("mm.2.bias"),
      impl_->FloatWeight("v.image_newline"), embedding->data_, ow, oh,
      embedding->width_);
  Check(hipGetLastError());
  Check(hipStreamSynchronize(stream));
  observe("embedding", embedding->data_,
          std::size_t{out_rows} * embedding->width_);
  sync_guard.synced = true;
  if (use_embed_cache) {
    const std::shared_ptr<const Embedding> cached = embedding;
    impl_->EmbedCacheStore(embed_key, cached,
                           std::size_t{out_rows} * embedding->width_ *
                               sizeof(float));
  }
  return embedding;
}

std::shared_ptr<Hy4VisionEncoder::Embedding>
Hy4VisionEncoder::AllocateEmbedding(std::uint32_t rows, std::uint32_t width) {
  auto embedding = std::shared_ptr<Embedding>(new Embedding);
  embedding->rows_ = rows;
  embedding->width_ = width;
  Check(hipMalloc(&embedding->data_,
                  std::size_t{rows} * width * sizeof(float)));
  return embedding;
}

void Hy4VisionEncoder::CacheEmbedding(
    const core::Image& image,
    const std::shared_ptr<const Embedding>& embedding) {
  std::lock_guard lock(impl_->encode_mu);
  if (!embedding || !VisionEmbedCacheEnabled()) return;
  impl_->RefreshKernelToggles();
  impl_->EmbedCacheStore(
      impl_->EmbedKey(image), embedding,
      std::size_t{embedding->rows()} * embedding->width() * sizeof(float));
}

std::shared_ptr<const Hy4VisionEncoder::Embedding>
Hy4VisionEncoder::LookupEmbedding(const core::Image& image, bool tp2,
                                  std::optional<bool> int8_ar_override) {
  std::lock_guard lock(impl_->encode_mu);
  if (!VisionEmbedCacheEnabled()) return {};
  impl_->RefreshKernelToggles();
  // Step 26: the TP2 key must name the all-reduce precision this encoder will
  // actually use, or the lookup would miss every embedding EncodeTp2 stored.
  // The caller's override wins when it voted a mode for both ranks.
  const bool use_int8 = tp2 && int8_ar_override.value_or(impl_->use_int8_ar);
  return impl_->EmbedCacheHit(impl_->EmbedKey(image, tp2, use_int8));
}

bool Hy4VisionEncoder::Tp2Int8ArEnabled() { return Step26VitInt8ArEnabled(); }

std::shared_ptr<const Hy4VisionEncoder::Embedding>
Hy4VisionEncoder::EncodeTp2(const core::Image& image,
                            qwen38_flash_next::rocm::Communicator* comm,
                            std::optional<bool> int8_ar_override) {
  if (image.width == 0 || image.height == 0 || image.width % 32 != 0 ||
      image.height % 32 != 0 ||
      std::uint64_t{image.width} * image.height > 16777216 ||
      image.pixels.size() != std::size_t{image.width} * image.height * 3) {
    throw std::invalid_argument(
        "hy4 vision encoder requires a resized RGB32 grid");
  }
  if (comm == nullptr || comm->world_size() != 2u) return Encode(image);
  std::lock_guard lock(impl_->encode_mu);
  impl_->UploadLocked();
  impl_->RefreshKernelToggles();
  const std::uint32_t rank = comm->rank();
  impl_->PrepareTpWeightsLocked(rank);
  // Step 25: every kernel, the pixel H2D and each collective run on the default
  // stream, matching the communicator's single-stream invariant.
  const hipStream_t tp_stream = nullptr;
  const unsigned pw = image.width / kPatchSize;
  const unsigned ph = image.height / kPatchSize;
  const unsigned count = pw * ph;
  const unsigned ow = pw / kMergeSize;
  const unsigned oh = ph / kMergeSize;
  const unsigned merged = ow * oh;
  const unsigned out_rows = oh * (ow + 1);
  const unsigned ffn_off = rank == 0 ? 0u : kTpFfnRank0;
  const unsigned ffn_local = rank == 0 ? kTpFfnRank0 : kTpFfnRank1;

  const std::size_t pixels_bytes = image.pixels.size();
  const std::size_t hidden_bytes =
      std::size_t{count} * kHidden * sizeof(float);
  const std::size_t work_bytes =
      std::max(std::size_t{count} * std::max(ffn_local, 3 * kHalfHidden),
               std::size_t{merged} * kMergeHidden) *
      sizeof(float);
  const std::size_t norm_bytes =
      std::max(std::size_t{count} * std::max(ffn_local, kPatchDim),
               std::size_t{merged} * kMergeHidden) *
      sizeof(Bf16);
  const std::size_t qkv_bytes =
      std::size_t{3} * count * kHalfHidden * sizeof(Bf16);
  const std::size_t attn_bytes =
      std::size_t{count} * kHalfHidden * sizeof(Bf16);
  const std::size_t bf16_bytes = std::size_t{count} * kHidden * sizeof(Bf16);
  // Step 26: the per-group-64 INT8 packets of one exchange half. Both halves
  // are disjoint slices of one allocation, so packing the second half can never
  // overwrite the first half while that one is still in flight. The caller's
  // voted override wins, so both ranks run the same exchange mode.
  const bool use_int8_ar = int8_ar_override.value_or(impl_->use_int8_ar);
  const std::size_t int8_bytes = std::size_t{count} * kTpInt8RowBytes;
  const unsigned half0 = (count / 2u) & ~127u;
  const unsigned half1 = count - half0;
  // Two overlapped halves are eligible when both are WMMA-tile sized and one
  // half fits the transport's exchange window; otherwise the INT8 path falls
  // back to the same chunked ExchangePartial the BF16 path uses.
  const bool overlap = use_int8_ar && count >= 256u && half0 >= 128u &&
                       half1 >= 128u &&
                       std::size_t{std::max(half0, half1)} * kTpInt8RowBytes <=
                           comm->MaxPartialBytes();
  // Step 30 Track 4: the fused INT8 epilogue quantizes every row one GEMM
  // produces in a single launch, so it can close the *sequential* all-reduce
  // only when the whole patch packet fits one exchange window; the chunked
  // pack path stays for the larger images.
  const bool fuse_int8_gemm =
      use_int8_ar &&
      std::size_t{count} * kTpInt8RowBytes <= comm->MaxPartialBytes() &&
      impl_->GemmV2Eligible(count, kHidden) &&
      impl_->GemmV2Eligible(count, kHalfHidden) &&
      impl_->GemmV2Eligible(count, ffn_local);

  const bool use_pool = VisionWorkspacePoolEnabled() &&
                        count <= impl_->ws_max_patches;
  Allocation tmp_pixels, tmp_hidden, tmp_work, tmp_normalized, tmp_qkv,
      tmp_attention, tmp_tp_bf16, tmp_tp_int8;
  // The default stream (nullptr) is always synchronized on exception exit, so
  // the pooled buffers are never reused while kernels still write them.
  struct StreamSyncGuard {
    hipStream_t stream;
    bool synced{false};
    ~StreamSyncGuard() {
      if (!synced) (void)hipStreamSynchronize(stream);
    }
  } sync_guard{tp_stream};
  void* pixels_ptr = nullptr;
  void* hidden_ptr = nullptr;
  void* work_ptr = nullptr;
  void* norm_ptr = nullptr;
  void* qkv_ptr = nullptr;
  void* attn_ptr = nullptr;
  void* bf16_ptr = nullptr;
  void* int8_ptr = nullptr;
  if (use_pool) {
    pixels_ptr = impl_->ws_pixels.Ensure(pixels_bytes);
    hidden_ptr = impl_->ws_hidden.Ensure(hidden_bytes);
    work_ptr = impl_->ws_work.Ensure(work_bytes);
    norm_ptr = impl_->ws_normalized.Ensure(norm_bytes);
    qkv_ptr = impl_->ws_qkv.Ensure(qkv_bytes);
    attn_ptr = impl_->ws_attention.Ensure(attn_bytes);
    bf16_ptr = impl_->ws_tp_bf16.Ensure(bf16_bytes);
    if (use_int8_ar) int8_ptr = impl_->ws_tp_int8.Ensure(int8_bytes);
    const std::size_t need_upload =
        std::min<std::size_t>(pixels_bytes, 16ULL << 20);
    if (!impl_->ws_tp_upload || impl_->ws_tp_upload->capacity() < need_upload) {
      impl_->ws_tp_upload =
          std::make_unique<PinnedUpload>(tp_stream, need_upload);
    }
    impl_->ws_tp_upload->Copy(pixels_ptr, image.pixels.data(), pixels_bytes,
                              /*sync_after=*/false);
  } else {
    tmp_pixels = Allocation(pixels_bytes);
    tmp_hidden = Allocation(hidden_bytes);
    tmp_work = Allocation(work_bytes);
    tmp_normalized = Allocation(norm_bytes);
    tmp_qkv = Allocation(qkv_bytes);
    tmp_attention = Allocation(attn_bytes);
    tmp_tp_bf16 = Allocation(bf16_bytes);
    pixels_ptr = tmp_pixels.data;
    hidden_ptr = tmp_hidden.data;
    work_ptr = tmp_work.data;
    norm_ptr = tmp_normalized.data;
    qkv_ptr = tmp_qkv.data;
    attn_ptr = tmp_attention.data;
    bf16_ptr = tmp_tp_bf16.data;
    if (use_int8_ar) {
      tmp_tp_int8 = Allocation(int8_bytes);
      int8_ptr = tmp_tp_int8.data;
    }
    PinnedUpload upload(tp_stream, pixels_bytes);
    upload.Copy(pixels_ptr, image.pixels.data(), pixels_bytes);
  }
  const PtrView pixels{pixels_ptr};
  const PtrView hidden{hidden_ptr};
  const PtrView work{work_ptr};
  const PtrView normalized{norm_ptr};
  const PtrView qkv{qkv_ptr};
  const PtrView attention{attn_ptr};
  const PtrView tp_bf16{bf16_ptr};
  const PtrView tp_int8{int8_ptr};

  const auto grid_for = [](std::uint64_t total) -> unsigned {
    return static_cast<unsigned>((total + kThreads - 1) / kThreads);
  };
  const auto& cfg = impl_->config;
  PatchifyHy4<<<grid_for(std::uint64_t{count} * kPatchDim), kThreads, 0,
                tp_stream>>>(
      pixels.As<std::uint8_t>(), normalized.As<Bf16>(), image.width, pw, count,
      cfg.image_mean[0], cfg.image_mean[1], cfg.image_mean[2],
      cfg.image_std[0], cfg.image_std[1], cfg.image_std[2]);
  impl_->GemmPtr(impl_->weights.at("patch").As<Bf16>(),
                 normalized.As<Bf16>(), hidden.As<float>(), count, kHidden,
                 kPatchDim, tp_stream);
  PatchPositionHy4<<<grid_for(std::uint64_t{count} * kHidden), kThreads, 0,
                     tp_stream>>>(
      hidden.As<float>(), impl_->FloatWeight("v.patch_embd.bias"),
      impl_->FloatWeight("v.position_embd.weight"), ph, pw, count);

  const float eps = impl_->layer_norm_eps;
  const bool use_wmma_pv = impl_->use_wmma_pv;
  const bool use_wmma_v3 = impl_->use_wmma_v3;
  const bool use_wmma_v4 = impl_->use_wmma_v4;
  const bool use_wmma_v5 = impl_->use_wmma_v5;
  const bool use_wmma_v6 = use_wmma_v5 && impl_->step31_attn_v6;
  const bool ln_fuse = impl_->step31_ln_fuse;

  // One BF16 exchange (chunked inside MaxPartialBytes) plus the local+peer+bias
  // add. BF16 has the FP32 exponent range, so the sum can never overflow, and
  // commutative float addition keeps both ranks bit-identical.
  const auto allreduce_bias_residual = [&](const float* partial_f32,
                                           const float* bias) {
    const std::uint64_t total_elems = std::uint64_t{count} * kHidden;
    const std::size_t total_bytes = total_elems * sizeof(Bf16);
    PackF32ToBf16Hy4<<<grid_for(total_elems), kThreads, 0, tp_stream>>>(
        partial_f32, tp_bf16.As<Bf16>(), total_elems);
    const std::size_t max_chunk =
        (static_cast<std::size_t>(comm->MaxPartialBytes()) / 4u) * 4u;
    if (max_chunk == 0u) {
      throw std::runtime_error("hy4 vision TP2 exchange window is zero");
    }
    for (std::size_t off = 0; off < total_bytes; off += max_chunk) {
      const std::size_t chunk_bytes =
          std::min(max_chunk, total_bytes - off);
      const std::uint64_t elem_off = off / sizeof(Bf16);
      const std::uint64_t chunk_elems = chunk_bytes / sizeof(Bf16);
      std::string error;
      const float* peer = comm->ExchangePartial(
          reinterpret_cast<const float*>(tp_bf16.As<Bf16>() + elem_off),
          chunk_bytes, tp_stream, &error);
      if (peer == nullptr) {
        throw std::runtime_error("hy4 vision TP2 exchange failed: " + error);
      }
      // Queued on tp_stream before the next exchange reuses the window.
      AddBf16PairBiasResidualHy4<kHidden><<<grid_for(chunk_elems), kThreads, 0,
                                            tp_stream>>>(
          hidden.As<float>(), tp_bf16.As<Bf16>() + elem_off,
          reinterpret_cast<const Bf16*>(peer), bias, elem_off, chunk_elems);
    }
  };

  // Step 26: the INT8 form of the same collective. `pack_int8` quantizes whole
  // patch rows into the pooled packet buffer and `add_int8_pair` dequantizes
  // local + peer with the packet's own F32 scales before following the Step 25
  // addition order, so both ranks stay bit-identical. The sequential fallback
  // chunks at the transport window exactly like the BF16 path; the overlapped
  // pipeline below drives the same two kernels through two disjoint halves.
  const auto pack_int8 = [&](const float* partial_f32, std::uint8_t* packets,
                             unsigned patches) {
    PackF32ToInt8Group64Hy4<<<patches, 18 * 32, 0, tp_stream>>>(partial_f32,
                                                                packets);
  };
  const auto add_int8_pair = [&](const std::uint8_t* local_packets,
                                 const std::uint8_t* peer_packets,
                                 const float* bias, std::uint64_t patch_off,
                                 unsigned patches) {
    const std::uint64_t elems = std::uint64_t{patches} * kHidden;
    AddInt8PairBiasResidualHy4<kHidden>
        <<<grid_for(elems), kThreads, 0, tp_stream>>>(
            hidden.As<float>(), local_packets, peer_packets, bias,
            patch_off * kHidden, elems);
  };
  // Step 31 Track 2A-2: the fused form of add_int8_pair plus the following
  // LayerNorm. Each block owns one patch row, so per-row normalization is exact
  // even when the exchange above chunks the patch range.
  const auto add_int8_pair_ln = [&](const std::uint8_t* local_packets,
                                    const std::uint8_t* peer_packets,
                                    const float* bias,
                                    const std::string& ln_weight_name,
                                    const std::string& ln_bias_name,
                                    unsigned patch_off, unsigned patches) {
    AddInt8PairBiasResidualLayerNormHy4<<<patches, kThreads, 0, tp_stream>>>(
        hidden.As<float>(), normalized.As<Bf16>(), local_packets, peer_packets,
        bias, impl_->FloatWeight(ln_weight_name),
        impl_->FloatWeight(ln_bias_name), patch_off, eps);
  };
  const auto int8_allreduce_bias_residual =
      [&](const float* partial_f32, const float* bias,
          const std::string* ln_weight_name = nullptr,
          const std::string* ln_bias_name = nullptr) {
        const std::size_t window_patches =
            comm->MaxPartialBytes() / kTpInt8RowBytes;
        if (window_patches == 0u) {
          throw std::runtime_error(
              "hy4 vision TP2 INT8 exchange window is smaller than one patch");
        }
        for (unsigned off = 0; off < count;) {
          const unsigned chunk = static_cast<unsigned>(
              std::min<std::size_t>(window_patches, std::size_t{count - off}));
          std::uint8_t* packets =
              tp_int8.As<std::uint8_t>() +
              std::size_t{off} * kTpInt8RowBytes;
          pack_int8(partial_f32 + std::size_t{off} * kHidden, packets,
                    chunk);
          std::string error;
          const float* peer = comm->ExchangePartial(
              reinterpret_cast<const float*>(packets),
              std::size_t{chunk} * kTpInt8RowBytes, tp_stream, &error);
          if (peer == nullptr) {
            throw std::runtime_error("hy4 vision TP2 INT8 exchange failed: " +
                                     error);
          }
          if (ln_weight_name != nullptr) {
            add_int8_pair_ln(packets, reinterpret_cast<const std::uint8_t*>(peer),
                             bias, *ln_weight_name, *ln_bias_name, off,
                             chunk);
          } else {
            add_int8_pair(packets, reinterpret_cast<const std::uint8_t*>(peer),
                          bias, off, chunk);
          }
          off += chunk;
        }
      };

  // Step 30 Track 4: the fused INT8 GEMM already emitted the packets, so only
  // the exchange and the dequantizing add remain. Only reached when the whole
  // packet row range travels in one window (see fuse_int8_gemm).
  const auto int8_allreduce_packed =
      [&](const float* bias, const std::string* ln_weight_name = nullptr,
          const std::string* ln_bias_name = nullptr) {
        std::uint8_t* const packets = tp_int8.As<std::uint8_t>();
        std::string error;
        const float* peer = comm->ExchangePartial(
            reinterpret_cast<const float*>(packets),
            std::size_t{count} * kTpInt8RowBytes, tp_stream, &error);
        if (peer == nullptr) {
          throw std::runtime_error("hy4 vision TP2 INT8 exchange failed: " +
                                   error);
        }
        if (ln_weight_name != nullptr) {
          add_int8_pair_ln(packets, reinterpret_cast<const std::uint8_t*>(peer),
                           bias, *ln_weight_name, *ln_bias_name, 0u, count);
        } else {
          add_int8_pair(packets, reinterpret_cast<const std::uint8_t*>(peer),
                        bias, 0u, count);
        }
      };

  // Step 26: every StartPartial must be matched by exactly one FinishPartial or
  // the communicator poisons the whole operation scope, so the guard drains an
  // exchange that an exception unwinds through.
  struct PartialGuard {
    qwen38_flash_next::rocm::Communicator* comm{nullptr};
    bool in_flight{false};
    std::size_t bytes{0};
    ~PartialGuard() {
      if (in_flight && comm != nullptr) {
        std::string error;
        (void)comm->FinishPartial(bytes, &error);
      }
    }
  } partial_guard{comm};
  const auto start_partial = [&](const std::uint8_t* packets,
                                 unsigned patches) {
    std::string error;
    const std::size_t bytes = std::size_t{patches} * kTpInt8RowBytes;
    if (!comm->StartPartial(reinterpret_cast<const float*>(packets), bytes,
                            tp_stream, &error)) {
      throw std::runtime_error("hy4 vision TP2 INT8 overlap start failed: " +
                               error);
    }
    partial_guard.in_flight = true;
    partial_guard.bytes = bytes;
  };
  const auto finish_partial = [&](unsigned patches) -> const std::uint8_t* {
    const std::size_t bytes = std::size_t{patches} * kTpInt8RowBytes;
    std::string error;
    const float* peer = comm->FinishPartial(bytes, &error);
    partial_guard.in_flight = false;
    if (peer == nullptr) {
      throw std::runtime_error("hy4 vision TP2 INT8 overlap finish failed: " +
                               error);
    }
    return reinterpret_cast<const std::uint8_t*>(peer);
  };
  const auto run_ln = [&](const std::string& weight, const std::string& bias,
                          unsigned off, unsigned patches) {
    const float* const input = hidden.As<float>() + std::size_t{off} * kHidden;
    Bf16* const output =
        normalized.As<Bf16>() + std::size_t{off} * kHidden;
    if (ln_fuse) {
      LayerNormRegHy4<<<patches, kThreads, 0, tp_stream>>>(
          input, output, impl_->FloatWeight(weight), impl_->FloatWeight(bias),
          eps);
    } else {
      LayerNormHy4<<<patches, kThreads, 0, tp_stream>>>(
          input, output, impl_->FloatWeight(weight), impl_->FloatWeight(bias),
          kHidden, eps);
    }
  };

  if (!overlap) {
    bool ln1_fused = false;
    for (unsigned layer = 0; layer < kLayers; ++layer) {
      const auto prefix = "v.blk." + std::to_string(layer) + ".";
      if (!ln1_fused) {
        run_ln(prefix + "ln1.weight", prefix + "ln1.bias", 0u, count);
      }
      ln1_fused = false;
      const auto* const qkv_w =
          impl_->tp_weights.at(prefix + "tp_qkv.weight").As<Bf16>();
      const float* const qkv_b =
          impl_->tp_weights.at(prefix + "tp_qkv.bias").As<float>();
      auto* q = qkv.As<Bf16>();
      auto* k = q + std::size_t{count} * kHalfHidden;
      auto* v = k + std::size_t{count} * kHalfHidden;
      if (!impl_->GemmQkvSplitBf16V2(qkv_w, normalized.As<Bf16>(), q, qkv_b,
                                     count, 3 * kHalfHidden, kHidden, count,
                                     0u, tp_stream)) {
        if (!impl_->GemmPlainV2(qkv_w, normalized.As<Bf16>(), work.As<float>(),
                                count, 3 * kHalfHidden, kHidden, tp_stream)) {
          impl_->GemmPtr(qkv_w, normalized.As<Bf16>(), work.As<float>(), count,
                         3 * kHalfHidden, kHidden, tp_stream);
        }
        QkvSplitHalfHy4<<<grid_for(std::uint64_t{count} * kHalfHidden),
                          kThreads, 0, tp_stream>>>(
            work.As<float>(), qkv_b, q, k, v, count, 0u, count);
      }
      if (use_wmma_v6) {
        FusedAttentionHy4WmmaV6<kHalfHidden>
            <<<dim3((count + kV4Queries - 1) / kV4Queries, kHalfHeads),
               kV4Threads, 0, tp_stream>>>(q, k, v, attention.As<Bf16>(),
                                           count);
      } else if (use_wmma_v5) {
        FusedAttentionHy4WmmaV5<kHalfHidden>
            <<<dim3((count + kV4Queries - 1) / kV4Queries, kHalfHeads),
               kV4Threads, 0, tp_stream>>>(q, k, v, attention.As<Bf16>(),
                                           count);
      } else if (use_wmma_v4) {
        FusedAttentionHy4WmmaV4<kHalfHidden>
            <<<dim3((count + kV4Queries - 1) / kV4Queries, kHalfHeads),
               kV4Threads, 0, tp_stream>>>(q, k, v, attention.As<Bf16>(),
                                           count);
      } else if (use_wmma_v3) {
        FusedAttentionHy4WmmaV3<kHalfHidden>
            <<<dim3((count + kV3Queries - 1) / kV3Queries, kHalfHeads),
               kV3Threads, 0, tp_stream>>>(q, k, v, attention.As<Bf16>(),
                                           count);
      } else if (use_wmma_pv) {
        FusedAttentionHy4Wmma<kHalfHidden>
            <<<dim3((count + 63) / 64, kHalfHeads), 128, 0, tp_stream>>>(
                q, k, v, attention.As<Bf16>(), count);
      } else {
        FusedAttentionHy4<kHalfHidden>
            <<<dim3((count + 127) / 128, kHalfHeads), 256, 0, tp_stream>>>(
                q, k, v, attention.As<Bf16>(), count);
      }
      // Step 30 Track 4: one fused GEMM into the INT8 packet instead of
      // GEMM(work) + PackF32ToInt8Group64Hy4, with bit-identical int8 bytes and
      // scales (the epilogue runs PackF32ToInt8Group64Hy4's arithmetic exactly).
      const auto* const attn_out_w =
          impl_->tp_weights.at(prefix + "tp_attn_out.weight").As<Bf16>();
      const float* const attn_out_bias =
          impl_->FloatWeight(prefix + "attn_out.bias");
      const bool fuse_ln_ar = ln_fuse && use_int8_ar;
      const bool fuse_attn_ln2 = fuse_ln_ar;
      if (fuse_int8_gemm &&
          impl_->GemmInt8Group64V2(attn_out_w, attention.As<Bf16>(),
                                   tp_int8.As<std::uint8_t>(), count,
                                   kHalfHidden, tp_stream)) {
        if (fuse_attn_ln2) {
          const std::string ln2_w = prefix + "ln2.weight";
          const std::string ln2_b = prefix + "ln2.bias";
          int8_allreduce_packed(attn_out_bias, &ln2_w, &ln2_b);
        } else {
          int8_allreduce_packed(attn_out_bias);
        }
      } else {
        impl_->GemmPtr(attn_out_w, attention.As<Bf16>(), work.As<float>(),
                       count, kHidden, kHalfHidden, tp_stream);
        if (use_int8_ar) {
          if (fuse_attn_ln2) {
            const std::string ln2_w = prefix + "ln2.weight";
            const std::string ln2_b = prefix + "ln2.bias";
            int8_allreduce_bias_residual(work.As<float>(), attn_out_bias,
                                         &ln2_w, &ln2_b);
          } else {
            int8_allreduce_bias_residual(work.As<float>(), attn_out_bias);
          }
        } else {
          allreduce_bias_residual(work.As<float>(), attn_out_bias);
        }
      }
      if (!fuse_attn_ln2) {
        run_ln(prefix + "ln2.weight", prefix + "ln2.bias", 0u, count);
      }
      // Step 30 Track 4: the tanh-GELU ffn_up epilogue writes its BF16
      // activation into the workspace instead of `normalized`, which is also the
      // GEMM input (an in-place launch would race across blocks). That only
      // works while ffn_down fuses into the packet buffer as well, so the pair
      // is dispatched together under fuse_int8_gemm's shape guards.
      const float* const ffn_up_bias =
          impl_->FloatWeight(prefix + "ffn_up.bias") + ffn_off;
      const float* const ffn_down_bias =
          impl_->FloatWeight(prefix + "ffn_down.bias");
      const bool fuse_next_ln1 = fuse_ln_ar && layer + 1 < kLayers;
      if (fuse_int8_gemm) {
        impl_->GemmGeluBf16V2(
            impl_->weights.at(prefix + "ffn_up.weight").As<Bf16>() +
                std::size_t{ffn_off} * kHidden,
            normalized.As<Bf16>(), work.As<Bf16>(), ffn_up_bias, count,
            ffn_local, kHidden, tp_stream);
        impl_->GemmInt8Group64V2(
            impl_->tp_weights.at(prefix + "tp_ffn_down.weight").As<Bf16>(),
            work.As<Bf16>(), tp_int8.As<std::uint8_t>(), count, ffn_local,
            tp_stream);
        if (fuse_next_ln1) {
          const std::string next = "v.blk." + std::to_string(layer + 1) + ".";
          const std::string next_w = next + "ln1.weight";
          const std::string next_b = next + "ln1.bias";
          int8_allreduce_packed(ffn_down_bias, &next_w, &next_b);
          ln1_fused = true;
        } else {
          int8_allreduce_packed(ffn_down_bias);
        }
      } else {
        impl_->GemmPtr(impl_->weights.at(prefix + "ffn_up.weight").As<Bf16>() +
                           std::size_t{ffn_off} * kHidden,
                       normalized.As<Bf16>(), work.As<float>(), count,
                       ffn_local, kHidden, tp_stream);
        ActivateHy4<<<grid_for(std::uint64_t{count} * ffn_local), kThreads, 0,
                      tp_stream>>>(
            work.As<float>(), ffn_up_bias, normalized.As<Bf16>(),
            std::uint64_t{count} * ffn_local, ffn_local, true);
        impl_->GemmPtr(
            impl_->tp_weights.at(prefix + "tp_ffn_down.weight").As<Bf16>(),
            normalized.As<Bf16>(), work.As<float>(), count, kHidden, ffn_local,
            tp_stream);
        if (use_int8_ar) {
          if (fuse_next_ln1) {
            const std::string next =
                "v.blk." + std::to_string(layer + 1) + ".";
            const std::string next_w = next + "ln1.weight";
            const std::string next_b = next + "ln1.bias";
            int8_allreduce_bias_residual(work.As<float>(), ffn_down_bias,
                                         &next_w, &next_b);
            ln1_fused = true;
          } else {
            int8_allreduce_bias_residual(work.As<float>(), ffn_down_bias);
          }
        } else {
          allreduce_bias_residual(work.As<float>(), ffn_down_bias);
        }
      }
    }
  } else {
    // Step 26: two-half overlapped pipeline. Both halves are disjoint slices of
    // one INT8 packet allocation, so packing `half1` never touches the bytes of
    // an in-flight `half0` exchange, and the add that reads the peer's window is
    // always queued before the next StartPartial (stricter than the communicator
    // requires). Every layer therefore hides one all-reduce per projection
    // behind real GPU work on the other half.
    auto* const packets = tp_int8.As<std::uint8_t>();
    std::uint8_t* const packets0 = packets;
    std::uint8_t* const packets1 =
        packets + std::size_t{half0} * kTpInt8RowBytes;
    auto* const q = qkv.As<Bf16>();
    auto* const k = q + std::size_t{count} * kHalfHidden;
    auto* const v = k + std::size_t{count} * kHalfHidden;
    const std::string last_prefix =
        "v.blk." + std::to_string(kLayers - 1) + ".";
    const auto add_ln = [&](const std::uint8_t* local_packets,
                            const std::uint8_t* peer_packets,
                            const float* bias,
                            const std::string& ln_weight_name,
                            const std::string& ln_bias_name, unsigned off,
                            unsigned patches) {
      add_int8_pair_ln(local_packets, peer_packets, bias, ln_weight_name,
                       ln_bias_name, off, patches);
    };
    const auto run_qkv = [&](const std::string& prefix, unsigned off,
                             unsigned patches) {
      const auto* const qkv_w =
          impl_->tp_weights.at(prefix + "tp_qkv.weight").As<Bf16>();
      const auto* const qkv_in =
          normalized.As<Bf16>() + std::size_t{off} * kHidden;
      const float* const qkv_b =
          impl_->tp_weights.at(prefix + "tp_qkv.bias").As<float>();
      if (!impl_->GemmQkvSplitBf16V2(qkv_w, qkv_in, q, qkv_b, patches,
                                     3 * kHalfHidden, kHidden, count, off,
                                     tp_stream)) {
        auto* const qkv_out =
            work.As<float>() + std::size_t{off} * 3 * kHalfHidden;
        if (!impl_->GemmPlainV2(qkv_w, qkv_in, qkv_out, patches,
                                3 * kHalfHidden, kHidden, tp_stream)) {
          impl_->GemmPtr(qkv_w, qkv_in, qkv_out, patches, 3 * kHalfHidden,
                         kHidden, tp_stream);
        }
        QkvSplitHalfHy4<<<grid_for(std::uint64_t{patches} * kHalfHidden),
                          kThreads, 0, tp_stream>>>(
            qkv_out, qkv_b, q, k, v, count, off, patches);
      }
    };
    const auto run_attention = [&]() {
      if (use_wmma_v6) {
        FusedAttentionHy4WmmaV6<kHalfHidden>
            <<<dim3((count + kV4Queries - 1) / kV4Queries, kHalfHeads),
               kV4Threads, 0, tp_stream>>>(q, k, v, attention.As<Bf16>(),
                                           count);
      } else if (use_wmma_v5) {
        FusedAttentionHy4WmmaV5<kHalfHidden>
            <<<dim3((count + kV4Queries - 1) / kV4Queries, kHalfHeads),
               kV4Threads, 0, tp_stream>>>(q, k, v, attention.As<Bf16>(),
                                           count);
      } else if (use_wmma_v4) {
        FusedAttentionHy4WmmaV4<kHalfHidden>
            <<<dim3((count + kV4Queries - 1) / kV4Queries, kHalfHeads),
               kV4Threads, 0, tp_stream>>>(q, k, v, attention.As<Bf16>(),
                                           count);
      } else if (use_wmma_v3) {
        FusedAttentionHy4WmmaV3<kHalfHidden>
            <<<dim3((count + kV3Queries - 1) / kV3Queries, kHalfHeads),
               kV3Threads, 0, tp_stream>>>(q, k, v, attention.As<Bf16>(),
                                           count);
      } else if (use_wmma_pv) {
        FusedAttentionHy4Wmma<kHalfHidden>
            <<<dim3((count + 63) / 64, kHalfHeads), 128, 0, tp_stream>>>(
                q, k, v, attention.As<Bf16>(), count);
      } else {
        FusedAttentionHy4<kHalfHidden>
            <<<dim3((count + 127) / 128, kHalfHeads), 256, 0, tp_stream>>>(
                q, k, v, attention.As<Bf16>(), count);
      }
    };
    const auto run_attn_out = [&](const std::string& prefix, unsigned off,
                                  unsigned patches, std::uint8_t* dst) {
      const auto* const attn_out_w =
          impl_->tp_weights.at(prefix + "tp_attn_out.weight").As<Bf16>();
      const auto* const attn_in =
          attention.As<Bf16>() + std::size_t{off} * kHalfHidden;
      // Step 30 Track 4: one fused GEMM that quantizes straight into this half's
      // packet slice, replacing GEMM(work) + pack_int8.
      if (impl_->GemmInt8Group64V2(attn_out_w, attn_in, dst, patches,
                                   kHalfHidden, tp_stream)) {
        return;
      }
      impl_->GemmPtr(attn_out_w, attn_in,
                     work.As<float>() + std::size_t{off} * kHidden, patches,
                     kHidden, kHalfHidden, tp_stream);
      pack_int8(work.As<float>() + std::size_t{off} * kHidden, dst, patches);
    };
    const auto run_ffn = [&](const std::string& prefix, unsigned off,
                             unsigned patches, std::uint8_t* dst,
                             bool skip_ln2) {
      if (!skip_ln2) {
        run_ln(prefix + "ln2.weight", prefix + "ln2.bias", off, patches);
      }
      const auto* const ffn_up_w =
          impl_->weights.at(prefix + "ffn_up.weight").As<Bf16>() +
          std::size_t{ffn_off} * kHidden;
      const auto* const ffn_down_w =
          impl_->tp_weights.at(prefix + "tp_ffn_down.weight").As<Bf16>();
      const float* const ffn_up_bias =
          impl_->FloatWeight(prefix + "ffn_up.bias") + ffn_off;
      // Step 30 Track 4: ffn_up's tanh GELU lands in the workspace viewed as
      // BF16 (per-half slice, so the two halves stay disjoint), because
      // `normalized` is ffn_up's own input; ffn_down then quantizes straight
      // into this half's packet slice. Both are dispatched together so the
      // intermediate can never be read by the F32 fallback.
      auto* const activation =
          work.As<Bf16>() + std::size_t{off} * ffn_local;
      if (impl_->GemmV2Eligible(patches, kHidden) &&
          impl_->GemmV2Eligible(patches, ffn_local)) {
        impl_->GemmGeluBf16V2(ffn_up_w,
                              normalized.As<Bf16>() + std::size_t{off} * kHidden,
                              activation, ffn_up_bias, patches, ffn_local,
                              kHidden, tp_stream);
        impl_->GemmInt8Group64V2(ffn_down_w, activation, dst, patches,
                                 ffn_local, tp_stream);
        return;
      }
      impl_->GemmPtr(ffn_up_w,
                     normalized.As<Bf16>() + std::size_t{off} * kHidden,
                     work.As<float>() + std::size_t{off} * ffn_local, patches,
                     ffn_local, kHidden, tp_stream);
      ActivateHy4<<<grid_for(std::uint64_t{patches} * ffn_local), kThreads, 0,
                    tp_stream>>>(
          work.As<float>() + std::size_t{off} * ffn_local, ffn_up_bias,
          normalized.As<Bf16>() + std::size_t{off} * ffn_local,
          std::uint64_t{patches} * ffn_local, ffn_local, true);
      impl_->GemmPtr(ffn_down_w,
                     normalized.As<Bf16>() + std::size_t{off} * ffn_local,
                     work.As<float>() + std::size_t{off} * kHidden, patches,
                     kHidden, ffn_local, tp_stream);
      pack_int8(work.As<float>() + std::size_t{off} * kHidden, dst, patches);
    };

    for (unsigned layer = 0; layer < kLayers; ++layer) {
      const auto prefix = "v.blk." + std::to_string(layer) + ".";
      if (layer == 0) {
        run_ln(prefix + "ln1.weight", prefix + "ln1.bias", 0u, count);
        run_qkv(prefix, 0u, count);
      } else {
        // This layer's LN1+QKV for half0 ran while the previous layer's
        // ffn_down half1 partial was in flight; close that exchange first.
        const auto previous =
            "v.blk." + std::to_string(layer - 1) + ".";
        if (ln_fuse) {
          add_ln(packets1, finish_partial(half1),
                 impl_->FloatWeight(previous + "ffn_down.bias"),
                 prefix + "ln1.weight", prefix + "ln1.bias", half0, half1);
        } else {
          add_int8_pair(packets1, finish_partial(half1),
                        impl_->FloatWeight(previous + "ffn_down.bias"),
                        std::uint64_t{half0}, half1);
          run_ln(prefix + "ln1.weight", prefix + "ln1.bias", half0, half1);
        }
        run_qkv(prefix, half0, half1);
      }
      run_attention();
      // attn_out: compute+pack half0, start its exchange, then compute+pack
      // half1 while half0 travels.
      run_attn_out(prefix, 0u, half0, packets0);
      start_partial(packets0, half0);
      run_attn_out(prefix, half0, half1, packets1);
      if (ln_fuse) {
        add_ln(packets0, finish_partial(half0),
               impl_->FloatWeight(prefix + "attn_out.bias"),
               prefix + "ln2.weight", prefix + "ln2.bias", 0u, half0);
      } else {
        add_int8_pair(packets0, finish_partial(half0),
                      impl_->FloatWeight(prefix + "attn_out.bias"), 0u, half0);
      }
      start_partial(packets1, half1);
      // The whole FFN for half0 runs while attn_out half1 travels: `work` and
      // `normalized` for half0 are free because half1's attention output was
      // already packed into the disjoint upper half of the packet buffer.
      run_ffn(prefix, 0u, half0, packets0, ln_fuse);
      if (ln_fuse) {
        add_ln(packets1, finish_partial(half1),
               impl_->FloatWeight(prefix + "attn_out.bias"),
               prefix + "ln2.weight", prefix + "ln2.bias", half0, half1);
      } else {
        add_int8_pair(packets1, finish_partial(half1),
                      impl_->FloatWeight(prefix + "attn_out.bias"),
                      std::uint64_t{half0}, half1);
      }
      start_partial(packets0, half0);
      // The FFN for half1 runs while ffn_down half0 travels.
      run_ffn(prefix, half0, half1, packets1, ln_fuse);
      if (ln_fuse && layer + 1 < kLayers) {
        const auto next = "v.blk." + std::to_string(layer + 1) + ".";
        add_ln(packets0, finish_partial(half0),
               impl_->FloatWeight(prefix + "ffn_down.bias"),
               next + "ln1.weight", next + "ln1.bias", 0u, half0);
        start_partial(packets1, half1);
        // Prefetch the next layer's QKV for half0 while ffn_down half1
        // travels; hidden[0, half0) is final and both are disjoint from what
        // the in-flight exchange reads.
        run_qkv(next, 0u, half0);
      } else {
        add_int8_pair(packets0, finish_partial(half0),
                      impl_->FloatWeight(prefix + "ffn_down.bias"), 0u, half0);
        start_partial(packets1, half1);
        if (layer + 1 < kLayers) {
          // Prefetch the next layer's LN1+QKV for half0 while ffn_down half1
          // travels.
          const auto next = "v.blk." + std::to_string(layer + 1) + ".";
          run_ln(next + "ln1.weight", next + "ln1.bias", 0u, half0);
          run_qkv(next, 0u, half0);
        }
      }
    }
    add_int8_pair(packets1, finish_partial(half1),
                  impl_->FloatWeight(last_prefix + "ffn_down.bias"),
                  std::uint64_t{half0}, half1);
  }

  Merge2x2RmsNormHy4<<<count, kThreads, 0, tp_stream>>>(
      hidden.As<float>(), impl_->FloatWeight("mm.pre_norm.weight"),
      normalized.As<Bf16>(), pw, ow, eps);
  // Step 30 Track 4: fuse the mm.0 erf-GELU epilogue, writing it into the QKV
  // workspace (count * 3 * kHalfHidden BF16 = count * 1,728 BF16, and
  // count = 4 * merged, so it always covers merged * kMergeHidden BF16) because
  // `normalized` is mm.0's own input. `qkv` is dead after the last layer.
  // Step 31 Track 2A-3: row-parallel merger projector. When both halves of the
  // merged token count fit one exchange window and are WMMA tile sized, each
  // rank computes only its own half of mm.0 + mm.2 and the exact FP32 output
  // rows are exchanged back, producing bit-identical work rows on both ranks.
  const bool merger_tp2 =
      impl_->step31_merger_tp2 && merged >= 256u && (merged % 2u) == 0u &&
      comm->MaxPartialBytes() >=
          std::size_t{impl_->output_width} * sizeof(float);
  if (merger_tp2) {
    const unsigned half_merged = merged / 2u;
    const unsigned my_row_off = (rank == 0u) ? 0u : half_merged;
    const unsigned peer_row_off = (rank == 0u) ? half_merged : 0u;
    const Bf16* const norm_rows =
        normalized.As<Bf16>() + std::size_t{my_row_off} * kMergeHidden;
    auto* const fused = qkv.As<Bf16>();
    if (!impl_->GemmErfGeluBf16V2(
            impl_->weights.at("mm.0.weight").As<Bf16>(), norm_rows, fused,
            impl_->FloatWeight("mm.0.bias"), half_merged, kMergeHidden,
            kMergeHidden, tp_stream)) {
      impl_->GemmPtr(impl_->weights.at("mm.0.weight").As<Bf16>(), norm_rows,
                     work.As<float>(), half_merged, kMergeHidden, kMergeHidden,
                     tp_stream);
      ActivateHy4<<<grid_for(std::uint64_t{half_merged} * kMergeHidden),
                    kThreads, 0, tp_stream>>>(
          work.As<float>(), impl_->FloatWeight("mm.0.bias"), fused,
          std::uint64_t{half_merged} * kMergeHidden, kMergeHidden, false);
    }
    float* const mm2_out =
        work.As<float>() + std::size_t{my_row_off} * impl_->output_width;
    if (!impl_->GemmPlainV2(impl_->weights.at("mm.2.weight").As<Bf16>(), fused,
                            mm2_out, half_merged, impl_->output_width,
                            kMergeHidden, tp_stream)) {
      impl_->GemmPtr(impl_->weights.at("mm.2.weight").As<Bf16>(), fused,
                     mm2_out, half_merged, impl_->output_width, kMergeHidden,
                     tp_stream);
    }
    const std::size_t row_bytes =
        std::size_t{impl_->output_width} * sizeof(float);
    const unsigned max_chunk_rows =
        static_cast<unsigned>(comm->MaxPartialBytes() / row_bytes);
    for (unsigned off = 0; off < half_merged; off += max_chunk_rows) {
      const unsigned chunk = std::min(max_chunk_rows, half_merged - off);
      std::string error;
      const float* peer = comm->ExchangePartial(
          work.As<float>() +
              std::size_t{my_row_off + off} * impl_->output_width,
          std::size_t{chunk} * row_bytes, tp_stream, &error);
      if (peer == nullptr) {
        throw std::runtime_error("hy4 vision TP2 merger exchange failed: " +
                                 error);
      }
      Check(hipMemcpyAsync(
          work.As<float>() +
              std::size_t{peer_row_off + off} * impl_->output_width,
          peer, std::size_t{chunk} * row_bytes, hipMemcpyDeviceToDevice,
          tp_stream));
    }
  } else {
    const Bf16* merge_activation = normalized.As<Bf16>();
    {
      auto* const fused = qkv.As<Bf16>();
      if (impl_->GemmErfGeluBf16V2(impl_->weights.at("mm.0.weight").As<Bf16>(),
                                   normalized.As<Bf16>(), fused,
                                   impl_->FloatWeight("mm.0.bias"), merged,
                                   kMergeHidden, kMergeHidden, tp_stream)) {
        merge_activation = fused;
      } else {
        impl_->GemmPtr(impl_->weights.at("mm.0.weight").As<Bf16>(),
                       normalized.As<Bf16>(), work.As<float>(), merged,
                       kMergeHidden, kMergeHidden, tp_stream);
        ActivateHy4<<<grid_for(std::uint64_t{merged} * kMergeHidden), kThreads,
                      0, tp_stream>>>(
            work.As<float>(), impl_->FloatWeight("mm.0.bias"),
            normalized.As<Bf16>(), std::uint64_t{merged} * kMergeHidden,
            kMergeHidden, false);
      }
    }
    if (!impl_->GemmPlainV2(impl_->weights.at("mm.2.weight").As<Bf16>(),
                            merge_activation, work.As<float>(), merged,
                            impl_->output_width, kMergeHidden, tp_stream)) {
      impl_->GemmPtr(impl_->weights.at("mm.2.weight").As<Bf16>(),
                     merge_activation, work.As<float>(), merged,
                     impl_->output_width, kMergeHidden, tp_stream);
    }
  }

  auto embedding = std::shared_ptr<Embedding>(new Embedding);
  embedding->rows_ = out_rows;
  embedding->width_ = impl_->output_width;
  Check(hipMalloc(&embedding->data_,
                  std::size_t{out_rows} * embedding->width_ * sizeof(float)));
  AppendNewlineHy4<<<grid_for(std::uint64_t{out_rows} * embedding->width_),
                     kThreads, 0, tp_stream>>>(
      work.As<float>(), impl_->FloatWeight("mm.2.bias"),
      impl_->FloatWeight("v.image_newline"), embedding->data_, ow, oh,
      embedding->width_);
  Check(hipGetLastError());
  Check(hipStreamSynchronize(tp_stream));
  sync_guard.synced = true;
  if (VisionEmbedCacheEnabled()) {
    impl_->EmbedCacheStore(impl_->EmbedKey(image, /*use_tp2=*/true, use_int8_ar),
                           embedding,
                           std::size_t{out_rows} * embedding->width_ *
                               sizeof(float));
  }
  return embedding;
}

}  // namespace gufo::models::hy4_flash
