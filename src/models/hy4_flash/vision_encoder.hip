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
#include <cstring>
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

  void Copy(void* destination, const void* source, std::size_t bytes) {
    auto* out = static_cast<std::byte*>(destination);
    const auto* in = static_cast<const std::byte*>(source);
    for (std::size_t offset = 0; offset < bytes;) {
      const auto count = std::min(capacity_, bytes - offset);
      std::memcpy(data_, in + offset, count);
      Check(hipMemcpyAsync(out + offset, data_, count, hipMemcpyHostToDevice,
                           stream_));
      Check(hipStreamSynchronize(stream_));
      offset += count;
    }
  }

 private:
  static constexpr std::size_t kBytes = 16ULL << 20;
  gufo::hip::HostAllocations allocations_;
  void* data_{nullptr};
  std::size_t capacity_;
  hipStream_t stream_;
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
      output[std::size_t{query} * kHidden + head * kHeadDim + tid % 8 + x * 8] =
          Bf16(accum[y][x] / denominator);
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
  hipStream_t stream{nullptr};
  hipblasHandle_t blas{nullptr};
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
  }

  ~Impl() {
    if (stream != nullptr) (void)hipStreamSynchronize(stream);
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

  void Gemm(const std::string& weight, const Bf16* input, float* output,
            unsigned rows, unsigned out, unsigned in) {
    const auto* w = weights.at(weight).data;
    constexpr float alpha = 1.0F, beta = 0.0F;
    CheckBlas(hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, out, rows, in,
                            &alpha, w, HIP_R_16BF, in, input, HIP_R_16BF, in,
                            &beta, output, HIP_R_32F, out, HIPBLAS_COMPUTE_32F,
                            HIPBLAS_GEMM_DEFAULT));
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
  const auto stream = impl_->stream;
  const unsigned pw = image.width / kPatchSize;
  const unsigned ph = image.height / kPatchSize;
  const unsigned count = pw * ph;
  const unsigned ow = pw / kMergeSize;
  const unsigned oh = ph / kMergeSize;
  const unsigned merged = ow * oh;
  const unsigned out_rows = oh * (ow + 1);

  Allocation pixels(image.pixels.size());
  Allocation hidden(std::size_t{count} * kHidden * sizeof(float));
  Allocation work(std::max(std::size_t{count} * std::max(kFfn, 3 * kHidden),
                           std::size_t{merged} * kMergeHidden) *
                  sizeof(float));
  Allocation normalized(std::max(std::size_t{count} * std::max(kFfn, kPatchDim),
                                 std::size_t{merged} * kMergeHidden) *
                        sizeof(Bf16));
  Allocation qkv(std::size_t{3} * count * kHidden * sizeof(Bf16));
  Allocation attention(std::size_t{count} * kHidden * sizeof(Bf16));
  {
    PinnedUpload upload(stream, image.pixels.size());
    upload.Copy(pixels.data, image.pixels.data(), image.pixels.size());
  }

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
  for (unsigned layer = 0; layer < kLayers; ++layer) {
    const auto prefix = "v.blk." + std::to_string(layer) + ".";
    LayerNormHy4<<<count, kThreads, 0, stream>>>(
        hidden.As<float>(), normalized.As<Bf16>(),
        impl_->FloatWeight(prefix + "ln1.weight"),
        impl_->FloatWeight(prefix + "ln1.bias"), kHidden, eps);
    impl_->Gemm(prefix + "attn_qkv.weight", normalized.As<Bf16>(),
                work.As<float>(), count, 3 * kHidden, kHidden);
    auto* q = qkv.As<Bf16>();
    auto* k = q + std::size_t{count} * kHidden;
    auto* v = k + std::size_t{count} * kHidden;
    QkvSplitHy4<<<grid_for(std::uint64_t{count} * kHidden), kThreads, 0,
                  stream>>>(
        work.As<float>(), impl_->FloatWeight(prefix + "attn_qkv.bias"), q, k, v,
        count);
    FusedAttentionHy4<<<dim3((count + 127) / 128, kHeads), 256, 0, stream>>>(
        q, k, v, attention.As<Bf16>(), count);
    impl_->Gemm(prefix + "attn_out.weight", attention.As<Bf16>(),
                work.As<float>(), count, kHidden, kHidden);
    BiasResidualHy4<<<grid_for(std::uint64_t{count} * kHidden), kThreads, 0,
                      stream>>>(
        hidden.As<float>(), work.As<float>(),
        impl_->FloatWeight(prefix + "attn_out.bias"),
        std::uint64_t{count} * kHidden, kHidden);
    LayerNormHy4<<<count, kThreads, 0, stream>>>(
        hidden.As<float>(), normalized.As<Bf16>(),
        impl_->FloatWeight(prefix + "ln2.weight"),
        impl_->FloatWeight(prefix + "ln2.bias"), kHidden, eps);
    impl_->Gemm(prefix + "ffn_up.weight", normalized.As<Bf16>(),
                work.As<float>(), count, kFfn, kHidden);
    ActivateHy4<<<grid_for(std::uint64_t{count} * kFfn), kThreads, 0, stream>>>(
        work.As<float>(), impl_->FloatWeight(prefix + "ffn_up.bias"),
        normalized.As<Bf16>(), std::uint64_t{count} * kFfn, kFfn, true);
    impl_->Gemm(prefix + "ffn_down.weight", normalized.As<Bf16>(),
                work.As<float>(), count, kHidden, kFfn);
    BiasResidualHy4<<<grid_for(std::uint64_t{count} * kHidden), kThreads, 0,
                      stream>>>(
        hidden.As<float>(), work.As<float>(),
        impl_->FloatWeight(prefix + "ffn_down.bias"),
        std::uint64_t{count} * kHidden, kHidden);
    observe("layer" + std::to_string(layer), hidden.As<float>(),
            std::size_t{count} * kHidden);
  }

  Merge2x2RmsNormHy4<<<count, kThreads, 0, stream>>>(
      hidden.As<float>(), impl_->FloatWeight("mm.pre_norm.weight"),
      normalized.As<Bf16>(), pw, ow, eps);
  impl_->Gemm("mm.0.weight", normalized.As<Bf16>(), work.As<float>(), merged,
              kMergeHidden, kMergeHidden);
  ActivateHy4<<<grid_for(std::uint64_t{merged} * kMergeHidden), kThreads, 0,
                stream>>>(work.As<float>(), impl_->FloatWeight("mm.0.bias"),
                          normalized.As<Bf16>(),
                          std::uint64_t{merged} * kMergeHidden, kMergeHidden,
                          false);
  impl_->Gemm("mm.2.weight", normalized.As<Bf16>(), work.As<float>(), merged,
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
  return embedding;
}

}  // namespace gufo::models::hy4_flash
