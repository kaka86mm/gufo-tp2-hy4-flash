#ifndef GUFO_MODELS_HY4_FLASH_VISION_ENCODER_HPP_
#define GUFO_MODELS_HY4_FLASH_VISION_ENCODER_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "src/core/image.hpp"
#include "src/models/hy4_flash/vision_prompt.hpp"

namespace gufo::models::qwen38_flash_next::rocm {
class Communicator;
}  // namespace gufo::models::qwen38_flash_next::rocm

namespace gufo::models::hy4_flash {

/// Resident GPU vision encoder (SigLIP ViT + 2x2 RMSNorm-MLP adapter + newline)
/// loaded from a `mmproj-Hy4-flash-bf16.gguf` sidecar.
class Hy4VisionEncoder {
 public:
  class Embedding {
   public:
    Embedding() = default;
    ~Embedding();
    Embedding(const Embedding&) = delete;
    Embedding& operator=(const Embedding&) = delete;

    [[nodiscard]] const float* data() const noexcept { return data_; }
    /// Writable device pointer, for buffers built by AllocateEmbedding().
    [[nodiscard]] float* mutable_data() noexcept { return data_; }
    [[nodiscard]] std::uint32_t rows() const noexcept { return rows_; }
    [[nodiscard]] std::uint32_t width() const noexcept { return width_; }

   private:
    friend class Hy4VisionEncoder;
    float* data_{nullptr};
    std::uint32_t rows_{0};
    std::uint32_t width_{0};
  };

  using Observer =
      std::function<void(const std::string&, const std::vector<float>&)>;

  /// `max_pixels` overrides the sidecar's `clip.vision.image_max_pixels` when
  /// non-zero: it decides how many tokens an image costs (one per 32x32
  /// pixels), so raising it trades prefill time for detail.
  Hy4VisionEncoder(const std::filesystem::path& path, std::uint32_t output_width,
                   std::uint32_t max_pixels = 0);
  ~Hy4VisionEncoder();
  Hy4VisionEncoder(const Hy4VisionEncoder&) = delete;
  Hy4VisionEncoder& operator=(const Hy4VisionEncoder&) = delete;

  /// Opens `sidecar` if non-empty, or auto-discovers a matching `hy_v4_flash`
  /// sidecar next to `model_path` or in its parent directory.
  [[nodiscard]] static std::shared_ptr<Hy4VisionEncoder> Open(
      const std::filesystem::path& model_path,
      const std::filesystem::path& sidecar, std::uint32_t output_width,
      std::uint32_t max_pixels = 0);

  [[nodiscard]] const Hy4VisionConfig& config() const noexcept;
  [[nodiscard]] const std::string& identity() const;
  [[nodiscard]] std::size_t ResidentBytes() const noexcept;

  void Upload();
  void PrepareForServing();

  /// Encodes a pre-resized RGB8 image whose width and height are positive
  /// multiples of 32 into `[oh * (ow + 1), output_width]` F32 device embeddings.
  [[nodiscard]] std::shared_ptr<const Embedding> Encode(
      const core::Image& image, const Observer& observer = {});

  /// Allocates an empty writable device Embedding of `[rows, width]` F32
  /// elements for device-to-device population (e.g. TP2 multi-image exchange).
  [[nodiscard]] static std::shared_ptr<Embedding> AllocateEmbedding(
      std::uint32_t rows, std::uint32_t width);

  /// Inserts an already-computed Embedding into the cross-request LRU cache
  /// under the same key that Encode() uses for `image`.
  void CacheEmbedding(const core::Image& image,
                      const std::shared_ptr<const Embedding>& embedding);

  /// Probes the cross-request embedding LRU without encoding. Used on TP2 so
  /// both ranks can lockstep-agree on a cache hit before entering collectives.
  /// `int8_ar_override` names the all-reduce precision the caller will pass to
  /// EncodeTp2() when it is not the one this process would pick (the TP2 ViT
  /// decision vote resolves it for both ranks); the key must match, or the
  /// probe would miss every embedding EncodeTp2() stored.
  [[nodiscard]] std::shared_ptr<const Embedding> LookupEmbedding(
      const core::Image& image, bool tp2 = false,
      std::optional<bool> int8_ar_override = std::nullopt);

  /// Encodes a single large pre-resized RGB8 image in lockstep across two TP2
  /// ranks (8 attention heads/rank, 2160/2144 FFN split, BF16 AllReduce on the
  /// default HIP stream). Falls back to Encode() if comm is null or world != 2.
  /// `int8_ar_override` forces the INT8-overlapped exchange on or off for this
  /// call, so both ranks can run the same mode even when a dispatch toggle is
  /// set asymmetrically.
  [[nodiscard]] std::shared_ptr<const Embedding> EncodeTp2(
      const core::Image& image, qwen38_flash_next::rocm::Communicator* comm,
      std::optional<bool> int8_ar_override = std::nullopt);

  /// Whether this process would run the Step 26 INT8-overlapped TP2 ViT
  /// all-reduce. Callers on both ranks vote it through a collective before
  /// encoding, so an asymmetric dispatch toggle can never desync the pair.
  [[nodiscard]] static bool Tp2Int8ArEnabled();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::hy4_flash

#endif  // GUFO_MODELS_HY4_FLASH_VISION_ENCODER_HPP_
