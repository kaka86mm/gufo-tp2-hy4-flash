#ifndef GUFO_MODELS_HY4_FLASH_VISION_PROMPT_HPP_
#define GUFO_MODELS_HY4_FLASH_VISION_PROMPT_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "gufo/ext/text.hpp"
#include "src/core/image.hpp"
#include "src/models/hy4_flash/chat_template.hpp"

namespace gufo::models::hy4_flash {

inline constexpr std::string_view kHy4VisionPreprocessingVersion =
    "hy4-image-bicubic-rgb8-bf16-v1";

struct Hy4VisionConfig {
  std::uint32_t patch_size{16};
  std::uint32_t merge_size{2};
  std::uint32_t min_pixels{4096};
  std::uint32_t max_pixels{4194304};
  std::array<float, 3> image_mean{0.5F, 0.5F, 0.5F};
  std::array<float, 3> image_std{0.5F, 0.5F, 0.5F};

  [[nodiscard]] std::uint32_t ResizeFactor() const noexcept {
    return patch_size * merge_size;
  }

  bool operator==(const Hy4VisionConfig&) const = default;
};

struct Hy4ImageGrid {
  std::uint32_t offset{0};  ///< Physical token index of first image-pad token.
  std::uint32_t height{0};  ///< Merged spatial rows (`resized.height / 32`).
  std::uint32_t width{0};   ///< Merged spatial cols + newline (`resized.width / 32 + 1`).

  [[nodiscard]] std::uint64_t TokenCount() const noexcept {
    return std::uint64_t{height} * width;
  }

  bool operator==(const Hy4ImageGrid&) const = default;
};

/// Compact request-owned 3D M-RoPE layout matching HF HYV4Flash & mtmd M-RoPE.
/// Each image spans `height * width` physical tokens (including the trailing
/// learned newline token per row) and advances post-image text position by
/// `max(height, width)`.
struct Hy4RopeLayout {
  std::vector<Hy4ImageGrid> images;

  [[nodiscard]] std::array<std::int32_t, 3> Position(
      std::uint32_t physical) const;
  [[nodiscard]] std::int32_t Delta() const;
  [[nodiscard]] std::uint32_t PrefixLength() const;
  [[nodiscard]] bool ContainsImageToken(std::uint32_t physical) const noexcept;
  void Validate(std::uint32_t max_context) const;

  bool operator==(const Hy4RopeLayout&) const = default;
};

struct Hy4PreparedImage {
  std::shared_ptr<const core::Image> pixels;
  Hy4ImageGrid grid;
  std::array<std::uint8_t, 32> prefix_identity{};
};

struct Hy4VisionPrompt {
  std::vector<ext::TextRunnerToken> tokens;
  std::size_t stable_prefix_tokens{0};
  Hy4RopeLayout rope;
  std::vector<Hy4PreparedImage> images;
  std::vector<std::uint8_t> cache_identity;

  [[nodiscard]] std::span<const std::uint8_t> IdentityForPrefix(
      std::size_t token_count) const;
};

struct Hy4TokenizerAdapter {
  std::function<std::vector<ext::TextRunnerToken>(std::string_view)> encode_raw;
  std::function<std::optional<ext::TextRunnerToken>(std::string_view)>
      find_special;
};

struct Hy4ImageContext final : ext::TextPromptContext {
  std::shared_ptr<const Hy4VisionPrompt> prompt;
};

[[nodiscard]] core::Image ResizeHy4Image(
    const core::Image& image, ext::ChatMessage::ImageDetail detail,
    const Hy4VisionConfig& config);

[[nodiscard]] Hy4VisionPrompt PrepareHy4VisionPrompt(
    const ext::ChatRequest& request, const Hy4ChatDialect& dialect,
    const Hy4TokenizerAdapter& tokenizer, const Hy4VisionConfig& vision_config,
    std::string_view encoder_identity, std::uint32_t max_context);

[[nodiscard]] std::vector<std::uint8_t> EncodeHy4ImageContext(
    const ext::TextPromptContext& context);

[[nodiscard]] std::shared_ptr<const ext::TextPromptContext>
DecodeHy4ImageContext(std::span<const std::uint8_t> bytes,
                      std::uint32_t max_context,
                      std::string_view encoder_identity);

}  // namespace gufo::models::hy4_flash

#endif  // GUFO_MODELS_HY4_FLASH_VISION_PROMPT_HPP_
