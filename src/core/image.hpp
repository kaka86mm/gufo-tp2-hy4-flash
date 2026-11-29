#ifndef GUFO_CORE_IMAGE_HPP_
#define GUFO_CORE_IMAGE_HPP_

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::core {

inline constexpr std::size_t kMaxEncodedImageBytes = 20 * 1024 * 1024;
/// Encoded bytes one request may spend on images, across all of them.
inline constexpr std::size_t kMaxRequestImageBytes = 64 * 1024 * 1024;
/// Images one request may carry. The M-RoPE layout and the cache prefix list
/// hold one entry per image; clients that label pictures ("Picture 1", ...)
/// send up to this many.
inline constexpr std::size_t kMaxImagesPerRequest = 8;
/// Decoded pixels one image may have. 64 M covers an 8192 x 8192 or a
/// 16384 x 4096 upload; the vision sidecar itself bounds what the model reads.
inline constexpr std::size_t kMaxImagePixels = 64 * 1024 * 1024;

struct Image {
  std::uint32_t width{0};
  std::uint32_t height{0};
  /// Packed, unpremultiplied RGB8, in display orientation.
  std::vector<std::uint8_t> pixels;
};

/// PNG, JPEG, WebP, BMP and GIF (first frame). Decoding checks dimensions
/// before allocating pixels.
[[nodiscard]] Image DecodeImage(std::span<const std::uint8_t> bytes);
[[nodiscard]] std::vector<std::uint8_t> ReadImageFile(
    const std::filesystem::path& path);
/// Shared across all messages of one HTTP request.
struct ImageReadBudget {
  /// False when the loaded model takes no image input; reading is refused
  /// before any data URL is decoded or any URL is fetched.
  bool accepts_images{true};
  std::size_t remaining_bytes{kMaxRequestImageBytes};
  std::size_t remaining_images{kMaxImagesPerRequest};
  std::chrono::steady_clock::time_point deadline{
      std::chrono::steady_clock::now() + std::chrono::seconds(15)};
};

/// Network-order IPv4/IPv6 address; excludes local and special-use ranges.
[[nodiscard]] bool IsPublicImageAddress(
    std::span<const std::uint8_t> address) noexcept;
/// Base64 data URLs or public HTTPS destinations. DNS results and every
/// redirect's actual socket address are checked before connecting.
[[nodiscard]] std::vector<std::uint8_t> ReadImageUrl(std::string_view url,
                                                     ImageReadBudget& budget);
[[nodiscard]] std::vector<std::uint8_t> ReadImageUrl(std::string_view url);
/// Audio uses the same bounded reader and destination checks. Supports raw
/// base64, audio data URLs and public HTTPS. The decoder checks the bytes.
[[nodiscard]] std::vector<std::uint8_t> ReadAudioUrl(std::string_view url,
                                                     ImageReadBudget& budget);

/// Video uses the same shared byte/deadline and public HTTPS protections.
[[nodiscard]] std::vector<std::uint8_t> ReadVideoUrl(std::string_view url,
                                                     ImageReadBudget& budget);

}  // namespace gufo::core
#endif
