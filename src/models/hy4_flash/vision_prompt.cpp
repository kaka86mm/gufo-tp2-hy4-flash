#include "src/models/hy4_flash/vision_prompt.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <utility>
#include <zlib.h>

#include "src/core/crypto/sha256.hpp"
#include "src/core/prompt_too_long.hpp"

namespace gufo::models::hy4_flash {
namespace {

constexpr std::uint32_t kLowDetailMaxSide = 512;
// Format 1 carries raw RGB bytes per image. Format 2 keeps the same header and
// adds a per-image codec tag so the TP2 control link can ship DEFLATE'd pixels
// instead of `width * height * 3` raw bytes; the decoded pixels are identical
// byte for byte, so every identity below stays bit-exact across the link.
constexpr std::uint32_t kHy4ImageContextFormat = 1;
constexpr std::uint32_t kHy4ImageContextFormatV2 = 2;
constexpr std::size_t kMinCompressibleBytes = 4096;
constexpr std::uint32_t kPixelCodecRaw = 0;
constexpr std::uint32_t kPixelCodecZlib = 1;

bool VisionEscapeFileExists(const char* path) {
  std::FILE* file = std::fopen(path, "r");
  if (file == nullptr) return false;
  std::fclose(file);
  return true;
}

// Step 28 Track 3a: lossless vision wire compression. Same env-var + /tmp
// sentinel convention as the other steps, so an A/B run can fall back to the
// Format 1 wire layout without rebuilding.
bool Step28VisionCompressEnabled() {
  for (const char* name : {"HY4_NO_STEP28", "HY4_NO_STEP28_VIS_COMP"}) {
    if (const char* value = std::getenv(name)) {
      if (value[0] != '\0' && value[0] != '0') return false;
    }
  }
  return !VisionEscapeFileExists("/tmp/hy4-no-step28") &&
         !VisionEscapeFileExists("/tmp/hy4-no-step28-vis-comp");
}

std::uint32_t RoundEven(double x) {
  const double fl = std::floor(x);
  const double part = x - fl;
  return static_cast<std::uint32_t>(
      fl + (part > 0.5 || (part == 0.5 && (static_cast<std::uint32_t>(fl) & 1))));
}

double Cubic(double x) {
  x = std::abs(x);
  if (x < 1.0) return ((1.5 * x - 2.5) * x) * x + 1.0;
  if (x < 2.0) return (((-0.5 * x + 2.5) * x - 4.0) * x) + 2.0;
  return 0.0;
}

struct Filter {
  std::uint32_t begin;
  std::vector<std::int16_t> weights;
};

struct FilterBank {
  std::vector<Filter> rows;
  unsigned precision{0};
};

FilterBank BuildBicubicFilters(std::uint32_t input, std::uint32_t output) {
  const double scale = static_cast<double>(input) / output;
  const double antialias = std::max(scale, 1.0);
  const double support = antialias * 2.0;
  FilterBank filters;
  filters.rows.reserve(output);
  std::vector<std::vector<double>> coefficients;
  coefficients.reserve(output);
  double maximum = 0.0;
  for (std::uint32_t i = 0; i < output; ++i) {
    const double center = (i + 0.5) * scale;
    const int begin = std::max(0, static_cast<int>(center - support + 0.5));
    const int end =
        std::min(static_cast<int>(input), static_cast<int>(center + support + 0.5));
    Filter filter{static_cast<std::uint32_t>(begin), {}};
    auto& weights = coefficients.emplace_back();
    double sum = 0.0;
    for (int j = begin; j < end; ++j) {
      const double weight = Cubic((j + 0.5 - center) / antialias);
      weights.push_back(weight);
      sum += weight;
    }
    for (double& weight : weights) {
      weight /= sum;
      maximum = std::max(maximum, weight);
    }
    filters.rows.push_back(std::move(filter));
  }
  for (; filters.precision < 22; ++filters.precision) {
    if (static_cast<int>(0.5 + maximum * (1U << (filters.precision + 1))) >=
        (1 << 15)) {
      break;
    }
  }
  for (std::size_t i = 0; i < coefficients.size(); ++i) {
    for (const double weight : coefficients[i]) {
      const double scaled = weight * (1U << filters.precision);
      filters.rows[i].weights.push_back(
          static_cast<std::int16_t>(scaled < 0 ? scaled - 0.5 : scaled + 0.5));
    }
  }
  return filters;
}

std::uint8_t ClampPixel(std::int64_t value, unsigned precision) {
  return static_cast<std::uint8_t>(
      std::clamp<std::int64_t>(value >> precision, 0, 255));
}

void HashU32(crypto::Sha256Hasher& hash, std::uint32_t value) {
  const std::array<std::uint8_t, 4> bytes{
      static_cast<std::uint8_t>(value), static_cast<std::uint8_t>(value >> 8),
      static_cast<std::uint8_t>(value >> 16),
      static_cast<std::uint8_t>(value >> 24)};
  hash.Update(bytes);
}

}  // namespace

std::array<std::int32_t, 3> Hy4RopeLayout::Position(
    std::uint32_t physical) const {
  std::int64_t delta = 0;
  for (const auto& image : images) {
    if (physical < image.offset) break;
    const std::uint64_t count = image.TokenCount();
    if (physical - image.offset < count) {
      const auto start = static_cast<std::int32_t>(image.offset + delta);
      const auto index = physical - image.offset;
      return {start, start + static_cast<std::int32_t>(index / image.width),
              start + static_cast<std::int32_t>(index % image.width)};
    }
    delta += static_cast<std::int64_t>(std::max(image.height, image.width)) -
             static_cast<std::int64_t>(count);
  }
  const auto value = static_cast<std::int32_t>(physical + delta);
  return {value, value, value};
}

std::int32_t Hy4RopeLayout::Delta() const {
  const auto end = PrefixLength();
  return Position(end)[0] - static_cast<std::int32_t>(end);
}

std::uint32_t Hy4RopeLayout::PrefixLength() const {
  if (images.empty()) return 0;
  const auto& last = images.back();
  return last.offset + static_cast<std::uint32_t>(last.TokenCount());
}

bool Hy4RopeLayout::ContainsImageToken(std::uint32_t physical) const noexcept {
  for (const auto& image : images) {
    if (physical < image.offset) return false;
    if (physical - image.offset < image.TokenCount()) return true;
  }
  return false;
}

void Hy4RopeLayout::Validate(std::uint32_t max_context) const {
  if (images.size() > max_context) {
    throw std::invalid_argument("Hy4 image grids exceed model context");
  }
  std::uint64_t previous_end = 0;
  for (const auto& image : images) {
    const std::uint64_t count = image.TokenCount();
    if (image.height == 0 || image.width <= 1 || image.offset < previous_end ||
        std::uint64_t{image.offset} + count > max_context ||
        max_context > static_cast<std::uint32_t>(
                          std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument("invalid Hy4 image position layout");
    }
    previous_end = std::uint64_t{image.offset} + count;
  }
}

std::span<const std::uint8_t> Hy4VisionPrompt::IdentityForPrefix(
    std::size_t token_count) const {
  for (auto image = images.rbegin(); image != images.rend(); ++image) {
    if (image->grid.offset < token_count) return image->prefix_identity;
  }
  return {};
}

core::Image ResizeHy4Image(const core::Image& image,
                           ext::ChatMessage::ImageDetail detail,
                           const Hy4VisionConfig& config) {
  const std::uint32_t factor = config.ResizeFactor();
  if (factor == 0 || config.min_pixels == 0 ||
      config.max_pixels < config.min_pixels || image.width == 0 ||
      image.height == 0 ||
      std::uint64_t{image.width} * image.height > core::kMaxImagePixels ||
      image.pixels.size() != std::size_t{image.width} * image.height * 3 ||
      static_cast<double>(std::max(image.width, image.height)) /
              std::min(image.width, image.height) >
          200.0) {
    throw std::invalid_argument("invalid image dimensions or aspect ratio");
  }

  std::uint32_t height =
      RoundEven(static_cast<double>(image.height) / factor) * factor;
  std::uint32_t width =
      RoundEven(static_cast<double>(image.width) / factor) * factor;

  const auto raise_to_minimum = [&] {
    const double beta =
        std::sqrt(static_cast<double>(config.min_pixels) /
                  (static_cast<double>(image.width) * image.height));
    height = static_cast<std::uint32_t>(
                 std::ceil(image.height * beta / factor)) *
             factor;
    width = static_cast<std::uint32_t>(
                std::ceil(image.width * beta / factor)) *
            factor;
  };

  const std::uint64_t rounded_pixels = std::uint64_t{height} * width;
  if (rounded_pixels > config.max_pixels) {
    const double beta =
        std::sqrt(static_cast<double>(image.width) * image.height /
                  static_cast<double>(config.max_pixels));
    height = std::max(factor, static_cast<std::uint32_t>(
                                  std::floor(image.height / beta / factor)) *
                                  factor);
    width = std::max(factor, static_cast<std::uint32_t>(
                                 std::floor(image.width / beta / factor)) *
                                 factor);
  } else if (rounded_pixels < config.min_pixels) {
    raise_to_minimum();
  }
  height = std::max(factor, height);
  width = std::max(factor, width);

  if (detail == ext::ChatMessage::ImageDetail::kLow &&
      (width > kLowDetailMaxSide || height > kLowDetailMaxSide)) {
    const std::uint64_t longest = std::max(image.width, image.height);
    const auto bound = [&](std::uint32_t side) {
      const auto scaled = static_cast<std::uint32_t>(
          std::uint64_t{side} * kLowDetailMaxSide / longest);
      return std::max(factor, scaled / factor * factor);
    };
    const auto auto_height = height;
    const auto auto_width = width;
    height = bound(image.height);
    width = bound(image.width);
    if (std::uint64_t{height} * width < config.min_pixels) {
      raise_to_minimum();
      if (std::uint64_t{height} * width >
          std::uint64_t{auto_height} * auto_width) {
        height = auto_height;
        width = auto_width;
      }
    }
  }

  if (width == image.width && height == image.height) return image;

  const auto horizontal = BuildBicubicFilters(image.width, width);
  const auto vertical = BuildBicubicFilters(image.height, height);
  std::vector<std::uint8_t> intermediate(std::size_t{width} * image.height * 3);
  for (std::uint32_t y = 0; y < image.height; ++y) {
    for (std::uint32_t x = 0; x < width; ++x) {
      const auto& filter = horizontal.rows[x];
      for (std::size_t c = 0; c < 3; ++c) {
        std::int64_t value = std::int64_t{1} << (horizontal.precision - 1);
        for (std::size_t j = 0; j < filter.weights.size(); ++j) {
          value +=
              image.pixels[(std::size_t{y} * image.width + filter.begin + j) * 3 +
                           c] *
              filter.weights[j];
        }
        intermediate[(std::size_t{y} * width + x) * 3 + c] =
            ClampPixel(value, horizontal.precision);
      }
    }
  }

  core::Image resized{
      width, height, std::vector<std::uint8_t>(std::size_t{width} * height * 3)};
  for (std::uint32_t y = 0; y < height; ++y) {
    const auto& filter = vertical.rows[y];
    for (std::uint32_t x = 0; x < width; ++x) {
      for (std::size_t c = 0; c < 3; ++c) {
        std::int64_t value = std::int64_t{1} << (vertical.precision - 1);
        for (std::size_t j = 0; j < filter.weights.size(); ++j) {
          value += intermediate[((filter.begin + j) * width + x) * 3 + c] *
                   filter.weights[j];
        }
        resized.pixels[(std::size_t{y} * width + x) * 3 + c] =
            ClampPixel(value, vertical.precision);
      }
    }
  }
  return resized;
}

Hy4VisionPrompt PrepareHy4VisionPrompt(
    const ext::ChatRequest& request, const Hy4ChatDialect& dialect,
    const Hy4TokenizerAdapter& tokenizer, const Hy4VisionConfig& vision_config,
    std::string_view encoder_identity, std::uint32_t max_context) {
  std::vector<Hy4ContentSpan> content_spans;
  std::vector<std::size_t> image_offsets;
  std::size_t stable_prefix_bytes = 0;
  const std::string rendered =
      RenderHy4Chat(request, dialect, &content_spans, &image_offsets,
                    &stable_prefix_bytes);

  Hy4VisionPrompt prompt;
  bool recorded_stable = false;
  const auto check_context = [&](std::size_t add) {
    if (add > max_context - prompt.tokens.size()) {
      throw core::PromptTooLong(
          prompt.tokens.size() + add, max_context == 0 ? 0 : max_context - 1,
          "prompt exceeds the " + std::to_string(max_context) +
              "-token context; increase --context or shorten the "
              "conversation");
    }
  };

  const auto append_slice = [&](std::size_t begin, std::size_t end) {
    if (end <= begin) {
      if (stable_prefix_bytes < rendered.size() && !recorded_stable &&
          begin == stable_prefix_bytes) {
        prompt.stable_prefix_tokens = prompt.tokens.size();
        recorded_stable = true;
      }
      return;
    }
    const std::string_view slice(rendered.data() + begin, end - begin);
    std::vector<Hy4ContentSpan> rel_spans;
    for (const auto& span : content_spans) {
      const std::size_t s_begin = std::max(span.offset, begin);
      const std::size_t s_end = std::min(span.offset + span.size, end);
      if (s_end > s_begin) {
        rel_spans.push_back({s_begin - begin, s_end - s_begin});
      }
    }
    const auto pieces = SplitHy4ControlTokens(slice, dialect, rel_spans);
    for (const auto& piece : pieces) {
      const std::size_t abs_pos =
          begin + static_cast<std::size_t>(piece.text.data() - slice.data());
      if (stable_prefix_bytes < rendered.size() && !recorded_stable &&
          abs_pos >= stable_prefix_bytes) {
        if (abs_pos != stable_prefix_bytes) {
          throw std::logic_error("Hy4 stable prefix is not a token boundary");
        }
        prompt.stable_prefix_tokens = prompt.tokens.size();
        recorded_stable = true;
      }
      if (piece.is_control) {
        if (const auto id = tokenizer.find_special(piece.text)) {
          check_context(1);
          prompt.tokens.push_back(*id);
          continue;
        }
      }
      const auto chunk = tokenizer.encode_raw(piece.text);
      check_context(chunk.size());
      prompt.tokens.insert(prompt.tokens.end(), chunk.begin(), chunk.end());
    }
  };

  std::optional<ext::TextRunnerToken> image_pad_id;
  crypto::Sha256Hasher identity;
  constexpr auto version = kHy4VisionPreprocessingVersion;
  identity.Update(
      {reinterpret_cast<const std::uint8_t*>(version.data()), version.size()});
  identity.Update(
      {reinterpret_cast<const std::uint8_t*>(encoder_identity.data()),
       encoder_identity.size()});

  std::size_t cursor = 0;
  std::size_t index = 0;
  const std::uint32_t factor = vision_config.ResizeFactor();
  if (factor == 0) {
    throw std::invalid_argument("invalid Hy4 vision resize factor");
  }

  for (const auto& message : request.messages) {
    for (const auto& image : message.images) {
      if (encoder_identity.empty()) {
        throw std::invalid_argument(
            "image input requires a matching --mmproj BF16 sidecar");
      }
      if (index >= image_offsets.size()) {
        throw std::logic_error("Hy4 image rendering lost an image offset");
      }
      append_slice(cursor, image_offsets[index]);
      if (!image.bytes) {
        throw std::invalid_argument("image payload is missing");
      }
      if (!image_pad_id.has_value()) {
        image_pad_id = tokenizer.find_special(dialect.image_pad);
        if (!image_pad_id.has_value()) {
          throw std::runtime_error("Hy4 tokenizer is missing image pad token: " +
                                   dialect.image_pad);
        }
      }
      auto pixels = std::make_shared<const core::Image>(
          ResizeHy4Image(core::DecodeImage(*image.bytes), image.detail,
                         vision_config));
      const std::uint32_t grid_h = pixels->height / factor;
      const std::uint32_t grid_w = pixels->width / factor + 1U;
      const Hy4ImageGrid grid{static_cast<std::uint32_t>(prompt.tokens.size()),
                              grid_h, grid_w};
      const std::uint64_t count = grid.TokenCount();
      if (count > max_context - prompt.tokens.size()) {
        throw core::PromptTooLong(prompt.tokens.size() + static_cast<std::size_t>(count),
                                  max_context == 0 ? 0 : max_context - 1,
                                  "image tokens exceed model context");
      }
      HashU32(identity, grid.offset);
      HashU32(identity, grid.height);
      HashU32(identity, grid.width);
      identity.Update(pixels->pixels);
      prompt.tokens.insert(prompt.tokens.end(), static_cast<std::size_t>(count),
                           *image_pad_id);
      prompt.rope.images.push_back(grid);
      prompt.images.push_back({std::move(pixels), grid, identity.Digest()});
      cursor = image_offsets[index++] + dialect.image_pad.size();
    }
  }
  append_slice(cursor, rendered.size());

  if (stable_prefix_bytes < rendered.size() && !recorded_stable) {
    throw std::logic_error("Hy4 stable prefix landed past rendered output");
  }
  if (stable_prefix_bytes == rendered.size()) {
    prompt.stable_prefix_tokens = 0;
  }

  prompt.rope.Validate(max_context);
  if (!prompt.images.empty()) {
    const auto digest = identity.Finish();
    prompt.cache_identity.assign(digest.begin(), digest.end());
  }
  return prompt;
}

std::vector<std::uint8_t> EncodeHy4ImageContext(
    const ext::TextPromptContext& context) {
  const auto* image = dynamic_cast<const Hy4ImageContext*>(&context);
  if (image == nullptr || image->prompt == nullptr) {
    throw std::invalid_argument("invalid Hy4 prompt context");
  }
  const auto& prompt = *image->prompt;
  std::vector<std::uint8_t> out;
  const auto u32 = [&](std::uint64_t value) {
    if (value > std::numeric_limits<std::uint32_t>::max()) {
      throw std::invalid_argument("Hy4 prompt context is too large");
    }
    for (unsigned shift = 0; shift < 32; shift += 8) {
      out.push_back(static_cast<std::uint8_t>(value >> shift));
    }
  };
  const auto grid = [&](const Hy4ImageGrid& value) {
    u32(value.offset);
    u32(value.height);
    u32(value.width);
  };
  // The header below is identical in both formats; only the leading tag and the
  // per-image pixel payload change.
  const bool compress_pixels = Step28VisionCompressEnabled();
  u32(compress_pixels ? kHy4ImageContextFormatV2 : kHy4ImageContextFormat);
  u32(prompt.cache_identity.size());
  out.insert(out.end(), prompt.cache_identity.begin(),
             prompt.cache_identity.end());
  u32(prompt.tokens.size());
  for (const auto token : prompt.tokens) u32(token);
  u32(prompt.rope.images.size());
  for (const auto& value : prompt.rope.images) grid(value);
  u32(prompt.images.size());
  for (const auto& value : prompt.images) {
    if (value.pixels == nullptr) {
      throw std::invalid_argument("Hy4 prompt context image has no pixels");
    }
    const auto& pixels = *value.pixels;
    grid(value.grid);
    u32(pixels.width);
    u32(pixels.height);
    u32(pixels.pixels.size());
    if (!compress_pixels) {
      out.insert(out.end(), pixels.pixels.begin(), pixels.pixels.end());
      continue;
    }
    // Level 1 (Z_BEST_SPEED) is lossless and keeps the encoder off the critical
    // path: the wire saving, not the ratio, is what the TP2 link needs. For
    // large images (>= 256 KiB), probe three 16 KiB slices (top/middle/bottom)
    // first so genuinely incompressible high-entropy payloads skip full-image
    // DEFLATE in < 1 ms instead of paying ~160 ms before falling back to raw.
    bool wrote_compressed = false;
    if (pixels.pixels.size() >= kMinCompressibleBytes) {
      bool should_compress = true;
      constexpr std::size_t kProbeThreshold = 256u * 1024u;
      constexpr std::size_t kProbeSlice = 16u * 1024u;
      constexpr std::size_t kProbeTotal = 3u * kProbeSlice;
      if (pixels.pixels.size() >= kProbeThreshold) {
        std::array<std::uint8_t, kProbeTotal> sample{};
        const std::size_t mid =
            (pixels.pixels.size() - kProbeSlice) / 2u;
        const std::size_t end_off = pixels.pixels.size() - kProbeSlice;
        std::copy_n(pixels.pixels.data(), kProbeSlice, sample.data());
        std::copy_n(pixels.pixels.data() + mid, kProbeSlice,
                    sample.data() + kProbeSlice);
        std::copy_n(pixels.pixels.data() + end_off, kProbeSlice,
                    sample.data() + 2u * kProbeSlice);
        uLongf probe_size = compressBound(static_cast<uLong>(kProbeTotal));
        std::vector<std::uint8_t> probe_out(probe_size);
        const int prc = compress2(probe_out.data(), &probe_size, sample.data(),
                                  static_cast<uLong>(kProbeTotal),
                                  Z_BEST_SPEED);
        if (prc != Z_OK || probe_size >= (kProbeTotal * 95u) / 100u) {
          should_compress = false;
        }
      }
      if (should_compress) {
        uLongf compressed_size =
            compressBound(static_cast<uLong>(pixels.pixels.size()));
        std::vector<std::uint8_t> compressed(compressed_size);
        const int rc = compress2(
            compressed.data(), &compressed_size, pixels.pixels.data(),
            static_cast<uLong>(pixels.pixels.size()), Z_BEST_SPEED);
        // Incompressible noise expands, so the encoder keeps the smaller
        // payload.
        if (rc == Z_OK && compressed_size < pixels.pixels.size()) {
          u32(kPixelCodecZlib);
          u32(compressed_size);
          const auto end = compressed.begin() +
                           static_cast<std::ptrdiff_t>(compressed_size);
          out.insert(out.end(), compressed.begin(), end);
          wrote_compressed = true;
        }
      }
    }
    if (!wrote_compressed) {
      u32(kPixelCodecRaw);
      u32(pixels.pixels.size());
      out.insert(out.end(), pixels.pixels.begin(), pixels.pixels.end());
    }
  }
  return out;
}

std::shared_ptr<const ext::TextPromptContext> DecodeHy4ImageContext(
    std::span<const std::uint8_t> bytes, std::uint32_t max_context,
    std::string_view encoder_identity) {
  std::size_t offset = 0;
  const auto u32 = [&]() {
    if (bytes.size() - offset < 4) {
      throw std::invalid_argument("Hy4 prompt context is truncated");
    }
    std::uint32_t value = 0;
    for (unsigned shift = 0; shift < 32; shift += 8) {
      value |= std::uint32_t{bytes[offset++]} << shift;
    }
    return value;
  };
  const auto span = [&](std::size_t size) {
    if (bytes.size() - offset < size) {
      throw std::invalid_argument("Hy4 prompt context is truncated");
    }
    const auto result = bytes.subspan(offset, size);
    offset += size;
    return result;
  };
  const auto grid = [&]() {
    Hy4ImageGrid value;
    value.offset = u32();
    value.height = u32();
    value.width = u32();
    return value;
  };
  // Rank 0 may still be on Format 1 during a rolling restart, so both wire
  // layouts decode; the decoded prompt is identical either way.
  const auto format = u32();
  if (format != kHy4ImageContextFormat && format != kHy4ImageContextFormatV2) {
    throw std::invalid_argument("Hy4 prompt context format is unknown");
  }
  auto prompt = std::make_shared<Hy4VisionPrompt>();
  const auto identity = span(u32());
  prompt->cache_identity.assign(identity.begin(), identity.end());
  const auto token_count = u32();
  if (token_count == 0 || token_count > max_context) {
    throw std::invalid_argument("Hy4 prompt context tokens are invalid");
  }
  prompt->tokens.resize(token_count);
  for (auto& token : prompt->tokens) token = u32();
  const auto rope_count = u32();
  if (rope_count > token_count) {
    throw std::invalid_argument("Hy4 prompt context layout is invalid");
  }
  prompt->rope.images.resize(rope_count);
  for (auto& value : prompt->rope.images) value = grid();
  prompt->rope.Validate(max_context);
  const auto image_count = u32();
  if (image_count == 0 || image_count > rope_count) {
    throw std::invalid_argument("Hy4 prompt context images are invalid");
  }
  prompt->images.resize(image_count);
  // The prefix identity of each image is the running digest of every image up
  // to and including it, so it is rebuilt here exactly as PrepareHy4VisionPrompt
  // builds it. Without it rank 1 looks a restored prefix up under the request's
  // whole-context identity instead of the image boundary's, restores a
  // different checkpoint than rank 0, and the ranks' call digests diverge.
  crypto::Sha256Hasher prefix_hash;
  constexpr auto version = kHy4VisionPreprocessingVersion;
  prefix_hash.Update(
      {reinterpret_cast<const std::uint8_t*>(version.data()), version.size()});
  prefix_hash.Update(
      {reinterpret_cast<const std::uint8_t*>(encoder_identity.data()),
       encoder_identity.size()});
  for (auto& value : prompt->images) {
    value.grid = grid();
    auto image = std::make_shared<core::Image>();
    image->width = u32();
    image->height = u32();
    const auto size = u32();
    if (std::uint64_t{image->width} * image->height * 3 != size) {
      throw std::invalid_argument("Hy4 prompt context pixels are invalid");
    }
    if (format == kHy4ImageContextFormat) {
      const auto pixels = span(size);
      image->pixels.assign(pixels.begin(), pixels.end());
    } else {
      // The raw size was checked against the dimensions above, but the declared
      // size still has to fit the same pixel budget ResizeHy4Image enforces.
      if (std::uint64_t{image->width} * image->height > core::kMaxImagePixels) {
        throw std::invalid_argument("Hy4 prompt context pixels are invalid");
      }
      const auto codec = u32();
      const auto payload_size = u32();
      const auto payload = span(payload_size);
      if (codec == kPixelCodecRaw) {
        if (payload_size != size) {
          throw std::invalid_argument("Hy4 prompt context pixels are invalid");
        }
        image->pixels.assign(payload.begin(), payload.end());
      } else if (codec == kPixelCodecZlib) {
        image->pixels.resize(size);
        uLongf decoded_size = static_cast<uLongf>(size);
        const int rc = uncompress(
            image->pixels.data(), &decoded_size, payload.data(),
            static_cast<uLong>(payload.size()));
        if (rc != Z_OK || decoded_size != size) {
          throw std::invalid_argument(
              "Hy4 prompt context compressed pixels are invalid");
        }
      } else {
        throw std::invalid_argument(
            "Hy4 prompt context pixel codec is unknown");
      }
    }
    HashU32(prefix_hash, value.grid.offset);
    HashU32(prefix_hash, value.grid.height);
    HashU32(prefix_hash, value.grid.width);
    prefix_hash.Update(image->pixels);
    value.prefix_identity = prefix_hash.Digest();
    value.pixels = std::move(image);
  }
  if (offset != bytes.size()) {
    throw std::invalid_argument("Hy4 prompt context has trailing bytes");
  }
  if (!prompt->images.empty()) {
    const auto digest = prefix_hash.Finish();
    if (!std::equal(digest.begin(), digest.end(),
                    prompt->cache_identity.begin(),
                    prompt->cache_identity.end())) {
      throw std::invalid_argument(
          "Hy4 prompt context images do not match its identity");
    }
  }
  auto context = std::make_shared<Hy4ImageContext>();
  context->cache_identity = prompt->cache_identity;
  for (const auto& image : prompt->images) {
    const auto prefix_id = prompt->IdentityForPrefix(image.grid.offset);
    context->cache_prefixes.push_back(
        {image.grid.offset, {prefix_id.begin(), prefix_id.end()}});
  }
  context->prompt = std::move(prompt);
  return context;
}

}  // namespace gufo::models::hy4_flash
