#include "src/models/hy4_flash/vision_prompt.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace hy4 = gufo::models::hy4_flash;

namespace {

void Require(bool condition, std::string_view message) {
  if (!condition) {
    throw std::runtime_error(std::string(message));
  }
}

// Minimal uncompressed 24-bit BMP -> wait: core::DecodeImage accepts PNG/JPEG/WebP.
// Let's build a minimal valid uncompressed RGB PNG in memory (no zlib dependency
// needed: raw DEFLATE stored block type 0 + CRC32 + Adler32).
std::uint32_t Crc32(std::span<const std::uint8_t> data) {
  std::uint32_t crc = 0xFFFFFFFFU;
  for (const std::uint8_t b : data) {
    crc ^= b;
    for (int k = 0; k < 8; ++k) {
      crc = (crc & 1U) ? (crc >> 1) ^ 0xEDB88320U : (crc >> 1);
    }
  }
  return ~crc;
}

std::uint32_t Adler32(std::span<const std::uint8_t> data) {
  std::uint32_t a = 1;
  std::uint32_t b = 0;
  for (const std::uint8_t byte : data) {
    a = (a + byte) % 65521U;
    b = (b + a) % 65521U;
  }
  return (b << 16) | a;
}

void PushBe32(std::vector<std::uint8_t>& out, std::uint32_t v) {
  out.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFF));
  out.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFF));
  out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFF));
  out.push_back(static_cast<std::uint8_t>(v & 0xFF));
}

void PushPngChunk(std::vector<std::uint8_t>& out, std::string_view type,
                  std::span<const std::uint8_t> payload) {
  PushBe32(out, static_cast<std::uint32_t>(payload.size()));
  const std::size_t type_start = out.size();
  out.insert(out.end(), type.begin(), type.end());
  out.insert(out.end(), payload.begin(), payload.end());
  PushBe32(out, Crc32(std::span<const std::uint8_t>(out).subspan(type_start)));
}

std::shared_ptr<const std::vector<std::uint8_t>> MakeSolidPng(
    std::uint32_t width, std::uint32_t height, std::uint8_t r, std::uint8_t g,
    std::uint8_t b) {
  auto png = std::make_shared<std::vector<std::uint8_t>>(
      std::initializer_list<std::uint8_t>{137, 80, 78, 71, 13, 10, 26, 10});

  std::vector<std::uint8_t> ihdr;
  PushBe32(ihdr, width);
  PushBe32(ihdr, height);
  ihdr.push_back(8);  // bit depth
  ihdr.push_back(2);  // color type RGB
  ihdr.push_back(0);
  ihdr.push_back(0);
  ihdr.push_back(0);
  PushPngChunk(*png, "IHDR", ihdr);

  std::vector<std::uint8_t> raw;
  raw.reserve(static_cast<std::size_t>(height) * (1 + width * 3));
  for (std::uint32_t y = 0; y < height; ++y) {
    raw.push_back(0);  // filter type 0
    for (std::uint32_t x = 0; x < width; ++x) {
      raw.push_back(r);
      raw.push_back(g);
      raw.push_back(b);
    }
  }
  // zlib header + stored DEFLATE block(s) + adler32 (single block <= 65535 B).
  std::vector<std::uint8_t> z{0x78, 0x01};
  const std::uint16_t len = static_cast<std::uint16_t>(raw.size());
  const std::uint16_t nlen = static_cast<std::uint16_t>(~len);
  z.push_back(0x01);  // BFINAL=1, BTYPE=00
  z.push_back(static_cast<std::uint8_t>(len & 0xFF));
  z.push_back(static_cast<std::uint8_t>(len >> 8));
  z.push_back(static_cast<std::uint8_t>(nlen & 0xFF));
  z.push_back(static_cast<std::uint8_t>(nlen >> 8));
  z.insert(z.end(), raw.begin(), raw.end());
  PushBe32(z, Adler32(raw));
  PushPngChunk(*png, "IDAT", z);
  PushPngChunk(*png, "IEND", {});
  return png;
}

void TestResizeBounds() {
  hy4::Hy4VisionConfig cfg;
  // 16x16 image must upscale to at least min_pixels (4096) aligned to 32 -> 64x64.
  gufo::core::Image tiny{16, 16, std::vector<std::uint8_t>(16 * 16 * 3, 128)};
  const auto resized_tiny =
      hy4::ResizeHy4Image(tiny, gufo::ext::ChatMessage::ImageDetail::kAuto, cfg);
  Require(resized_tiny.width == 64 && resized_tiny.height == 64,
          "tiny 16x16 upscaled to 64x64");

  // 4096x4096 image exceeds max_pixels (4194304 = 2048*2048) -> clamps to 2048x2048.
  gufo::core::Image huge{
      4096, 4096, std::vector<std::uint8_t>(std::size_t{4096} * 4096 * 3, 64)};
  const auto resized_huge =
      hy4::ResizeHy4Image(huge, gufo::ext::ChatMessage::ImageDetail::kAuto, cfg);
  Require(resized_huge.width == 2048 && resized_huge.height == 2048,
          "4096x4096 clamps to 2048x2048");

  const auto resized_low =
      hy4::ResizeHy4Image(huge, gufo::ext::ChatMessage::ImageDetail::kLow, cfg);
  Require(resized_low.width == 512 && resized_low.height == 512,
          "detail=low caps side to 512");
}

void TestRopeLayout() {
  // 64x96 image -> oh=2, ow=3 -> grid height=2, width=3+1=4 -> 8 tokens at offset 10.
  hy4::Hy4RopeLayout layout;
  layout.images.push_back({.offset = 10, .height = 2, .width = 4});
  Require(layout.PrefixLength() == 18, "prefix length = 10 + 8 = 18");
  Require(layout.Position(9) == std::array<std::int32_t, 3>{9, 9, 9},
          "pre-image text pos");
  Require(layout.Position(10) == std::array<std::int32_t, 3>{10, 10, 10},
          "row 0 col 0 pos");
  Require(layout.Position(13) == std::array<std::int32_t, 3>{10, 10, 13},
          "row 0 newline col 3 pos");
  Require(layout.Position(14) == std::array<std::int32_t, 3>{10, 11, 10},
          "row 1 col 0 pos");
  Require(layout.Position(17) == std::array<std::int32_t, 3>{10, 11, 13},
          "row 1 newline col 3 pos");
  // Next text pos jumps from 10 by max(2, 4) = 4 -> 14, while physical=18 -> delta = -4.
  Require(layout.Position(18) == std::array<std::int32_t, 3>{14, 14, 14},
          "post-image text advances by max(h, w+1)");
  Require(layout.Delta() == -4, "delta = 14 - 18 = -4");
  Require(!layout.ContainsImageToken(9) && layout.ContainsImageToken(10) &&
              layout.ContainsImageToken(17) && !layout.ContainsImageToken(18),
          "ContainsImageToken exact span");
}

void TestPrepareAndRoundtrip() {
  const auto dialect = hy4::Hy4ChatDialect::FromSuffix(":6124c78e");
  const hy4::Hy4TokenizerAdapter tok{
      .encode_raw =
          [](std::string_view text) {
            std::vector<gufo::ext::TextRunnerToken> ids;
            for (const unsigned char ch : text) ids.push_back(100U + ch);
            return ids;
          },
      .find_special =
          [&](std::string_view sp) -> std::optional<gufo::ext::TextRunnerToken> {
        if (sp == dialect.image_pad) return 120120U;
        if (sp == dialect.image_start) return 120118U;
        if (sp == dialect.image_end) return 120119U;
        if (sp.starts_with("<")) return 120000U;
        return std::nullopt;
      },
  };

  gufo::ext::ChatRequest req;
  gufo::ext::ChatMessage user{gufo::ext::ChatRole::kUser, "Check  now"};
  // 64x32 RGB PNG -> aligned 64x32 -> min_pixels 4096: scale up? 64*32=2048 < 4096 -> beta=sqrt(2) -> 96x64 -> h=2, w=3+1=4 -> 8 tokens!
  user.images.push_back(
      {.offset = 6, .bytes = MakeSolidPng(64, 64, 220, 20, 20)});
  req.messages.push_back(std::move(user));

  hy4::Hy4VisionConfig vcfg;
  auto prompt = std::make_shared<hy4::Hy4VisionPrompt>(
      hy4::PrepareHy4VisionPrompt(req, dialect, tok, vcfg, "enc-sha", 8192));
  Require(prompt->images.size() == 1, "one prepared image");
  Require(prompt->images[0].grid.height == 2 &&
              prompt->images[0].grid.width == 3,
          "64x64 image produces 2x3 (with newline) grid");
  Require(prompt->stable_prefix_tokens == 0,
          "single turn prompt stable_prefix_tokens == 0");

  // Injection inside user text remains non-special.
  const auto pad_pos = prompt->images[0].grid.offset;
  Require(prompt->tokens[pad_pos - 1] == 120118U &&
              prompt->tokens[pad_pos] == 120120U &&
              prompt->tokens[pad_pos + 6] == 120119U,
          "image tokens framed by start/end specials");

  hy4::Hy4ImageContext ctx;
  ctx.cache_identity = prompt->cache_identity;
  ctx.prompt = prompt;
  const auto encoded = hy4::EncodeHy4ImageContext(ctx);
  const auto decoded_base = hy4::DecodeHy4ImageContext(encoded, 8192, "enc-sha");
  const auto* decoded =
      dynamic_cast<const hy4::Hy4ImageContext*>(decoded_base.get());
  Require(decoded != nullptr && decoded->prompt != nullptr, "decoded context");
  Require(decoded->prompt->tokens == prompt->tokens, "roundtrip tokens");
  Require(decoded->prompt->rope == prompt->rope, "roundtrip rope");
  Require(decoded->prompt->images[0].pixels->pixels ==
              prompt->images[0].pixels->pixels,
          "roundtrip pixels");
  // Rank 1 looks restored prefixes up by the image boundary's identity, so
  // the roundtrip has to carry both it and the request's prefix list.
  Require(decoded->prompt->images[0].prefix_identity ==
              prompt->images[0].prefix_identity,
          "roundtrip image prefix identity");
  Require(decoded->cache_identity == ctx.cache_identity,
          "roundtrip context identity");
  // The runner keys a cached prefix by what precedes an image, so the decoded
  // list has to hold the same entry: the image's start offset plus the identity
  // of everything before it.
  const auto before =
      prompt->IdentityForPrefix(prompt->images[0].grid.offset);
  Require(decoded->cache_prefixes.size() == 1 &&
              decoded->cache_prefixes[0].token_count ==
                  prompt->images[0].grid.offset &&
              decoded->cache_prefixes[0].identity ==
                  std::vector<std::uint8_t>(before.begin(), before.end()),
          "roundtrip cache prefixes");
}

}  // namespace

int main() {
  TestResizeBounds();
  TestRopeLayout();
  TestPrepareAndRoundtrip();
  std::cout << "hy4_flash vision_prompt_test: ok\n";
  return 0;
}
