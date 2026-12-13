#include "src/models/hy4_flash/vision_prompt.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/crypto/sha256.hpp"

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

// ---- Step 28 Track 3a: Format 2 (compressed) vision wire -------------------

constexpr std::uint32_t kResizeFactor = 32;
constexpr std::uint32_t kWireFormatV1 = 1;
constexpr std::uint32_t kWireFormatV2 = 2;

// The escape hatch is environment driven, so a machine that carries a sentinel
// would silently exercise Format 1 here; say so instead of failing a different
// assertion.
bool VisionCompressionDisabled() {
  for (const char* path :
       {"/tmp/hy4-no-step28", "/tmp/hy4-no-step28-vis-comp"}) {
    if (std::FILE* file = std::fopen(path, "r")) {
      std::fclose(file);
      return true;
    }
  }
  return false;
}

bool EnvDisablesCompression() {
  for (const char* name : {"HY4_NO_STEP28", "HY4_NO_STEP28_VIS_COMP"}) {
    if (const char* value = std::getenv(name)) {
      if (value[0] != '\0' && value[0] != '0') return true;
    }
  }
  return false;
}

void HashWireU32(gufo::crypto::Sha256Hasher& hash, std::uint32_t value) {
  const std::array<std::uint8_t, 4> bytes{
      static_cast<std::uint8_t>(value), static_cast<std::uint8_t>(value >> 8),
      static_cast<std::uint8_t>(value >> 16),
      static_cast<std::uint8_t>(value >> 24)};
  hash.Update(bytes);
}

void PushWireU32(std::vector<std::uint8_t>& out, std::uint32_t value) {
  for (unsigned shift = 0; shift < 32; shift += 8) {
    out.push_back(static_cast<std::uint8_t>(value >> shift));
  }
}

// Little-endian reader over an encoded context, used to inspect the wire layout
// without depending on the decoder under test.
class WireReader {
public:
  explicit WireReader(std::span<const std::uint8_t> bytes) : bytes_(bytes) {}

  std::uint32_t U32() {
    Require(bytes_.size() - offset_ >= 4, "wire stream is truncated");
    std::uint32_t value = 0;
    for (unsigned shift = 0; shift < 32; shift += 8) {
      value |= std::uint32_t{bytes_[offset_++]} << shift;
    }
    return value;
  }

  void Skip(std::size_t size) {
    Require(bytes_.size() - offset_ >= size, "wire stream is truncated");
    offset_ += size;
  }

private:
  std::span<const std::uint8_t> bytes_;
  std::size_t offset_{0};
};

// Walks the shared header up to the first image's pixel codec tag.
std::uint32_t FirstImageCodec(std::span<const std::uint8_t> encoded) {
  WireReader reader(encoded);
  Require(reader.U32() == kWireFormatV2, "encoded context is Format 2");
  reader.Skip(reader.U32());                  // cache identity
  reader.Skip(static_cast<std::size_t>(reader.U32()) * 4);   // tokens
  reader.Skip(static_cast<std::size_t>(reader.U32()) * 12);  // rope grids
  Require(reader.U32() == 1, "encoded context carries one image");
  reader.Skip(12);  // image grid (offset, height, width)
  reader.U32();     // pixel width
  reader.U32();     // pixel height
  reader.U32();     // raw byte size
  return reader.U32();
}

std::shared_ptr<hy4::Hy4VisionPrompt> BuildWirePrompt(
    const std::vector<gufo::core::Image>& images, std::string_view encoder) {
  auto prompt = std::make_shared<hy4::Hy4VisionPrompt>();
  prompt->tokens.assign(11, 7);
  gufo::crypto::Sha256Hasher identity;
  const auto version = hy4::kHy4VisionPreprocessingVersion;
  identity.Update({reinterpret_cast<const std::uint8_t*>(version.data()),
                   version.size()});
  identity.Update({reinterpret_cast<const std::uint8_t*>(encoder.data()),
                   encoder.size()});
  for (const auto& pixels : images) {
    auto shared = std::make_shared<const gufo::core::Image>(pixels);
    const hy4::Hy4ImageGrid grid{
        static_cast<std::uint32_t>(prompt->tokens.size()),
        shared->height / kResizeFactor, shared->width / kResizeFactor + 1};
    HashWireU32(identity, grid.offset);
    HashWireU32(identity, grid.height);
    HashWireU32(identity, grid.width);
    identity.Update(shared->pixels);
    prompt->tokens.insert(prompt->tokens.end(), grid.TokenCount(), 9);
    prompt->rope.images.push_back(grid);
    prompt->images.push_back({shared, grid, identity.Digest()});
  }
  const auto digest = identity.Finish();
  prompt->cache_identity.assign(digest.begin(), digest.end());
  return prompt;
}

std::shared_ptr<const hy4::Hy4ImageContext> DecodeWireContext(
    const std::vector<std::uint8_t>& encoded, std::string_view encoder) {
  const auto decoded = hy4::DecodeHy4ImageContext(encoded, 8192, encoder);
  const auto* context =
      dynamic_cast<const hy4::Hy4ImageContext*>(decoded.get());
  Require(context != nullptr && context->prompt != nullptr, "decoded context");
  return std::shared_ptr<const hy4::Hy4ImageContext>(decoded, context);
}

std::vector<std::uint8_t> EncodeWireContext(
    const std::shared_ptr<hy4::Hy4VisionPrompt>& prompt) {
  hy4::Hy4ImageContext context;
  context.cache_identity = prompt->cache_identity;
  context.prompt = prompt;
  return hy4::EncodeHy4ImageContext(context);
}

gufo::core::Image SmoothRgbImage(std::uint32_t side) {
  gufo::core::Image image{side, side,
                          std::vector<std::uint8_t>(std::size_t{side} * side * 3)};
  for (std::uint32_t y = 0; y < side; ++y) {
    for (std::uint32_t x = 0; x < side; ++x) {
      for (std::size_t c = 0; c < 3; ++c) {
        const auto tile = (x / 16 + y / 16) * 8 + static_cast<std::uint32_t>(c) * 37;
        image.pixels[(std::size_t{y} * side + x) * 3 + c] =
            static_cast<std::uint8_t>(tile & 0xFFU);
      }
    }
  }
  return image;
}

gufo::core::Image NoiseRgbImage(std::uint32_t side) {
  gufo::core::Image image{side, side,
                          std::vector<std::uint8_t>(std::size_t{side} * side * 3)};
  std::uint32_t state = 0x9E3779B9U;
  for (auto& byte : image.pixels) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    byte = static_cast<std::uint8_t>(state >> 24);
  }
  return image;
}

template <typename Function>
void RequireInvalidArgument(Function&& function, std::string_view expected,
                            std::string_view what) {
  try {
    function();
  } catch (const std::invalid_argument& error) {
    Require(std::string_view(error.what()).find(expected) !=
                std::string_view::npos,
            std::string(what) + ": " + error.what());
    return;
  }
  throw std::runtime_error("expected std::invalid_argument: " +
                           std::string(what));
}

void TestFormat2CompressesAndRoundTrips() {
  if (VisionCompressionDisabled() || EnvDisablesCompression()) {
    std::cout << "vision compression disabled by the Step 28 escape hatch;"
                 " skipping the Format 2 compression case\n";
    return;
  }
  constexpr std::uint32_t side = 512;
  const auto image = SmoothRgbImage(side);
  const std::size_t raw_bytes = image.pixels.size();
  const auto prompt = BuildWirePrompt({image}, "enc-sha");
  const auto encoded = EncodeWireContext(prompt);

  Require(FirstImageCodec(encoded) == 1, "512x512 pixels ride a zlib payload");
  Require(encoded.size() < raw_bytes / 4,
          "512x512 context is under a quarter of the raw pixels");

  const auto decoded = DecodeWireContext(encoded, "enc-sha");
  Require(decoded->prompt->images.size() == 1, "one decoded image");
  Require(decoded->prompt->images[0].pixels->pixels == image.pixels,
          "decoded pixels are bit-identical");
  Require(decoded->prompt->images[0].grid == prompt->images[0].grid,
          "decoded grid matches");
  Require(decoded->prompt->images[0].prefix_identity ==
              prompt->images[0].prefix_identity,
          "decoded prefix identity is bit-exact");
  Require(decoded->prompt->cache_identity == prompt->cache_identity,
          "decoded cache identity is bit-exact");
  Require(decoded->prompt->tokens == prompt->tokens, "decoded tokens match");
}

void TestFormat2IncompressibleFallsBackToRaw() {
  if (VisionCompressionDisabled() || EnvDisablesCompression()) {
    std::cout << "vision compression disabled by the Step 28 escape hatch;"
                 " skipping the Format 2 raw-fallback case\n";
    return;
  }
  constexpr std::uint32_t side = 512;
  const auto image = NoiseRgbImage(side);
  const std::size_t raw_bytes = image.pixels.size();
  const auto prompt = BuildWirePrompt({image}, "enc-sha");
  const auto encoded = EncodeWireContext(prompt);

  Require(FirstImageCodec(encoded) == 0, "noise falls back to the raw codec");
  // Raw pixels plus the shared header (283 image tokens here) and the Format 2
  // per-image codec tag; an incompressible image never grows a payload.
  Require(encoded.size() < raw_bytes + 4096,
          "raw fallback does not expand the context");

  const auto decoded = DecodeWireContext(encoded, "enc-sha");
  Require(decoded->prompt->images[0].pixels->pixels == image.pixels,
          "raw fallback decodes bit-identically");
  Require(decoded->prompt->cache_identity == prompt->cache_identity,
          "raw fallback keeps the cache identity");
}

void TestFormat1BackwardCompatibility() {
  constexpr std::uint32_t side = 64;
  const auto image = SmoothRgbImage(side);
  const auto prompt = BuildWirePrompt({image}, "enc-sha");

  setenv("HY4_NO_STEP28_VIS_COMP", "1", 1);
  const auto encoded = EncodeWireContext(prompt);
  unsetenv("HY4_NO_STEP28_VIS_COMP");
  Require(WireReader(encoded).U32() == kWireFormatV1,
          "HY4_NO_STEP28_VIS_COMP=1 emits Format 1");

  // A Format 1 context decodes even though the current build defaults to
  // Format 2, and its pixels and identity survive byte for byte.
  const auto decoded = DecodeWireContext(encoded, "enc-sha");
  Require(decoded->prompt->images[0].pixels->pixels == image.pixels,
          "Format 1 roundtrip pixels");
  Require(decoded->prompt->cache_identity == prompt->cache_identity,
          "Format 1 roundtrip cache identity");
  Require(decoded->prompt->images[0].prefix_identity ==
              prompt->images[0].prefix_identity,
          "Format 1 roundtrip prefix identity");

  if (!VisionCompressionDisabled() && !EnvDisablesCompression()) {
    Require(WireReader(EncodeWireContext(prompt)).U32() == kWireFormatV2,
            "clearing the escape hatch restores Format 2");
  }
}

// A single-image Format 2 stream with hand-written pixel metadata, so the
// rejection paths can be reached without a matching identity.
std::vector<std::uint8_t> RawFormat2Stream(std::uint32_t width,
                                           std::uint32_t height,
                                           std::uint32_t raw_size,
                                           std::uint32_t codec,
                                           std::span<const std::uint8_t> payload) {
  std::vector<std::uint8_t> out;
  PushWireU32(out, kWireFormatV2);
  PushWireU32(out, 0);  // empty cache identity
  PushWireU32(out, 2);  // two tokens
  PushWireU32(out, 0);
  PushWireU32(out, 0);
  PushWireU32(out, 1);  // one rope grid
  PushWireU32(out, 0);  // grid offset
  PushWireU32(out, 1);  // grid height
  PushWireU32(out, 2);  // grid width
  PushWireU32(out, 1);  // one image
  PushWireU32(out, 0);
  PushWireU32(out, 1);
  PushWireU32(out, 2);
  PushWireU32(out, width);
  PushWireU32(out, height);
  PushWireU32(out, raw_size);
  PushWireU32(out, codec);
  PushWireU32(out, static_cast<std::uint32_t>(payload.size()));
  out.insert(out.end(), payload.begin(), payload.end());
  return out;
}

void TestFormat2RejectsInvalidPayloads() {
  const std::vector<std::uint8_t> raw_payload(12, 0x40);
  const std::vector<std::uint8_t> corrupt_payload(12, 0xFF);

  const auto wrong_size =
      RawFormat2Stream(2, 2, 13, 0, std::span<const std::uint8_t>(raw_payload));
  RequireInvalidArgument(
      [&] { (void)hy4::DecodeHy4ImageContext(wrong_size, 8192, "enc-sha"); },
      "pixels are invalid", "wrong raw_size is rejected");

  // Declared dimensions that pass the raw-size check but overflow the pixel
  // budget have to be rejected before the payload is even looked at.
  const auto oversized = RawFormat2Stream(
      16384, 8192, 16384U * 8192U * 3U, 0,
      std::span<const std::uint8_t>(raw_payload));
  RequireInvalidArgument(
      [&] { (void)hy4::DecodeHy4ImageContext(oversized, 8192, "enc-sha"); },
      "pixels are invalid", "oversized image dimensions are rejected");

  const auto unknown_codec =
      RawFormat2Stream(2, 2, 12, 7, std::span<const std::uint8_t>(raw_payload));
  RequireInvalidArgument(
      [&] { (void)hy4::DecodeHy4ImageContext(unknown_codec, 8192, "enc-sha"); },
      "codec is unknown", "unknown pixel codec is rejected");

  const auto corrupt = RawFormat2Stream(2, 2, 12, 1,
                                        std::span<const std::uint8_t>(
                                            corrupt_payload));
  RequireInvalidArgument(
      [&] { (void)hy4::DecodeHy4ImageContext(corrupt, 8192, "enc-sha"); },
      "compressed pixels are invalid", "corrupt zlib payload is rejected");

  const auto raw_mismatch =
      RawFormat2Stream(2, 2, 12, 0,
                       std::span<const std::uint8_t>(raw_payload).first(8));
  RequireInvalidArgument(
      [&] { (void)hy4::DecodeHy4ImageContext(raw_mismatch, 8192, "enc-sha"); },
      "pixels are invalid", "raw payload shorter than raw_size is rejected");

  auto unknown_format = RawFormat2Stream(
      2, 2, 12, 0, std::span<const std::uint8_t>(raw_payload));
  unknown_format[0] = 9;
  RequireInvalidArgument(
      [&] { (void)hy4::DecodeHy4ImageContext(unknown_format, 8192, "enc-sha"); },
      "format is unknown", "unknown wire format is rejected");
}

}  // namespace

int main() {
  TestResizeBounds();
  TestRopeLayout();
  TestPrepareAndRoundtrip();
  TestFormat2CompressesAndRoundTrips();
  TestFormat2IncompressibleFallsBackToRaw();
  TestFormat1BackwardCompatibility();
  TestFormat2RejectsInvalidPayloads();
  std::cout << "hy4_flash vision_prompt_test: ok\n";
  return 0;
}
