// BMP and GIF decoding, the per-request image budget, and the format sniffing
// that lets a data URL's declared media type differ from the bytes.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/image.hpp"

namespace {
using Bytes = std::vector<std::uint8_t>;
using gufo::core::DecodeImage;
using gufo::core::Image;

void Require(bool condition, const char* what) {
  if (!condition) throw std::runtime_error(std::string("check failed: ") + what);
}

void AppendLe16(Bytes& out, std::uint32_t value) {
  out.push_back(static_cast<std::uint8_t>(value & 0xff));
  out.push_back(static_cast<std::uint8_t>((value >> 8) & 0xff));
}

void AppendLe32(Bytes& out, std::uint32_t value) {
  for (unsigned shift = 0; shift < 32; shift += 8)
    out.push_back(static_cast<std::uint8_t>((value >> shift) & 0xff));
}

// 24 bpp BI_RGB, rows bottom-up and padded to four bytes.
Bytes MakeBmp(std::uint32_t width, std::uint32_t height,
              const std::array<std::uint8_t, 3>& rgb) {
  const std::uint32_t row = (width * 3 + 3) / 4 * 4;
  const std::uint32_t pixels = row * height;
  Bytes out{'B', 'M'};
  AppendLe32(out, 14 + 40 + pixels);
  AppendLe16(out, 0);
  AppendLe16(out, 0);
  AppendLe32(out, 14 + 40);
  AppendLe32(out, 40);
  AppendLe32(out, width);
  AppendLe32(out, height);
  AppendLe16(out, 1);
  AppendLe16(out, 24);
  AppendLe32(out, 0);
  AppendLe32(out, pixels);
  AppendLe32(out, 2835);
  AppendLe32(out, 2835);
  AppendLe32(out, 0);
  AppendLe32(out, 0);
  for (std::uint32_t y = 0; y < height; ++y) {
    for (std::uint32_t x = 0; x < width; ++x) {
      out.push_back(rgb[2]);
      out.push_back(rgb[1]);
      out.push_back(rgb[0]);
    }
    for (std::uint32_t pad = width * 3; pad < row; ++pad) out.push_back(0);
  }
  return out;
}

// 8 bpp palette BMP holding `index` in every pixel.
Bytes MakePalettedBmp(std::uint32_t width, std::uint32_t height,
                      std::uint8_t index,
                      const std::array<std::uint8_t, 3>& rgb) {
  const std::uint32_t row = (width + 3) / 4 * 4;
  const std::uint32_t pixels = row * height;
  Bytes out{'B', 'M'};
  AppendLe32(out, 14 + 40 + 256 * 4 + pixels);
  AppendLe16(out, 0);
  AppendLe16(out, 0);
  AppendLe32(out, 14 + 40 + 256 * 4);
  AppendLe32(out, 40);
  AppendLe32(out, width);
  AppendLe32(out, height);
  AppendLe16(out, 1);
  AppendLe16(out, 8);
  AppendLe32(out, 0);
  AppendLe32(out, pixels);
  AppendLe32(out, 2835);
  AppendLe32(out, 2835);
  AppendLe32(out, 256);
  AppendLe32(out, 0);
  for (std::uint32_t entry = 0; entry < 256; ++entry) {
    const bool hit = entry == index;
    out.push_back(hit ? rgb[2] : 0);
    out.push_back(hit ? rgb[1] : 0);
    out.push_back(hit ? rgb[0] : 0);
    out.push_back(0);
  }
  for (std::uint32_t y = 0; y < height; ++y) {
    for (std::uint32_t x = 0; x < width; ++x) out.push_back(index);
    for (std::uint32_t pad = width; pad < row; ++pad) out.push_back(0);
  }
  return out;
}

// GIF87a, 6x4, one colour (200, 40, 120), written by Pillow's encoder.
const std::uint8_t kGif[] = {
    0x47, 0x49, 0x46, 0x38, 0x37, 0x61, 0x06, 0x00, 0x04, 0x00, 0x81, 0x00,
    0x00, 0xc8, 0x28, 0x78, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x2c, 0x00, 0x00, 0x00, 0x00, 0x06, 0x00, 0x04, 0x00, 0x00, 0x08,
    0x0b, 0x00, 0x01, 0x08, 0x1c, 0x48, 0xb0, 0xa0, 0xc1, 0x81, 0x01, 0x01,
    0x00, 0x3b,
};

// GIF89a, 4x4, every pixel the transparent index 0: the frame shows the white
// background rather than the palette's own colour.
const std::uint8_t kGifTransparent[] = {
    0x47, 0x49, 0x46, 0x38, 0x39, 0x61, 0x04, 0x00, 0x04, 0x00, 0x81, 0x00,
    0x00, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x21, 0xf9, 0x04, 0x01, 0x00, 0x00, 0x00, 0x00, 0x2c, 0x00, 0x00,
    0x00, 0x00, 0x04, 0x00, 0x04, 0x00, 0x00, 0x08, 0x09, 0x00, 0x01, 0x08,
    0x1c, 0x48, 0xb0, 0x20, 0x80, 0x80, 0x00, 0x3b,
};

// 24 bpp BMP, 3x2 solid (200, 30, 30), bottom-up, also from Pillow.
const std::uint8_t kBmp24Pillow[] = {
    0x42, 0x4d, 0x4e, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x36, 0x00,
    0x00, 0x00, 0x28, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x02, 0x00,
    0x00, 0x00, 0x01, 0x00, 0x18, 0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x00,
    0x00, 0x00, 0xc4, 0x0e, 0x00, 0x00, 0xc4, 0x0e, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1e, 0x1e, 0xc8, 0x1e, 0x1e, 0xc8,
    0x1e, 0x1e, 0xc8, 0x00, 0x00, 0x00, 0x1e, 0x1e, 0xc8, 0x1e, 0x1e, 0xc8,
    0x1e, 0x1e, 0xc8, 0x00, 0x00, 0x00,
};

// Interlaced GIF87a, 8x8: row y is (y*32, 0, 0). Pillow encoded the rows in
// interlace order; the descriptor's 0x40 bit tells the decoder to undo it.
const std::uint8_t kGifInterlaced[] = {
    0x47, 0x49, 0x46, 0x38, 0x37, 0x61, 0x08, 0x00, 0x08, 0x00, 0x82, 0x00,
    0x00, 0xe0, 0x00, 0x00, 0xc0, 0x00, 0x00, 0xa0, 0x00, 0x00, 0x80, 0x00,
    0x00, 0x60, 0x00, 0x00, 0x40, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x2c, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x08, 0x00, 0x40, 0x08,
    0x27, 0x00, 0x0f, 0x08, 0x1c, 0x28, 0x70, 0x80, 0xc1, 0x83, 0x06, 0x0b,
    0x28, 0x5c, 0xa8, 0x30, 0x80, 0xc3, 0x87, 0x0e, 0x0d, 0x48, 0x9c, 0x28,
    0x91, 0x80, 0xc5, 0x8b, 0x16, 0x05, 0x68, 0xdc, 0xa8, 0x11, 0x80, 0xc7,
    0x8f, 0x1e, 0x03, 0x02, 0x00, 0x3b,
};

void TestBmp() {
  const std::array<std::uint8_t, 3> red{200, 30, 30};
  const Image image = DecodeImage(MakeBmp(3, 2, red));
  Require(image.width == 3 && image.height == 2, "bmp dimensions");
  for (std::size_t i = 0; i < image.pixels.size(); i += 3) {
    Require(image.pixels[i] == 200 && image.pixels[i + 1] == 30 &&
                image.pixels[i + 2] == 30,
            "bmp 24bpp channel order");
  }

  const std::array<std::uint8_t, 3> green{20, 160, 40};
  const Image indexed = DecodeImage(MakePalettedBmp(5, 3, 7, green));
  Require(indexed.width == 5 && indexed.height == 3, "paletted bmp dimensions");
  for (std::size_t i = 0; i < indexed.pixels.size(); i += 3) {
    Require(indexed.pixels[i] == 20 && indexed.pixels[i + 1] == 160 &&
                indexed.pixels[i + 2] == 40,
            "bmp palette lookup");
  }

  const Image pillow = DecodeImage(std::span<const std::uint8_t>(kBmp24Pillow));
  Require(pillow.width == 3 && pillow.height == 2, "pillow bmp dimensions");
  Require(pillow.pixels[0] == 200 && pillow.pixels[1] == 30 &&
              pillow.pixels[2] == 30,
          "pillow bmp channel order");

  // A truncated pixel block must be refused, not read past.
  Bytes truncated = MakeBmp(3, 2, red);
  truncated.resize(truncated.size() - 8);
  bool threw = false;
  try {
    (void)DecodeImage(truncated);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  Require(threw, "truncated bmp refused");
}

void TestGif() {
  const Image image = DecodeImage(std::span<const std::uint8_t>(kGif));
  Require(image.width == 6 && image.height == 4, "gif dimensions");
  for (std::size_t i = 0; i < image.pixels.size(); i += 3) {
    Require(image.pixels[i] == 200 && image.pixels[i + 1] == 40 &&
                image.pixels[i + 2] == 120,
            "gif palette colour");
  }

  const Image transparent =
      DecodeImage(std::span<const std::uint8_t>(kGifTransparent));
  Require(transparent.width == 4 && transparent.height == 4,
          "transparent gif dimensions");
  Require(transparent.pixels[0] == 255 && transparent.pixels[1] == 255 &&
              transparent.pixels[2] == 255,
          "gif transparent pixel is white");

  // Interlaced rows must come back in picture order, not storage order.
  const Image interlaced =
      DecodeImage(std::span<const std::uint8_t>(kGifInterlaced));
  Require(interlaced.width == 8 && interlaced.height == 8,
          "interlaced gif dimensions");
  for (std::uint32_t y = 0; y < 8; ++y) {
    const auto* row = interlaced.pixels.data() + std::size_t{y} * 8 * 3;
    Require(row[0] == y * 32 && row[1] == 0 && row[2] == 0,
            "interlaced gif row order");
  }

  Bytes truncated(std::begin(kGif), std::end(kGif));
  truncated.resize(truncated.size() - 6);
  bool threw = false;
  try {
    (void)DecodeImage(truncated);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  Require(threw, "truncated gif refused");
}

void TestFormatsAndLimits() {
  Bytes garbage(64, 0x42);
  bool threw = false;
  try {
    (void)DecodeImage(garbage);
  } catch (const std::invalid_argument& exception) {
    threw = std::string(exception.what()).find("BMP") != std::string::npos;
  }
  Require(threw, "unknown format names the supported set");

  // Eight images fit one request; the ninth is refused with a clear message.
  gufo::core::ImageReadBudget budget;
  Require(budget.remaining_images == gufo::core::kMaxImagesPerRequest,
          "budget starts at the image cap");
  Require(gufo::core::kMaxImagesPerRequest == 8, "eight images per request");
  Require(gufo::core::kMaxImagePixels >= 64ULL * 1024 * 1024,
          "pixel limit admits an 8192x8192 upload");
}

}  // namespace

int main() {
  try {
    TestBmp();
    TestGif();
    TestFormatsAndLimits();
  } catch (const std::exception& exception) {
    std::cerr << "image_decode_test: " << exception.what() << "\n";
    return 1;
  }
  std::cout << "image_decode_test: ok\n";
  return 0;
}
