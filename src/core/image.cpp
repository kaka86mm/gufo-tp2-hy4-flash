#include "src/core/image.hpp"

#include <curl/curl.h>
#include <gufo/png_decode.h>
#include <jpeglib.h>
#include <webp/decode.h>

#include <algorithm>
#include <array>
#include <csetjmp>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

#include "src/core/base64.hpp"
#include "src/core/platform/socket.hpp"

namespace gufo::core {
namespace {

void ValidateDimensions(std::uint32_t width, std::uint32_t height) {
  if (width == 0 || height == 0 ||
      std::uint64_t{width} * height > kMaxImagePixels) {
    throw std::invalid_argument(
        "image dimensions exceed the decoded pixel limit");
  }
}

struct JpegError {
  jpeg_error_mgr manager{};
  std::jmp_buf jump;
};

struct JpegDecoder {
  jpeg_decompress_struct decoder{};
  JpegError error;
  Image image;
  std::vector<std::uint8_t> cmyk_row;
  bool created{false};
  ~JpegDecoder() {
    if (created)
      jpeg_destroy_decompress(&decoder);
  }
};

Image DecodeJpeg(std::span<const std::uint8_t> bytes) {
  // Keep every modified C++ object on the heap, outside libjpeg's longjmp.
  auto state = std::make_unique<JpegDecoder>();
  state->decoder.err = jpeg_std_error(&state->error.manager);
  state->error.manager.error_exit = [](j_common_ptr common) {
    std::longjmp(reinterpret_cast<JpegError*>(common->err)->jump, 1);
  };
  state->error.manager.output_message = [](j_common_ptr) {};
  if (setjmp(state->error.jump) != 0) {
    throw std::invalid_argument("invalid JPEG image");
  }
  jpeg_create_decompress(&state->decoder);
  state->created = true;
  jpeg_mem_src(&state->decoder, bytes.data(), bytes.size());
  if (jpeg_read_header(&state->decoder, TRUE) != JPEG_HEADER_OK) {
    throw std::invalid_argument("invalid JPEG header");
  }
  ValidateDimensions(state->decoder.image_width, state->decoder.image_height);
  const bool cmyk = state->decoder.jpeg_color_space == JCS_CMYK ||
                    state->decoder.jpeg_color_space == JCS_YCCK;
  state->decoder.out_color_space = cmyk ? JCS_CMYK : JCS_RGB;
  jpeg_start_decompress(&state->decoder);
  state->image.width = state->decoder.output_width;
  state->image.height = state->decoder.output_height;
  state->image.pixels.resize(std::size_t{state->image.width} *
                             state->image.height * 3);
  if (cmyk)
    state->cmyk_row.resize(std::size_t{state->image.width} * 4);
  while (state->decoder.output_scanline < state->decoder.output_height) {
    auto* rgb =
        state->image.pixels.data() +
        std::size_t{state->decoder.output_scanline} * state->image.width * 3;
    JSAMPROW row = cmyk ? state->cmyk_row.data() : rgb;
    if (jpeg_read_scanlines(&state->decoder, &row, 1) != 1) {
      throw std::invalid_argument("truncated JPEG image");
    }
    if (cmyk) {
      // Pillow decodes JPEG CMYK with inverted channels, then converts to RGB.
      for (std::size_t x = 0; x < state->image.width; ++x) {
        for (std::size_t c = 0; c < 3; ++c) {
          const unsigned product =
              unsigned{row[x * 4 + c]} * row[x * 4 + 3] + 128;
          rgb[x * 3 + c] =
              static_cast<std::uint8_t>((product + (product >> 8)) >> 8);
        }
      }
    }
  }
  jpeg_finish_decompress(&state->decoder);
  if (state->error.manager.num_warnings != 0)
    throw std::invalid_argument("corrupt or truncated JPEG image");
  return std::move(state->image);
}

void CheckPng(GufoPngStatus status) {
  if (status == GUFO_PNG_INVALID)
    throw std::invalid_argument("invalid PNG image");
  if (status != GUFO_PNG_OK)
    throw std::runtime_error("PNG decoder failed");
}

struct PngDecoderClose {
  void operator()(GufoPngDecoder* decoder) const { gufo_png_close(decoder); }
};

Image DecodePng(std::span<const std::uint8_t> bytes) {
  GufoPngDecoder* opened = nullptr;
  GufoPngDimensions size{};
  const GufoPngStatus status =
      gufo_png_open(bytes.data(), bytes.size(), &opened, &size);
  const std::unique_ptr<GufoPngDecoder, PngDecoderClose> decoder(opened);
  CheckPng(status);
  ValidateDimensions(size.width, size.height);
  Image image{size.width, size.height, {}};
  image.pixels.resize(std::size_t{image.width} * image.height * 3);
  CheckPng(gufo_png_decode_rgb8(decoder.get(), image.pixels.data(),
                                image.pixels.size()));
  return image;
}

// Bounds-checked TIFF orientation; shared by JPEG APP1 and PNG eXIf.
unsigned TiffOrientation(std::span<const std::uint8_t> data) {
  if (data.size() < 8)
    return 1;
  const bool little = data[0] == 'I' && data[1] == 'I';
  if (!little && !(data[0] == 'M' && data[1] == 'M'))
    return 1;
  const auto read = [&](std::size_t pos, std::size_t size) -> std::uint32_t {
    if (pos > data.size() || size > data.size() - pos)
      return 0;
    std::uint32_t value = 0;
    for (std::size_t i = 0; i < size; ++i) {
      value |= std::uint32_t{data[pos + i]}
               << (8 * (little ? i : size - 1 - i));
    }
    return value;
  };
  if (read(2, 2) != 42)
    return 1;
  const std::size_t ifd = read(4, 4);
  if (ifd > data.size() || data.size() - ifd < 2)
    return 1;
  const std::size_t count = read(ifd, 2);
  if (count > (data.size() - ifd - 2) / 12)
    return 1;
  for (std::size_t i = 0; i < count; ++i) {
    const auto p = ifd + 2 + i * 12;
    if (read(p, 2) == 0x112 && read(p + 2, 2) == 3 && read(p + 4, 4) == 1) {
      const unsigned value = read(p + 8, 2);
      return value >= 1 && value <= 8 ? value : 1;
    }
  }
  return 1;
}

unsigned JpegOrientation(std::span<const std::uint8_t> bytes) {
  for (std::size_t offset = 2; offset < bytes.size();) {
    if (bytes[offset] != 0xff)
      break;
    // JPEG permits repeated FF fill bytes before a marker.
    while (offset < bytes.size() && bytes[offset] == 0xff)
      ++offset;
    if (offset == bytes.size())
      break;
    const auto marker = bytes[offset++];
    if (marker == 0xda || marker == 0xd9)
      break;
    if (marker == 0x01 || marker == 0xd8 || (marker >= 0xd0 && marker <= 0xd7))
      continue;
    if (bytes.size() - offset < 2)
      break;
    const std::size_t length =
        (unsigned{bytes[offset]} << 8) | bytes[offset + 1];
    if (length < 2 || length > bytes.size() - offset)
      break;
    const auto data = bytes.subspan(offset + 2, length - 2);
    if (marker == 0xe1 && data.size() >= 14 &&
        std::memcmp(data.data(), "Exif\0\0", 6) == 0) {
      return TiffOrientation(data.subspan(6));
    }
    offset += length;
  }
  return 1;
}

unsigned PngOrientation(std::span<const std::uint8_t> bytes) {
  for (std::size_t offset = 8; offset + 12 <= bytes.size();) {
    const std::size_t length = (std::uint32_t{bytes[offset]} << 24) |
                               (std::uint32_t{bytes[offset + 1]} << 16) |
                               (std::uint32_t{bytes[offset + 2]} << 8) |
                               bytes[offset + 3];
    if (length > bytes.size() - offset - 12)
      break;
    if (std::memcmp(bytes.data() + offset + 4, "eXIf", 4) == 0) {
      return TiffOrientation(bytes.subspan(offset + 8, length));
    }
    offset += length + 12;
  }
  return 1;
}

Image Orient(Image image, unsigned orientation) {
  if (orientation == 1)
    return image;
  const bool transpose = orientation >= 5;
  Image result{transpose ? image.height : image.width,
               transpose ? image.width : image.height,
               std::vector<std::uint8_t>(image.pixels.size())};
  for (std::uint32_t y = 0; y < result.height; ++y) {
    for (std::uint32_t x = 0; x < result.width; ++x) {
      std::uint32_t sx = x;
      std::uint32_t sy = y;
      switch (orientation) {
        case 2:
          sx = image.width - 1 - x;
          break;
        case 3:
          sx = image.width - 1 - x;
          sy = image.height - 1 - y;
          break;
        case 4:
          sy = image.height - 1 - y;
          break;
        case 5:
          sx = y;
          sy = x;
          break;
        case 6:
          sx = y;
          sy = image.height - 1 - x;
          break;
        case 7:
          sx = image.width - 1 - y;
          sy = image.height - 1 - x;
          break;
        case 8:
          sx = image.width - 1 - y;
          sy = x;
          break;
        default:
          break;
      }
      std::copy_n(
          image.pixels.data() + (std::size_t{sy} * image.width + sx) * 3, 3,
          result.pixels.data() + (std::size_t{y} * result.width + x) * 3);
    }
  }
  return result;
}

std::vector<std::uint8_t> DecodeBase64(std::string_view input) {
  if (input.empty() || input.size() % 4 != 0 ||
      input.size() > ((kMaxEncodedImageBytes + 2) / 3) * 4) {
    throw std::invalid_argument("invalid or oversized base64 image");
  }
  std::vector<std::uint8_t> output;
  switch (core::DecodeBase64(input, {.max_decoded = kMaxEncodedImageBytes},
                             output)) {
    case core::Base64Status::kOk:
      return output;
    case core::Base64Status::kPadding:
      throw std::invalid_argument("invalid base64 image padding");
    case core::Base64Status::kNonCanonical:
      throw std::invalid_argument("noncanonical base64 image");
    case core::Base64Status::kTooLong:
      throw std::invalid_argument("image exceeds encoded byte limit");
    case core::Base64Status::kLength:
    case core::Base64Status::kAfterPadding:
    case core::Base64Status::kCharacter:
      break;
  }
  throw std::invalid_argument("invalid base64 image character");
}

// WebP, lossy or lossless; like PNG, alpha is dropped rather than blended.
Image DecodeWebp(std::span<const std::uint8_t> bytes) {
  int width = 0;
  int height = 0;
  if (WebPGetInfo(bytes.data(), bytes.size(), &width, &height) == 0)
    throw std::invalid_argument("invalid WebP image");
  ValidateDimensions(static_cast<std::uint32_t>(width),
                     static_cast<std::uint32_t>(height));
  Image image{static_cast<std::uint32_t>(width),
              static_cast<std::uint32_t>(height),
              {}};
  image.pixels.resize(std::size_t{image.width} * image.height * 3);
  if (WebPDecodeRGBInto(bytes.data(), bytes.size(), image.pixels.data(),
                        image.pixels.size(),
                        static_cast<int>(image.width) * 3) == nullptr)
    throw std::invalid_argument("invalid WebP image");
  return image;
}

// Uncompressed and bit-field BMP: 1/4/8 bpp palette, 16/24/32 bpp truecolour.
// RLE-compressed BMPs are rare enough that a clear refusal beats a decoder.
Image DecodeBmp(std::span<const std::uint8_t> bytes) {
  const auto u16 = [&](std::size_t at) -> std::uint32_t {
    if (bytes.size() - at < 2) throw std::invalid_argument("truncated BMP image");
    return std::uint32_t{bytes[at]} | (std::uint32_t{bytes[at + 1]} << 8);
  };
  const auto u32 = [&](std::size_t at) -> std::uint32_t {
    if (bytes.size() - at < 4) throw std::invalid_argument("truncated BMP image");
    return std::uint32_t{bytes[at]} | (std::uint32_t{bytes[at + 1]} << 8) |
           (std::uint32_t{bytes[at + 2]} << 16) |
           (std::uint32_t{bytes[at + 3]} << 24);
  };
  if (bytes.size() < 26) throw std::invalid_argument("truncated BMP image");
  const std::uint32_t data_offset = u32(10);
  const std::uint32_t header_size = u32(14);
  if (header_size < 12 || bytes.size() - 14 < header_size)
    throw std::invalid_argument("invalid BMP header");
  std::int32_t width = 0;
  std::int32_t height = 0;
  std::uint32_t planes = 1;
  std::uint32_t bpp = 0;
  std::uint32_t compression = 0;
  if (header_size >= 40) {
    width = static_cast<std::int32_t>(u32(18));
    height = static_cast<std::int32_t>(u32(22));
    planes = u16(26);
    bpp = u16(28);
    compression = u32(30);
  } else {  // BITMAPCOREHEADER: uint16 dimensions
    width = static_cast<std::int32_t>(u16(18));
    height = static_cast<std::int32_t>(u16(20));
    planes = u16(22);
    bpp = u16(24);
  }
  if (planes != 1) throw std::invalid_argument("invalid BMP plane count");
  // A negative height stores the rows bottom-up as usual but top-down first.
  const bool top_down = height < 0;
  const std::int64_t abs_height = height < 0 ? -std::int64_t{height} : height;
  if (width <= 0 || abs_height <= 0)
    throw std::invalid_argument("invalid BMP dimensions");
  ValidateDimensions(static_cast<std::uint32_t>(width),
                     static_cast<std::uint32_t>(abs_height));
  if (compression != 0 && compression != 3)
    throw std::invalid_argument(
        "compressed BMP images are not supported; use PNG");

  std::uint32_t red_mask = 0, green_mask = 0, blue_mask = 0;
  std::size_t palette_at = 14 + header_size;
  std::size_t palette_entries = 0;
  if (bpp <= 8) {
    palette_entries = u32(46);
    if (palette_entries == 0) palette_entries = std::size_t{1} << bpp;
  }
  if (compression == 3) {  // BI_BITFIELDS: masks follow the 40-byte header
    if (bpp != 16 && bpp != 32)
      throw std::invalid_argument("invalid BMP bit-field image");
    std::size_t mask_at = 14 + 40;
    if (header_size >= 52) mask_at = 14 + 40;  // V4/V5 store them in-header
    red_mask = u32(mask_at);
    green_mask = u32(mask_at + 4);
    blue_mask = u32(mask_at + 8);
    if (header_size < 52) palette_at = mask_at + 12;
  }

  const auto* palette = bytes.data() + palette_at;
  const auto palette_stride = header_size >= 40 ? 4U : 3U;
  if (palette_entries != 0 &&
      (bytes.size() - palette_at < palette_entries * palette_stride))
    throw std::invalid_argument("truncated BMP palette");

  const std::uint64_t row_bytes =
      (std::uint64_t{static_cast<std::uint32_t>(width)} * bpp + 31) / 32 * 4;
  if (data_offset > bytes.size() ||
      row_bytes * static_cast<std::uint64_t>(abs_height) >
          bytes.size() - data_offset)
    throw std::invalid_argument("truncated BMP pixel data");

  const auto channel = [](std::uint32_t value, std::uint32_t mask) {
    if (mask == 0) return 0.0;
    unsigned shift = 0;
    while ((mask & 1U) == 0) {
      mask >>= 1;
      ++shift;
    }
    const std::uint32_t raw = (value & mask) >> shift;
    return static_cast<double>(raw) / static_cast<double>(mask);
  };

  Image image{static_cast<std::uint32_t>(width),
              static_cast<std::uint32_t>(abs_height),
              {}};
  image.pixels.resize(std::size_t{image.width} * image.height * 3);
  for (std::int64_t y = 0; y < abs_height; ++y) {
    const std::int64_t src_row = top_down ? y : abs_height - 1 - y;
    const auto* row =
        bytes.data() + data_offset + static_cast<std::size_t>(src_row * row_bytes);
    auto* out = image.pixels.data() + static_cast<std::size_t>(y) *
                                          image.width * 3;
    for (std::uint32_t x = 0; x < image.width; ++x) {
      std::uint32_t r = 0, g = 0, b = 0;
      switch (bpp) {
        case 1:
        case 4:
        case 8: {
          const std::uint32_t bit = x * bpp;
          const std::uint32_t raw =
              (std::uint32_t{row[bit / 8]} >> (8 - bpp - bit % 8)) &
              ((1U << bpp) - 1U);
          if (raw >= palette_entries)
            throw std::invalid_argument("BMP palette index out of range");
          const auto* entry = palette + raw * palette_stride;
          b = entry[0];
          g = entry[1];
          r = entry[2];
          break;
        }
        case 16: {
          const std::uint32_t raw =
              std::uint32_t{row[x * 2]} | (std::uint32_t{row[x * 2 + 1]} << 8);
          if (compression == 3) {
            r = static_cast<std::uint32_t>(channel(raw, red_mask) * 255.0 + 0.5);
            g = static_cast<std::uint32_t>(channel(raw, green_mask) * 255.0 + 0.5);
            b = static_cast<std::uint32_t>(channel(raw, blue_mask) * 255.0 + 0.5);
          } else {  // BI_RGB 16 bpp is X1R5G5B5
            r = (raw >> 10 & 0x1f) << 3;
            g = (raw >> 5 & 0x1f) << 3;
            b = (raw & 0x1f) << 3;
            r |= r >> 5;
            g |= g >> 5;
            b |= b >> 5;
          }
          break;
        }
        case 24:
          b = row[x * 3];
          g = row[x * 3 + 1];
          r = row[x * 3 + 2];
          break;
        case 32: {
          const std::uint32_t raw = std::uint32_t{row[x * 4]} |
                                    (std::uint32_t{row[x * 4 + 1]} << 8) |
                                    (std::uint32_t{row[x * 4 + 2]} << 16);
          if (compression == 3) {
            r = static_cast<std::uint32_t>(channel(raw, red_mask) * 255.0 + 0.5);
            g = static_cast<std::uint32_t>(channel(raw, green_mask) * 255.0 + 0.5);
            b = static_cast<std::uint32_t>(channel(raw, blue_mask) * 255.0 + 0.5);
          } else {
            b = raw & 0xff;
            g = (raw >> 8) & 0xff;
            r = (raw >> 16) & 0xff;
          }
          break;
        }
        default:
          throw std::invalid_argument("unsupported BMP bit depth");
      }
      out[x * 3] = static_cast<std::uint8_t>(r);
      out[x * 3 + 1] = static_cast<std::uint8_t>(g);
      out[x * 3 + 2] = static_cast<std::uint8_t>(b);
    }
  }
  return image;
}

// The first frame of a GIF, composited on white where the frame is
// transparent: a chat client that sends a logo expects the visible picture,
// not its alpha channel.
Image DecodeGif(std::span<const std::uint8_t> bytes) {
  if (bytes.size() < 13) throw std::invalid_argument("truncated GIF image");
  const std::uint32_t screen_width =
      std::uint32_t{bytes[6]} | (std::uint32_t{bytes[7]} << 8);
  const std::uint32_t screen_height =
      std::uint32_t{bytes[8]} | (std::uint32_t{bytes[9]} << 8);
  const std::uint8_t flags = bytes[10];
  ValidateDimensions(screen_width, screen_height);
  std::size_t at = 13;
  std::vector<std::array<std::uint8_t, 3>> global_table;
  if (flags & 0x80) {
    const std::size_t entries = std::size_t{2} << (flags & 7);
    if (bytes.size() - at < entries * 3)
      throw std::invalid_argument("truncated GIF colour table");
    global_table.resize(entries);
    for (std::size_t i = 0; i < entries; ++i) {
      global_table[i] = {bytes[at], bytes[at + 1], bytes[at + 2]};
      at += 3;
    }
  }
  const auto skip_sub_blocks = [&]() {
    while (true) {
      if (at >= bytes.size()) throw std::invalid_argument("truncated GIF block");
      const std::size_t size = bytes[at++];
      if (size == 0) return;
      if (bytes.size() - at < size)
        throw std::invalid_argument("truncated GIF block");
      at += size;
    }
  };
  while (true) {
    if (at >= bytes.size()) throw std::invalid_argument("GIF has no image");
    const std::uint8_t introducer = bytes[at++];
    if (introducer == 0x21) {  // extension: label, then sub-blocks
      if (at >= bytes.size()) throw std::invalid_argument("truncated GIF block");
      ++at;
      skip_sub_blocks();
      continue;
    }
    if (introducer != 0x2c)
      throw std::invalid_argument("invalid GIF image introducer");
    break;
  }
  if (bytes.size() - at < 9) throw std::invalid_argument("truncated GIF image");
  const std::uint32_t left =
      std::uint32_t{bytes[at]} | (std::uint32_t{bytes[at + 1]} << 8);
  const std::uint32_t top =
      std::uint32_t{bytes[at + 2]} | (std::uint32_t{bytes[at + 3]} << 8);
  const std::uint32_t width =
      std::uint32_t{bytes[at + 4]} | (std::uint32_t{bytes[at + 5]} << 8);
  const std::uint32_t height =
      std::uint32_t{bytes[at + 6]} | (std::uint32_t{bytes[at + 7]} << 8);
  const std::uint8_t image_flags = bytes[at + 8];
  at += 9;
  if (width == 0 || height == 0)
    throw std::invalid_argument("invalid GIF dimensions");
  ValidateDimensions(width, height);
  std::vector<std::array<std::uint8_t, 3>> table = global_table;
  if (image_flags & 0x80) {
    const std::size_t entries = std::size_t{2} << (image_flags & 7);
    if (bytes.size() - at < entries * 3)
      throw std::invalid_argument("truncated GIF colour table");
    table.resize(entries);
    for (std::size_t i = 0; i < entries; ++i) {
      table[i] = {bytes[at], bytes[at + 1], bytes[at + 2]};
      at += 3;
    }
  }
  if (table.empty())
    throw std::invalid_argument("GIF image has no colour table");
  const bool interlaced = (image_flags & 0x40) != 0;
  if (at >= bytes.size()) throw std::invalid_argument("truncated GIF data");
  const unsigned min_code_size = bytes[at++];
  if (min_code_size < 2 || min_code_size > 8)
    throw std::invalid_argument("invalid GIF LZW code size");
  // Concatenate the sub-blocks so the LZW reader sees one stream.
  std::vector<std::uint8_t> data;
  while (true) {
    if (at >= bytes.size()) throw std::invalid_argument("truncated GIF data");
    const std::size_t size = bytes[at++];
    if (size == 0) break;
    if (bytes.size() - at < size)
      throw std::invalid_argument("truncated GIF data");
    data.insert(data.end(), bytes.begin() + static_cast<std::ptrdiff_t>(at),
                bytes.begin() + static_cast<std::ptrdiff_t>(at + size));
    at += size;
  }

  std::vector<std::uint8_t> indices;
  indices.reserve(std::size_t{width} * height);
  const auto clear_code = static_cast<std::uint16_t>(1U << min_code_size);
  const auto end_code = static_cast<std::uint16_t>(clear_code + 1);
  struct Entry {
    std::uint16_t prefix;
    std::uint8_t suffix;
    std::uint8_t first;  // first byte of the string this code stands for
  };
  std::vector<Entry> dictionary(4096);
  for (std::uint32_t i = 0; i < clear_code; ++i)
    dictionary[i] = {0xffff, static_cast<std::uint8_t>(i),
                     static_cast<std::uint8_t>(i)};
  std::uint32_t next_code = static_cast<std::uint32_t>(end_code) + 1;
  unsigned code_bits = min_code_size + 1;
  std::uint32_t bit_buffer = 0;
  unsigned bit_count = 0;
  std::size_t byte_at = 0;
  const auto read_code = [&]() -> std::optional<std::uint32_t> {
    while (bit_count < code_bits) {
      if (byte_at >= data.size()) return std::nullopt;
      bit_buffer |= std::uint32_t{data[byte_at++]} << bit_count;
      bit_count += 8;
    }
    const std::uint32_t code = bit_buffer & ((1U << code_bits) - 1U);
    bit_buffer >>= code_bits;
    bit_count -= code_bits;
    return code;
  };
  const auto emit = [&](Entry entry) {
    std::vector<std::uint8_t> reversed;
    for (std::uint32_t guard = 0; guard < 4096; ++guard) {
      reversed.push_back(entry.suffix);
      if (entry.prefix == 0xffff) break;
      entry = dictionary[entry.prefix];
      if (guard + 1 == 4096) throw std::invalid_argument("invalid GIF LZW chain");
    }
    indices.insert(indices.end(), reversed.rbegin(), reversed.rend());
  };
  std::optional<std::uint32_t> previous;
  while (true) {
    const auto code = read_code();
    if (!code.has_value() || *code == end_code) break;
    if (*code == clear_code) {
      next_code = static_cast<std::uint32_t>(end_code) + 1;
      code_bits = min_code_size + 1;
      previous.reset();
      continue;
    }
    if (*code < next_code && !(*code >= clear_code && *code <= end_code)) {
      emit(dictionary[*code]);
      if (previous.has_value() && next_code < 4096) {
        dictionary[next_code] = {static_cast<std::uint16_t>(*previous),
                                 dictionary[*code].first,
                                 dictionary[*previous].first};
        ++next_code;
        if (next_code == (1U << code_bits) && code_bits < 12) ++code_bits;
      }
      previous = *code;
    } else if (*code == next_code && previous.has_value()) {
      // The code the encoder is about to define: previous + its first byte.
      const auto first = dictionary[*previous].first;
      dictionary[next_code] = {static_cast<std::uint16_t>(*previous), first,
                               dictionary[*previous].first};
      emit(dictionary[next_code]);
      ++next_code;
      if (next_code == (1U << code_bits) && code_bits < 12) ++code_bits;
      previous = next_code - 1;
    } else {
      throw std::invalid_argument("invalid GIF LZW code");
    }
    if (indices.size() > std::size_t{width} * height)
      throw std::invalid_argument("invalid GIF pixel count");
  }
  if (indices.empty()) throw std::invalid_argument("GIF frame has no pixels");

  Image image{screen_width, screen_height, {}};
  image.pixels.assign(std::size_t{image.width} * image.height * 3, 0xff);
  // Interlaced GIFs store rows in four passes over the image.
  const std::array<std::pair<std::uint32_t, std::uint32_t>, 4> passes{{
      {0, 8}, {4, 8}, {2, 4}, {1, 2}}};
  std::size_t source = 0;
  const auto put_row = [&](std::uint32_t src_row, std::uint32_t dst_y) {
    if (dst_y >= image.height) return;
    for (std::uint32_t x = 0; x < width; ++x) {
      if (source >= indices.size()) return;
      const std::uint8_t index = indices[source++];
      const std::uint32_t dst_x = left + x;
      if (dst_x >= image.width) continue;
      const auto& colour = table[index < table.size() ? index : 0];
      auto* pixel = image.pixels.data() +
                    (std::size_t{dst_y} * image.width + dst_x) * 3;
      pixel[0] = colour[0];
      pixel[1] = colour[1];
      pixel[2] = colour[2];
    }
    (void)src_row;
  };
  if (interlaced) {
    std::uint32_t src_row = 0;
    for (const auto& [start, step] : passes) {
      for (std::uint32_t row = start; row < height; row += step) {
        put_row(src_row++, top + row);
      }
    }
  } else {
    for (std::uint32_t row = 0; row < height; ++row) put_row(row, top + row);
  }
  return image;
}

}  // namespace

Image DecodeImage(std::span<const std::uint8_t> bytes) {
  if (bytes.empty() || bytes.size() > kMaxEncodedImageBytes) {
    throw std::invalid_argument("image exceeds encoded byte limit or is empty");
  }
  constexpr std::array<std::uint8_t, 8> kPngSignature{0x89, 'P',  'N',  'G',
                                                      '\r', '\n', 0x1a, '\n'};
  if (bytes.size() >= kPngSignature.size() &&
      std::memcmp(bytes.data(), kPngSignature.data(), kPngSignature.size()) ==
          0) {
    return Orient(DecodePng(bytes), PngOrientation(bytes));
  }
  if (bytes.size() >= 2 && bytes[0] == 0xff && bytes[1] == 0xd8) {
    return Orient(DecodeJpeg(bytes), JpegOrientation(bytes));
  }
  if (bytes.size() >= 12 && std::memcmp(bytes.data(), "RIFF", 4) == 0 &&
      std::memcmp(bytes.data() + 8, "WEBP", 4) == 0) {
    return DecodeWebp(bytes);
  }
  if (bytes.size() >= 2 && bytes[0] == 'B' && bytes[1] == 'M') {
    return DecodeBmp(bytes);
  }
  if (bytes.size() >= 6 && std::memcmp(bytes.data(), "GIF87a", 6) == 0) {
    return DecodeGif(bytes);
  }
  if (bytes.size() >= 6 && std::memcmp(bytes.data(), "GIF89a", 6) == 0) {
    return DecodeGif(bytes);
  }
  throw std::invalid_argument("image must be PNG, JPEG, WebP, BMP or GIF");
}

std::vector<std::uint8_t> ReadImageFile(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input)
    throw std::invalid_argument("cannot open image file");
  const auto length = input.tellg();
  if (length <= 0 ||
      length > static_cast<std::streamoff>(kMaxEncodedImageBytes)) {
    throw std::invalid_argument(
        "image file exceeds encoded byte limit or is empty");
  }
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(length));
  input.seekg(0);
  if (!input.read(reinterpret_cast<char*>(bytes.data()), length)) {
    throw std::invalid_argument("cannot read image file");
  }
  return bytes;
}

enum class MediaKind { kImage, kAudio, kVideo };

static std::vector<std::uint8_t> ReadMediaUrl(std::string_view url,
                                              ImageReadBudget& budget,
                                              MediaKind media_kind);

std::vector<std::uint8_t> ReadImageUrl(std::string_view url,
                                       ImageReadBudget& budget) {
  return ReadMediaUrl(url, budget, MediaKind::kImage);
}
std::vector<std::uint8_t> ReadAudioUrl(std::string_view url,
                                       ImageReadBudget& budget) {
  if (url.starts_with("data:") || url.starts_with("https://") ||
      url.starts_with("http://") || url.starts_with("file:"))
    return ReadMediaUrl(url, budget, MediaKind::kAudio);
  // Raw base64 has no scheme. The strict decoder rejects paths and bad padding.
  return ReadMediaUrl("data:audio/wav;base64," + std::string(url), budget,
                      MediaKind::kAudio);
}
std::vector<std::uint8_t> ReadVideoUrl(std::string_view url,
                                       ImageReadBudget& budget) {
  if (url.starts_with("data:") || url.starts_with("https://") ||
      url.starts_with("http://") || url.starts_with("file:"))
    return ReadMediaUrl(url, budget, MediaKind::kVideo);
  return ReadMediaUrl("data:video/mp4;base64," + std::string(url), budget,
                      MediaKind::kVideo);
}
std::vector<std::uint8_t> ReadImageUrl(std::string_view url) {
  ImageReadBudget budget;
  return ReadImageUrl(url, budget);
}

bool IsPublicImageAddress(std::span<const std::uint8_t> address) noexcept {
  if (address.size() == 4) {
    const auto a = address[0], b = address[1], c = address[2];
    return a != 0 && a != 10 && a != 127 && a < 224 &&
           !(a == 100 && b >= 64 && b <= 127) && !(a == 169 && b == 254) &&
           !(a == 172 && b >= 16 && b <= 31) &&
           !(a == 192 && (b == 168 || (b == 0 && (c == 0 || c == 2)) ||
                          (b == 88 && c == 99))) &&
           !(a == 198 && (b == 18 || b == 19 || (b == 51 && c == 100))) &&
           !(a == 203 && b == 0 && c == 113);
  }
  if (address.size() != 16 || (address[0] & 0xe0) != 0x20)
    return false;
  // Only native global unicast; no mapped IPv4, NAT64, Teredo or 6to4
  // tunnelling, which could otherwise reach an embedded private IPv4 address.
  if (address[0] == 0x20 &&
      ((address[1] == 0x01 &&
        (address[2] < 2 || (address[2] == 0x0d && address[3] == 0xb8))) ||
       address[1] == 0x02))
    return false;
  return !(address[0] == 0x3f && address[1] == 0xff &&
           (address[2] & 0xf0) == 0);
}

static std::vector<std::uint8_t> ReadMediaUrl(std::string_view url,
                                              ImageReadBudget& budget,
                                              MediaKind media_kind) {
  if (!budget.accepts_images)
    throw std::invalid_argument("model does not support image input");
  const auto remaining_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(
          budget.deadline - std::chrono::steady_clock::now())
          .count();
  if (budget.remaining_bytes == 0 || remaining_ms <= 0)
    throw std::invalid_argument("request image byte or time budget exceeded");
  if (budget.remaining_images == 0)
    throw std::invalid_argument("a request may carry at most " +
                                std::to_string(kMaxImagesPerRequest) +
                                " images");
  if (url.starts_with("data:")) {
    const auto comma = url.find(',');
    if (comma == std::string_view::npos || comma > 256)
      throw std::invalid_argument("image data URL has no data");
    // A media type, parameters and ";base64", case-insensitive (RFC 2397).
    // Clients differ in case, "image/jpg" and parameters such as a file
    // name; the decoder tells the formats apart by their bytes anyway.
    std::string header(url.substr(5, comma - 5));
    std::ranges::transform(header, header.begin(), [](unsigned char c) {
      return static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
    });
    if (!header.ends_with(";base64"))
      throw std::invalid_argument("image data URL must be base64-encoded");
    const std::string media = header.substr(0, header.find(';'));
    if (media_kind == MediaKind::kVideo
            ? (media != "video/mp4" && media != "video/webm" &&
               media != "video/x-matroska" && media != "video/quicktime")
        : media_kind == MediaKind::kAudio
            ? (media != "audio/wav" && media != "audio/x-wav" &&
               media != "audio/mpeg" && media != "audio/mp3" &&
               media != "audio/flac" && media != "audio/ogg")
            : (media != "image/png" && media != "image/x-png" &&
               media != "image/jpeg" && media != "image/jpg" &&
               media != "image/pjpeg" && media != "image/webp" &&
               media != "image/bmp" && media != "image/x-bmp" &&
               media != "image/x-ms-bmp" && media != "image/gif"))
      throw std::invalid_argument(
          media_kind != MediaKind::kImage
              ? "unsupported media data URL type"
              : "image data URL type \"" + media +
                    "\" is not supported; use PNG, JPEG, WebP, BMP or GIF");
    const auto encoded = url.substr(comma + 1);
    // Check the decoded size before allocating, including base64 padding.
    const auto padding = encoded.ends_with("==")  ? 2U
                         : encoded.ends_with("=") ? 1U
                                                  : 0U;
    if (encoded.size() / 4 * 3 < padding ||
        encoded.size() / 4 * 3 - padding > budget.remaining_bytes)
      throw std::invalid_argument("request image byte budget exceeded");
    auto bytes = DecodeBase64(encoded);
    budget.remaining_bytes -= bytes.size();
    --budget.remaining_images;
    return bytes;
  }
  if (!url.starts_with("https://") || url.size() > 8192) {
    throw std::invalid_argument(
        "image URL must use HTTPS or a base64 data URL");
  }
  const std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> curl(
      curl_easy_init(), curl_easy_cleanup);
  if (!curl)
    throw std::runtime_error("cannot initialize image download");
  std::vector<std::uint8_t> bytes;
  const std::string address(url);
  const auto set = [&](CURLoption option, auto value) {
    if (curl_easy_setopt(curl.get(), option, value) != CURLE_OK)
      throw std::runtime_error("cannot configure image download");
  };
  set(CURLOPT_URL, address.c_str());
  set(CURLOPT_PROTOCOLS_STR, "https");
  set(CURLOPT_REDIR_PROTOCOLS_STR, "https");
  set(CURLOPT_DISALLOW_USERNAME_IN_URL, 1L);
  // A proxy would hide the destination address from our socket callback.
  set(CURLOPT_PROXY, "");
  set(CURLOPT_FOLLOWLOCATION, 1L);
  set(CURLOPT_MAXREDIRS, 3L);
  set(CURLOPT_TIMEOUT_MS, static_cast<long>(remaining_ms));
  set(CURLOPT_CONNECTTIMEOUT_MS,
      std::min(5000L, static_cast<long>(remaining_ms)));
  set(CURLOPT_NOSIGNAL, 1L);
  set(CURLOPT_FAILONERROR, 1L);
  set(CURLOPT_MAXFILESIZE_LARGE,
      static_cast<curl_off_t>(budget.remaining_bytes));
  set(
      CURLOPT_OPENSOCKETFUNCTION,
      +[](void*, curlsocktype purpose,
          curl_sockaddr* endpoint) -> curl_socket_t {
        if (purpose != CURLSOCKTYPE_IPCXN)
          return CURL_SOCKET_BAD;
        std::span<const std::uint8_t> ip;
        if (endpoint->family == AF_INET &&
            endpoint->addrlen >= sizeof(sockaddr_in)) {
          const auto* v4 =
              reinterpret_cast<const sockaddr_in*>(&endpoint->addr);
          ip = {reinterpret_cast<const std::uint8_t*>(&v4->sin_addr), 4};
        } else if (endpoint->family == AF_INET6 &&
                   endpoint->addrlen >= sizeof(sockaddr_in6)) {
          const auto* v6 =
              reinterpret_cast<const sockaddr_in6*>(&endpoint->addr);
          if (v6->sin6_scope_id != 0)
            return CURL_SOCKET_BAD;
          ip = {reinterpret_cast<const std::uint8_t*>(&v6->sin6_addr), 16};
        }
        if (!IsPublicImageAddress(ip))
          return CURL_SOCKET_BAD;
        return ::socket(endpoint->family,
                        endpoint->socktype | platform::kSocketCloexec,
                        endpoint->protocol);
      });
  struct Download {
    std::vector<std::uint8_t>& bytes;
    ImageReadBudget& budget;
  } download{bytes, budget};
  set(CURLOPT_WRITEDATA, &download);
  set(
      CURLOPT_WRITEFUNCTION,
      +[](char* data, std::size_t size, std::size_t count,
          void* opaque) -> std::size_t {
        auto& state = *static_cast<Download*>(opaque);
        auto& output = state.bytes;
        if (size != 0 && count > state.budget.remaining_bytes / size) {
          return 0;
        }
        const std::size_t length = size * count;
        state.budget.remaining_bytes -= length;
        try {
          output.insert(output.end(), data, data + length);
        } catch (...) {
          return 0;
        }
        return length;
      });
  if (curl_easy_perform(curl.get()) != CURLE_OK || bytes.empty()) {
    throw std::invalid_argument(
        "cannot download image within size/time limits");
  }
  // The write callback already charged these bytes to the budget.
  --budget.remaining_images;
  return bytes;
}

}  // namespace gufo::core
