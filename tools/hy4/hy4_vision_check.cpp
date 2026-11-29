#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "src/core/image.hpp"
#include "src/models/hy4_flash/vision_encoder.hpp"
#include "src/models/hy4_flash/vision_prompt.hpp"

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr,
                 "usage: %s <mmproj-Hy4-flash-bf16.gguf> <out.f32> [w h]\n",
                 argv[0]);
    return 2;
  }
  const std::string mmproj_path = argv[1];
  const std::string out_path = argv[2];
  const std::uint32_t w = argc > 3 ? static_cast<std::uint32_t>(std::stoul(argv[3])) : 160U;
  const std::uint32_t h = argc > 4 ? static_cast<std::uint32_t>(std::stoul(argv[4])) : 128U;

  auto encoder = gufo::models::hy4_flash::Hy4VisionEncoder::Open({}, mmproj_path, 3072);
  encoder->PrepareForServing();

  gufo::core::Image img;
  img.width = w;
  img.height = h;
  img.pixels.resize(std::size_t{w} * h * 3);
  for (std::uint32_t y = 0; y < h; ++y) {
    for (std::uint32_t x = 0; x < w; ++x) {
      const std::size_t p = (std::size_t{y} * w + x) * 3;
      img.pixels[p + 0] = static_cast<std::uint8_t>((x * 7 + y * 3) & 255);
      img.pixels[p + 1] = static_cast<std::uint8_t>((y * 11 + x * 5) & 255);
      img.pixels[p + 2] = static_cast<std::uint8_t>(((x ^ y) * 13 + 42) & 255);
    }
  }
  auto resized = gufo::models::hy4_flash::ResizeHy4Image(
      img, gufo::ext::ChatMessage::ImageDetail::kAuto, encoder->config());
  auto emb = encoder->Encode(resized);
  std::vector<float> host(std::size_t{emb->rows()} * emb->width());
  if (hipMemcpy(host.data(), emb->data(), host.size() * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess) {
    std::fprintf(stderr, "hipMemcpy failed\n");
    return 1;
  }
  std::size_t bad = 0;
  double sum_sq = 0.0;
  for (float v : host) {
    if (!std::isfinite(v)) ++bad;
    sum_sq += static_cast<double>(v) * v;
  }
  std::ofstream out(out_path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(host.data()),
            static_cast<std::streamsize>(host.size() * sizeof(float)));
  std::printf("rows=%u width=%u bad=%zu rms=%.6f first5=%.5f %.5f %.5f %.5f %.5f\n",
              emb->rows(), emb->width(), bad,
              std::sqrt(sum_sq / static_cast<double>(host.size())),
              host[0], host[1], host[2], host[3], host[4]);
  return bad == 0 && out.good() ? 0 : 1;
}
