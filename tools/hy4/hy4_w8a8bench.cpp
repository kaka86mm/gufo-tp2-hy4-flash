// Microbenchmark of the W8A8 dense GEMM across the shapes the model uses.
#include <hip/hip_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"

namespace qrocm = gufo::models::qwen38_flash_next::rocm;

namespace {

void FillQ8(void* w, std::size_t n, std::size_t k) {
  const std::size_t blocks = n * k / 32;
  auto* p = static_cast<unsigned char*>(w);
  for (std::size_t b = 0; b < blocks; ++b) {
    unsigned char* blk = p + b * 34;
    const unsigned short d = 0x2400;  // ~0.0078
    blk[0] = d & 0xff;
    blk[1] = d >> 8;
    for (int i = 0; i < 32; ++i) {
      blk[2 + i] = static_cast<unsigned char>((i * 37 + b * 11) & 0xff);
    }
  }
}

}  // namespace

int main() {
  struct Shape {
    int tokens, n, k;
    const char* name;
  };
  const Shape shapes[] = {
      {2343, 576, 3072, "wkv 576x3072"},
      {2343, 1024, 3072, "wq_a 1024x3072"},
      {2343, 1536, 3072, "routed_down 1536x3072"},
      {2343, 8192, 3072, "attn_gate32 8192x3072"},
      {2343, 16384, 3072, "attn_gate64 16384x3072"},
      {2343, 16384, 1024, "wq_b 16384x1024"},
      {2343, 512, 3072, "router 512x3072"},
  };
  for (const auto& sh : shapes) {
    void* dw = nullptr;
    float* dx = nullptr;
    void* dxq = nullptr;
    float* dout = nullptr;
    const std::size_t wbytes = static_cast<std::size_t>(sh.n) * sh.k / 32 * 34;
    const std::size_t xqbytes = qrocm::Q8TiledBytes(sh.tokens, sh.k);
    if (hipMalloc(&dw, wbytes) != hipSuccess ||
        hipMalloc(&dx, static_cast<std::size_t>(sh.tokens) * sh.k * 4) !=
            hipSuccess ||
        hipMalloc(&dxq, xqbytes) != hipSuccess ||
        hipMalloc(&dout, static_cast<std::size_t>(sh.tokens) * sh.n * 4) !=
            hipSuccess) {
      std::printf("%s: alloc failed\n", sh.name);
      return 1;
    }
    FillQ8(dw, sh.n, sh.k);
    std::vector<float> hx(static_cast<std::size_t>(sh.tokens) * sh.k);
    for (std::size_t i = 0; i < hx.size(); ++i) {
      hx[i] = std::sin(0.0013F * i) * 0.5F;
    }
    hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice);
    // Warm.
    qrocm::QuantizeQ8Tiled(dx, dxq, sh.tokens, sh.k, nullptr);
    qrocm::W8A8Gemm(dw, dxq, dout, sh.tokens, sh.n, sh.k, nullptr);
    hipDeviceSynchronize();
    const int iters = 5;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
      qrocm::QuantizeQ8Tiled(dx, dxq, sh.tokens, sh.k, nullptr);
      qrocm::W8A8Gemm(dw, dxq, dout, sh.tokens, sh.n, sh.k, nullptr);
    }
    hipDeviceSynchronize();
    const double ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count() / iters;
    const double flops = 2.0 * sh.tokens * sh.n * sh.k;
    std::printf("%-24s %.2f ms  %.1f TFLOPS\n", sh.name, ms,
                flops / (ms * 1e-3) / 1e12);
    hipFree(dw);
    hipFree(dx);
    hipFree(dxq);
    hipFree(dout);
  }
  return 0;
}
