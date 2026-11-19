#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>
#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.h"

int main() {
  const int M = 15360, K = 1536, N = 16;
  std::vector<unsigned int> hw((size_t)M * K);
  std::vector<float> hx((size_t)N * K);
  for (size_t i = 0; i < hw.size(); ++i) {
    const float v = std::sin(0.0007f * static_cast<float>(i)) * 0.05f;
    __builtin_memcpy(&hw[i], &v, 4);
  }
  for (size_t i = 0; i < hx.size(); ++i) hx[i] = std::cos(0.011f * static_cast<float>(i));
  void* dW = nullptr; float* dX = nullptr; float* dA = nullptr; float* dB = nullptr;
  hipMalloc(&dW, hw.size() * 4);
  hipMalloc(&dX, hx.size() * 4);
  hipMalloc(&dA, (size_t)M * N * 4);
  hipMalloc(&dB, (size_t)M * N * 4);
  hipMemcpy(dW, hw.data(), hw.size() * 4, hipMemcpyHostToDevice);
  hipMemcpy(dX, hx.data(), hx.size() * 4, hipMemcpyHostToDevice);
  // quantize the weights to Q8_0 on the host into a separate buffer
  std::vector<signed char> q((size_t)M * K);
  std::vector<unsigned short> d((size_t)M * K / 32);
  for (int r = 0; r < M; ++r) {
    for (int b = 0; b < K / 32; ++b) {
      float amax = 0;
      for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(reinterpret_cast<float*>(hw.data())[(size_t)r*K + b*32 + i]));
      const float dd = amax / 127.0f;
      unsigned int bits = 0; __builtin_memcpy(&bits, &dd, 4);
      d[(size_t)r*(K/32)+b] = (unsigned short)(bits >> 16);
      for (int i = 0; i < 32; ++i) {
        const float v = reinterpret_cast<float*>(hw.data())[(size_t)r*K + b*32 + i];
        q[(size_t)r*K + b*32 + i] = (signed char)(amax == 0 ? 0 : std::round(v / dd));
      }
    }
  }
  std::vector<unsigned char> q8((size_t)M * (K/32) * 34);
  for (int r = 0; r < M; ++r)
    for (int b = 0; b < K/32; ++b) {
      unsigned char* blk = q8.data() + ((size_t)r*(K/32)+b)*34;
      __builtin_memcpy(blk, &d[(size_t)r*(K/32)+b], 2);
      __builtin_memcpy(blk+2, &q[(size_t)r*K + b*32], 32);
    }
  void* dQ = nullptr; hipMalloc(&dQ, q8.size());
  hipMemcpy(dQ, q8.data(), q8.size(), hipMemcpyHostToDevice);
  qfn_mmq_init(0);
  if (qfn_mmq_q8_0_dense(dQ, dX, dB, M, N, K, nullptr) != 0) { printf("mmq failed\n"); return 1; }
  if (!hy4_dense_matmul(dQ, 3, dX, dA, M, N, K)) { printf("scalar failed\n"); return 1; }
  std::vector<float> a((size_t)M*N), b((size_t)M*N);
  hipMemcpy(a.data(), dA, a.size()*4, hipMemcpyDeviceToHost);
  hipMemcpy(b.data(), dB, b.size()*4, hipMemcpyDeviceToHost);
  double mx = 0;
  for (size_t i = 0; i < a.size(); ++i) mx = std::fmax(mx, std::fabs(a[i]-b[i]));
  printf("engram mmq vs scalar maxabs=%.6g a0=%.6f b0=%.6f last=%.6f/%.6f\n", mx, a[0], b[0], a.back(), b.back());
  return 0;
}
