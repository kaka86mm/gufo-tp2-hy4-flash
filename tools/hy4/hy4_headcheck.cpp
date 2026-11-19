#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>
#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"

int main() {
  const int M = 1024, K = 3072;
  std::vector<unsigned short> hw(M * K);
  std::vector<float> hx(K);
  for (int i = 0; i < M * K; ++i) {
    const float v = std::sin(0.001f * static_cast<float>(i)) * 0.05f;
    unsigned int bits = 0;
    __builtin_memcpy(&bits, &v, 4);
    hw[i] = static_cast<unsigned short>(bits >> 16);
  }
  for (int i = 0; i < K; ++i) hx[i] = std::cos(0.01f * static_cast<float>(i));
  void* dW = nullptr; float* dX = nullptr; float* dA = nullptr; float* dB = nullptr;
  hipMalloc(&dW, hw.size() * 2);
  hipMalloc(&dX, K * 4);
  hipMalloc(&dA, M * 4);
  hipMalloc(&dB, M * 4);
  hipMemcpy(dW, hw.data(), hw.size() * 2, hipMemcpyHostToDevice);
  hipMemcpy(dX, hx.data(), K * 4, hipMemcpyHostToDevice);
  if (!hy4_dense_matvec(dW, 2, dX, dA, M, K)) { printf("scalar failed\n"); return 1; }
  if (!hy4_dense_matvec_coalesced(dW, 2, dX, dB, M, K)) { printf("coalesced failed\n"); return 1; }
  std::vector<float> a(M), b(M);
  hipMemcpy(a.data(), dA, M * 4, hipMemcpyDeviceToHost);
  hipMemcpy(b.data(), dB, M * 4, hipMemcpyDeviceToHost);
  double mx = 0;
  for (int i = 0; i < M; ++i) mx = std::fmax(mx, std::fabs(a[i] - b[i]));
  printf("head scalar vs coalesced maxabs=%.6g a0=%.6f b0=%.6f\n", mx, a[0], b[0]);
  return 0;
}
