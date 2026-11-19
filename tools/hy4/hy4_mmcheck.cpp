#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>
#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"

int main() {
  for (int tokens : {1, 2, 16, 32, 64}) {
    const int M = 512, K = 3072;
    std::vector<unsigned int> hw(M * K);
    std::vector<float> hx(tokens * K);
    for (int i = 0; i < M * K; ++i) {
      const float v = std::sin(0.001f * static_cast<float>(i)) * 0.05f;
      __builtin_memcpy(&hw[i], &v, 4);
    }
    for (int i = 0; i < tokens * K; ++i) hx[i] = std::cos(0.013f * static_cast<float>(i));
    void* dW = nullptr; float* dX = nullptr; float* dA = nullptr; float* dB = nullptr;
    hipMalloc(&dW, hw.size() * 4);
    hipMalloc(&dX, hx.size() * 4);
    hipMalloc(&dA, (size_t)M * tokens * 4);
    hipMalloc(&dB, (size_t)M * tokens * 4);
    hipMemcpy(dW, hw.data(), hw.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(dX, hx.data(), hx.size() * 4, hipMemcpyHostToDevice);
    if (!hy4_dense_matmul(dW, 0, dX, dA, M, tokens, K)) { printf("scalar failed\n"); return 1; }
    if (!hy4_dense_matmul_coalesced(dW, 0, dX, dB, M, tokens, K)) { printf("new failed\n"); return 1; }
    std::vector<float> a((size_t)M * tokens), b((size_t)M * tokens);
    hipMemcpy(a.data(), dA, a.size() * 4, hipMemcpyDeviceToHost);
    hipMemcpy(b.data(), dB, b.size() * 4, hipMemcpyDeviceToHost);
    double mx = 0;
    for (size_t i = 0; i < a.size(); ++i) mx = std::fmax(mx, std::fabs(a[i] - b[i]));
    printf("tokens=%d scalar-vs-new maxabs=%.6g\n", tokens, mx);
    for (int t = 0; t < tokens; t += (tokens > 4 ? 8 : 1)) {
      int zero = 0;
      for (int r = 0; r < M; ++r) if (b[(size_t)t*M + r] == 0.0f) ++zero;
      printf("  token %2d zeros %d/%d a[0]=%.6f b[0]=%.6f\n", t, zero, M,
             a[(size_t)t*M], b[(size_t)t*M]);
    }
  }
  return 0;
}
