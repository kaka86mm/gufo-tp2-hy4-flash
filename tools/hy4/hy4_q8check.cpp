#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cmath>
#include <cstdio>
#include <vector>
#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.h"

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
  for (int i = 0; i < K; ++i) hx[i] = std::cos(0.01f * i);
  void* dW = nullptr; void* dQ = nullptr; float* dX = nullptr;
  float* dA = nullptr; float* dB = nullptr;
  hipMalloc(&dW, hw.size() * 2);
  hipMalloc(&dQ, (hw.size() / 32) * 34);
  hipMalloc(&dX, K * 4);
  hipMalloc(&dA, M * 4);
  hipMalloc(&dB, M * 4);
  hipMemcpy(dW, hw.data(), hw.size() * 2, hipMemcpyHostToDevice);
  hipMemcpy(dX, hx.data(), K * 4, hipMemcpyHostToDevice);
  if (!hy4_quantize_q8_0(dW, 2, dQ, hw.size())) { printf("quantize failed\n"); return 1; }
  if (!hy4_dense_matvec(dW, 2, dX, dA, M, K)) { printf("bf16 matvec failed\n"); return 1; }
  if (!hy4_dense_matvec(dQ, 3, dX, dB, M, K)) { printf("q8 matvec failed\n"); return 1; }
  std::vector<float> a(M), b(M);
  hipMemcpy(a.data(), dA, M * 4, hipMemcpyDeviceToHost);
  hipMemcpy(b.data(), dB, M * 4, hipMemcpyDeviceToHost);
  double mx = 0, rel = 0, nrm = 0;
  for (int i = 0; i < M; ++i) { mx = std::fmax(mx, std::fabs(a[i]-b[i])); nrm += a[i]*a[i]; }
  rel = mx / std::sqrt(nrm / M + 1e-12);
  double sa=0, sb=0; for (int i=0;i<M;++i){sa+=std::fabs(a[i]);sb+=std::fabs(b[i]);}
  qfn_mmq_init(0);
  const std::size_t q8bytes = qfn_mmq_q8_1_bytes(1, K);
  void* dXq = nullptr;
  hipMalloc(&dXq, q8bytes);
  qfn_mmq_quantize_q8_1(dX, dXq, 1, K, nullptr);
  float* dC = nullptr;
  hipMalloc(&dC, M * 4);
  const int rc = qfn_mmq_q8_0_dense_vec_preq(dQ, nullptr, dXq, dC, M, 1, K, nullptr);
  std::vector<float> c(M);
  hipMemcpy(c.data(), dC, M * 4, hipMemcpyDeviceToHost);
  double mx2 = 0;
  for (int i = 0; i < M; ++i) mx2 = std::fmax(mx2, std::fabs(a[i] - c[i]));
  printf("mmvq rc=%d vs bf16 maxabs=%.6g c0=%.6f\n", rc, mx2, c[0]);
  printf("bf16 vs q8: maxabs=%.6g rel=%.6g  a0=%.6f b0=%.6f sumA=%.6g sumB=%.6g err=%s\n", mx, rel, a[0], b[0], sa, sb, hipGetErrorString(hipGetLastError()));
  return 0;
}
