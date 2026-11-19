#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdio>
#include <vector>
#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"

int main() {
  const int H = 32, N = 2048, KV = 576, V = 512, ROWS = 2048;
  std::vector<float> w((size_t)H * N), k((size_t)ROWS * KV), out((size_t)H * V);
  for (size_t i = 0; i < w.size(); ++i) w[i] = 0.01f * std::sin(0.1f * i) + 0.02f;
  for (size_t i = 0; i < k.size(); ++i) k[i] = std::cos(0.05f * i);
  std::vector<__half> kh(k.size());
  for (size_t i = 0; i < k.size(); ++i) kh[i] = __float2half(k[i]);
  void *dW, *dK, *dOut;
  hipMalloc(&dW, w.size()*4); hipMalloc(&dK, kh.size()*2); hipMalloc(&dOut, out.size()*4);
  hipMemcpy(dW, w.data(), w.size()*4, hipMemcpyHostToDevice);
  hipMemcpy(dK, kh.data(), kh.size()*2, hipMemcpyHostToDevice);
  if (!hy4_mqa_value_f16((const float*)dW, (const void*)dK, nullptr, 1, N, H, KV, V, 0, 0, (float*)dOut)) {
    printf("kernel failed\n"); return 1;
  }
  std::vector<float> got(out.size());
  hipMemcpy(got.data(), dOut, out.size()*4, hipMemcpyDeviceToHost);
  double mx = 0;
  for (int h = 0; h < H; ++h)
    for (int v = 0; v < V; ++v) {
      float acc = 0;
      for (int j = 0; j < N; ++j) acc += w[h*N+j] * k[j*KV+v];
      mx = std::fmax(mx, std::fabs(acc - got[h*V+v]));
      if (h == 0 && v < 3) printf("  ref %.6f got %.6f\n", acc, got[h*V+v]);
    }
  printf("mqa value maxabs diff = %.6g\n", mx);

  // softmax_rows check
  {
    const int H2 = 4, N2 = 2048;
    std::vector<float> sc((size_t)H2 * N2), sk(H2);
    for (size_t i = 0; i < sc.size(); ++i) sc[i] = 0.3f * std::sin(0.17f * i);
    for (int h = 0; h < H2; ++h) sk[h] = 0.05f * h;
    float* dScr; hipMalloc(&dScr, sc.size()*4);
    float* dSinks; hipMalloc(&dSinks, H2*4);
    hipMemcpy(dScr, sc.data(), sc.size()*4, hipMemcpyHostToDevice);
    hipMemcpy(dSinks, sk.data(), H2*4, hipMemcpyHostToDevice);
    hy4_softmax_rows(dScr, dSinks, 1, H2, N2);
    std::vector<float> got2(sc.size());
    hipMemcpy(got2.data(), dScr, sc.size()*4, hipMemcpyDeviceToHost);
    double mx2 = 0;
    for (int h = 0; h < H2; ++h) {
      float m = sk[h];
      for (int j = 0; j < N2; ++j) m = std::fmax(m, sc[h*N2+j]);
      double den = std::exp(sk[h]-m);
      for (int j = 0; j < N2; ++j) den += std::exp(sc[h*N2+j]-m);
      for (int j = 0; j < N2; ++j) mx2 = std::fmax(mx2, std::fabs(std::exp(sc[h*N2+j]-m)/den - got2[h*N2+j]));
    }
    printf("softmax_rows maxabs diff = %.6g\n", mx2);
  }
  return 0;
}
