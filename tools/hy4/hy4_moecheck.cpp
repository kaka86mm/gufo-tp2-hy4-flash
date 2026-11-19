#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.h"

extern "C" int hy4_moe_grouped_ffn(const void* W, int q4, const void* xq_f32,
                                   void* xq_out, const std::int32_t* ids,
                                   std::int32_t* gidx, std::uint32_t* gcnt,
                                   float* out, int rows, int K, int n_pairs,
                                   int experts, int pairs_per_token,
                                   hipStream_t stream);

int main() {
  const int M = 768, K = 1536, T = 32, USED = 16, E = 512;
  const int pairs = T * USED;
  const size_t wbytes = (size_t)E * M * (K / 256) * 144;  // Q4_K
  std::vector<unsigned char> hw(wbytes);
  for (size_t i = 0; i < wbytes; ++i) hw[i] = (unsigned char)((i * 131) & 0xff);
  std::vector<float> hx((size_t)T * K);
  for (size_t i = 0; i < hx.size(); ++i) hx[i] = std::sin(0.001f * i) * 0.5f;
  std::vector<std::int32_t> hids(pairs);
  srand(7);
  for (int t = 0; t < T; ++t)
    for (int s = 0; s < USED; ++s) hids[t * USED + s] = rand() % E;

  void *dW, *dX, *dA, *dB, *dXq;
  hipMalloc(&dW, wbytes);
  hipMalloc(&dX, hx.size() * 4);
  hipMalloc(&dA, (size_t)pairs * M * 4);
  hipMalloc(&dB, (size_t)pairs * M * 4);
  hipMalloc(&dXq, qfn_mmq_q8_1_bytes(pairs, K));
  std::int32_t *dIds, *dGidx;
  std::uint32_t* dGcnt;
  hipMalloc(&dIds, pairs * 4);
  hipMalloc(&dGidx, E * 64 * 4);
  hipMalloc(&dGcnt, E * 4);
  hipMemcpy(dW, hw.data(), wbytes, hipMemcpyHostToDevice);
  hipMemcpy(dX, hx.data(), hx.size() * 4, hipMemcpyHostToDevice);
  hipMemcpy(dIds, hids.data(), pairs * 4, hipMemcpyHostToDevice);
  qfn_mmq_init(0);
  if (qfn_mmq_q4_K_moe_raw(dW, (const float*)dX, dIds, (float*)dA, M, K, T, E, USED, nullptr) != 0) {
    printf("old path failed\n");
    return 1;
  }
  if (!hy4_moe_grouped_ffn(dW, 1, dX, dXq, dIds, dGidx, dGcnt, (float*)dB, M, K,
                           pairs, E, USED, nullptr)) {
    printf("grouped path failed\n");
    return 1;
  }
  std::vector<float> a((size_t)pairs * M), b((size_t)pairs * M);
  hipMemcpy(a.data(), dA, a.size() * 4, hipMemcpyDeviceToHost);
  hipMemcpy(b.data(), dB, b.size() * 4, hipMemcpyDeviceToHost);
  double mx = 0, sa = 0, sb = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    mx = std::fmax(mx, std::fabs(a[i] - b[i]));
    sa += std::fabs(a[i]);
    sb += std::fabs(b[i]);
  }
  printf("grouped vs routed: maxabs=%.6g sumA=%.6g sumB=%.6g\n", mx, sa, sb);
  printf("a[0..3]=%g %g %g %g  b[0..3]=%g %g %g %g  err=%s\n", a[0], a[1], a[2],
         a[3], b[0], b[1], b[2], b[3],
         hipGetErrorString(hipGetLastError()));
  return 0;
}
