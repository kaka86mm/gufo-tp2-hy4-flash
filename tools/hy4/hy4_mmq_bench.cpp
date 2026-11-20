#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.h"

int main(int argc, char** argv) {
  const int M = 1536, K = 1536;
  const int N = argc > 1 ? std::atoi(argv[1]) : 1024;
  const int E = argc > 2 ? std::atoi(argv[2]) : 512;
  const int U = argc > 3 ? std::atoi(argv[3]) : 16;
  const int iters = argc > 4 ? std::atoi(argv[4]) : 5;
  const int nblocks = K / 256;
  const size_t wbytes = (size_t)E * M * nblocks * 144;  // Q4_K
  std::vector<unsigned char> hw(wbytes);
  const size_t nb = wbytes / 144;
  for (size_t b = 0; b < nb; ++b) {
    unsigned char* p = hw.data() + b * 144;
    const unsigned short one = 0x1c00;
    p[0] = one & 0xff; p[1] = one >> 8; p[2] = one & 0xff; p[3] = one >> 8;
    for (int i = 4; i < 16; ++i) p[i] = (unsigned char)((i * 37 + b) & 0xff);
    for (int i = 16; i < 144; ++i) p[i] = (unsigned char)((i * 131 + b * 7) & 0xff);
  }
  std::vector<float> hx((size_t)N * K);
  for (size_t i = 0; i < hx.size(); ++i) hx[i] = std::sin(0.001f * i) * 0.5f;
  std::vector<int> ids((size_t)N * U);
  srand(7);
  for (auto& v : ids) v = rand() % E;
  void *dW, *dX;
  float* dOut;
  int* dIds;
  hipMalloc(&dW, wbytes);
  hipMalloc(&dX, hx.size() * 4);
  hipMalloc(&dOut, (size_t)N * U * M * 4);
  hipMalloc(&dIds, ids.size() * 4);
  hipMemcpy(dW, hw.data(), wbytes, hipMemcpyHostToDevice);
  hipMemcpy(dX, hx.data(), hx.size() * 4, hipMemcpyHostToDevice);
  hipMemcpy(dIds, ids.data(), ids.size() * 4, hipMemcpyHostToDevice);
  qfn_mmq_init(0);
  for (int r = 0; r < 3; ++r) {
    qfn_mmq_q4_K_moe_raw(dW, (const float*)dX, dIds, dOut, M, K, N, E, U, nullptr);
  }
  hipDeviceSynchronize();
  const auto t0 = std::chrono::steady_clock::now();
  for (int r = 0; r < iters; ++r)
    qfn_mmq_q4_K_moe_raw(dW, (const float*)dX, dIds, dOut, M, K, N, E, U, nullptr);
  hipDeviceSynchronize();
  const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count() / iters;
  const double gmac = (double)N * U * M * K / 1e9;
  std::printf("N=%d E=%d U=%d  %.2f ms  %.1f GMAC/s  (%.1f GMAC/workload)\n",
              N, E, U, ms, gmac / (ms / 1e3), gmac);
  return 0;
}
