#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.h"
#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"

static void Check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
    std::exit(1);
  }
}

struct Case { const char* name; int rows; int cols; };

int main(int argc, char** argv) {
  int iters = 50;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) iters = std::atoi(argv[++i]);
  }
  qfn_mmq_init(0);

  std::vector<Case> cases = {
      {"wq_a       1024x3072 ", 1024, 3072},
      {"wq_b      16384x1024 ", 16384, 1024},
      {"wkv_a       576x3072 ", 576, 3072},
      {"attn_gate  8192x3072 ", 8192, 3072},
      {"wo         8192x3072 ", 8192, 3072},
      {"shexp_g    1536x3072 ", 1536, 3072},
      {"shexp_d    3072x1536 ", 3072, 1536},
      {"routed_up  3072x1536 ", 3072, 1536},
      {"expert_g    768x1536 ", 768, 1536},
      {"expert_d   1536x768  ", 1536, 768},
  };

  for (const auto& c : cases) {
    const int M = c.rows, K = c.cols;
    const std::size_t wbytes = static_cast<std::size_t>(M) * (K / 32) * 34;
    const int ncopy = static_cast<int>(std::max<std::size_t>(1, (96u << 20) / std::max<std::size_t>(1, wbytes)));
    std::vector<char> host_w(wbytes);
    for (std::size_t i = 0; i < wbytes; ++i) host_w[i] = static_cast<char>((i * 37) & 0xff);
    std::vector<float> host_x(K);
    for (int i = 0; i < K; ++i) host_x[i] = std::sin(0.01f * i);
    void* dW = nullptr; float* dX = nullptr; float* dOut = nullptr;
    Check(hipMalloc(&dW, wbytes * ncopy), "malloc w");
    Check(hipMalloc(&dX, K * sizeof(float)), "malloc x");
    Check(hipMalloc(&dOut, M * sizeof(float)), "malloc out");
    for (int c = 0; c < ncopy; ++c)
      Check(hipMemcpy(static_cast<char*>(dW) + c * wbytes, host_w.data(), wbytes, hipMemcpyHostToDevice), "copy w");
    Check(hipMemcpy(dX, host_x.data(), K * sizeof(float), hipMemcpyHostToDevice), "copy x");
    const std::size_t q8bytes = qfn_mmq_q8_1_bytes(1, K);
    void* dXq = nullptr;
    Check(hipMalloc(&dXq, q8bytes), "malloc xq");
    qfn_mmq_quantize_q8_1(dX, dXq, 1, K, nullptr);
    const double gb = static_cast<double>(wbytes) / 1e9;

    auto timeit = [&](const char* tag, auto&& fn) {
      for (int i = 0; i < 5; ++i) fn(static_cast<char*>(dW) + (i % ncopy) * wbytes);
      Check(hipStreamSynchronize(nullptr), "warm sync");
      hipEvent_t a, b;
      Check(hipEventCreate(&a), "ev");
      Check(hipEventCreate(&b), "ev");
      Check(hipEventRecord(a), "rec");
      for (int i = 0; i < iters; ++i) fn(static_cast<char*>(dW) + (i % ncopy) * wbytes);
      Check(hipEventRecord(b), "rec");
      Check(hipStreamSynchronize(nullptr), "sync");
      float ms = 0;
      Check(hipEventElapsedTime(&ms, a, b), "elapsed");
      const double per = ms / iters;
      std::printf("  %-14s %8.3f ms  %7.1f GB/s\n", tag, per, gb / (per * 1e-3));
      hipEventDestroy(a); hipEventDestroy(b);
    };

    std::printf("%s M=%d K=%d (%.1f MB)\n", c.name, M, K, gb * 1e3);
    timeit("mmq16", [&](void* W) {
      if (qfn_mmq_q8_0_dense(W, dX, dOut, M, 1, K, nullptr) != 0) std::exit(2);
    });
    timeit("mmvq_preq", [&](void* W) {
      if (qfn_mmq_q8_0_dense_vec_preq(W, nullptr, dXq, dOut, M, 1, K, nullptr) != 0) std::exit(3);
    });
    timeit("simple_q8", [&](void* W) {
      if (!hy4_q8_matvec(W, dX, dOut, M, K)) std::exit(4);
    });
    Check(hipFree(dW), "free");
    Check(hipFree(dX), "free");
    Check(hipFree(dOut), "free");
    Check(hipFree(dXq), "free");
  }

  // Output head: BF16 120832 x 3072
  {
    const int M = 120832, K = 3072;
    const std::size_t wbytes = static_cast<std::size_t>(M) * K * 2;
    void* dW = nullptr; float* dX = nullptr; float* dOut = nullptr;
    Check(hipMalloc(&dW, wbytes), "malloc w");
    Check(hipMalloc(&dX, K * sizeof(float)), "malloc x");
    Check(hipMalloc(&dOut, M * sizeof(float)), "malloc out");
    Check(hipMemset(dW, 0x3c, wbytes), "fill w");
    Check(hipMemset(dX, 0, K * sizeof(float)), "fill x");
    const double gb = static_cast<double>(wbytes) / 1e9;
    std::printf("output_head M=%d K=%d (%.1f MB)\n", M, K, gb * 1e3);
    auto timeit = [&](const char* tag, auto&& fn) {
      for (int i = 0; i < 3; ++i) fn();
      Check(hipStreamSynchronize(nullptr), "warm sync");
      hipEvent_t a, b; Check(hipEventCreate(&a), "ev"); Check(hipEventCreate(&b), "ev");
      Check(hipEventRecord(a), "rec");
      for (int i = 0; i < 10; ++i) fn();
      Check(hipEventRecord(b), "rec");
      Check(hipStreamSynchronize(nullptr), "sync");
      float ms = 0; Check(hipEventElapsedTime(&ms, a, b), "elapsed");
      const double per = ms / 10;
      std::printf("  %-14s %8.3f ms  %7.1f GB/s\n", tag, per, gb / (per * 1e-3));
    };
    timeit("coalesced_bf16", [&] {
      if (!hy4_dense_matvec_coalesced(dW, 2, dX, dOut, M, K)) std::exit(5);
    });
    timeit("simple_bf16", [&] {
      if (!hy4_dense_matvec(dW, 2, dX, dOut, M, K)) std::exit(6);
    });
    Check(hipFree(dW), "free"); Check(hipFree(dX), "free"); Check(hipFree(dOut), "free");
  }
  return 0;
}
