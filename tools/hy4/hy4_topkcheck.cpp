#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"

int main() {
  for (int n : {1000, 10000, 100000, 300000}) {
    for (int kk : {1, 17, 511}) {
      if (kk >= n) continue;
      std::vector<float> sc(n);
      srand(11);
      for (int i = 0; i < n; ++i) sc[i] = 0.001f * (rand() % 1000) - 0.2f;
      std::vector<std::uint8_t> used(n);
      std::vector<std::int32_t> sel(kk);
      float* dSc; std::uint8_t* dUsed; std::int32_t* dSel;
      hipMalloc(&dSc, n * 4); hipMalloc(&dUsed, n); hipMalloc(&dSel, kk * 4);
      hipMemcpy(dSc, sc.data(), n * 4, hipMemcpyHostToDevice);
      if (!hy4_indexer_topk(dSc, dUsed, dSel, n, kk)) { printf("kernel failed\n"); return 1; }
      hipError_t e = hipMemcpy(sel.data(), dSel, kk * 4, hipMemcpyDeviceToHost);
      if (e != hipSuccess) { printf("n=%d k=%d copy error: %s\n", n, kk, hipGetErrorString(e)); continue; }
      std::vector<int> idx(n);
      for (int i = 0; i < n; ++i) idx[i] = i;
      std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(),
                        [&](int a, int b) { return sc[a] > sc[b] || (sc[a] == sc[b] && a < b); });
      std::vector<char> want(n, 0);
      for (int i = 0; i < kk; ++i) want[idx[i]] = 1;
      int bad = 0;
      std::vector<char> got(n, 0);
      for (int i = 0; i < kk; ++i) {
        const int id = sel[i];
        if (id < 0 || id >= n || !want[id] || got[id]) ++bad;
        else got[id] = 1;
      }
      hipFree(dSc); hipFree(dUsed); hipFree(dSel);
      float gmin = 1e30f, cmin = 1e30f;
      for (int i = 0; i < kk; ++i) gmin = std::fmin(gmin, sc[sel[i] < 0 ? 0 : sel[i]]);
      for (int i = 0; i < kk; ++i) cmin = std::fmin(cmin, sc[idx[i]]);
      printf("n=%6d k=%3d mismatched=%d gpu_min=%.6f cpu_min=%.6f %s\n", n, kk, bad,
             gmin, cmin, bad ? "FAIL" : "ok");
    }
  }
  return 0;
}
