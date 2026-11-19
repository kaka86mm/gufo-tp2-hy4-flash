#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>
#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"

int main() {
  const int H = 4, KV = 32, V = 8, NRAW = 64, POS = 63;
  std::vector<float> q((size_t)H * KV), k((size_t)NRAW * KV), sinks(H), out((size_t)H * V);
  std::vector<float> scr((size_t)H * NRAW);
  for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin(0.03f * i);
  for (size_t i = 0; i < k.size(); ++i) k[i] = std::cos(0.017f * i) * 0.5f;
  for (int h = 0; h < H; ++h) sinks[h] = 0.1f * h;
  void *dQ, *dK, *dS, *dScr, *dOut;
  size_t bytes = 4096;
  hipMalloc(&dQ, q.size()*4); hipMalloc(&dK, k.size()*4); hipMalloc(&dS, H*4);
  hipMalloc(&dOut, out.size()*4); hipMalloc(&dScr, scr.size()*4);
  hipMemcpy(dQ, q.data(), q.size()*4, hipMemcpyHostToDevice);
  hipMemcpy(dK, k.data(), k.size()*4, hipMemcpyHostToDevice);
  hipMemcpy(dS, sinks.data(), H*4, hipMemcpyHostToDevice);
  const float scale = 1.0f / std::sqrt(float(KV));
  if (!hy4_mla_attention_ring_buf(q.data(), k.data(), sinks.data(), 1, NRAW, POS, 0, H, KV, V, 0, 0, scale, out.data(), scr.data())) {}
  // that used host pointers by mistake; call with device buffers:
  hipMemcpy(dScr, scr.data(), scr.size()*4, hipMemcpyHostToDevice);
  if (!hy4_mla_attention_ring_buf((const float*)dQ, (const float*)dK, (const float*)dS, 1, NRAW, POS, 0, H, KV, V, 0, 0, scale, (float*)dOut, (float*)dScr)) {
    printf("kernel failed\n"); return 1;
  }
  std::vector<float> got(out.size());
  hipMemcpy(got.data(), dOut, out.size()*4, hipMemcpyDeviceToHost);
  double mx = 0;
  for (int h = 0; h < H; ++h) {
    std::vector<float> sc(NRAW, -INFINITY);
    for (int j = 0; j <= POS; ++j) {
      float dot = 0;
      for (int d = 0; d < KV; ++d) dot += q[h*KV+d] * k[j*KV+d];
      sc[j] = dot * scale;
    }
    float m = sinks[h];
    for (int j = 0; j < NRAW; ++j) m = std::fmax(m, sc[j]);
    float den = std::exp(sinks[h] - m);
    for (int j = 0; j < NRAW; ++j) den += std::exp(sc[j] - m);
    for (int v = 0; v < V; ++v) {
      float acc = 0;
      for (int j = 0; j <= POS; ++j) acc += std::exp(sc[j]-m) * k[j*KV+v];
      const double ref = acc / den;
      mx = std::fmax(mx, std::fabs(ref - got[h*V+v]));
      if (h == 0 && v < 3) printf("  ref %.6f got %.6f\n", ref, got[h*V+v]);
    }
  }
  printf("ring attention maxabs diff = %.6g\n", mx);
  return 0;
}
