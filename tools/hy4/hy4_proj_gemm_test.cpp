// The tiled batched projection against the 128x128 kernel it replaces, at
// the absorbed MLA projections of a prompt pass. Both take the same F16
// operands in the same K order, so every output must be identical: the test
// reports how many values differ and by how much, with both kernels' times.
// Usage: hy4_proj_gemm_test [tokens...]  (default 2135)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"

extern "C" int hy4_attn_proj_gemm(const float* x, const void* w_q8, float* out,
                                  std::uint32_t n_tokens, std::uint32_t heads,
                                  std::uint32_t cols, std::uint32_t kdim,
                                  std::uint32_t out_stride,
                                  hipStream_t stream);
extern "C" int hy4_attn_proj_gemm_tiled(const float* x, const void* w_q8,
                                        void* out, std::uint32_t n_tokens,
                                        std::uint32_t heads,
                                        std::uint32_t cols,
                                        std::uint32_t kdim,
                                        std::uint32_t out_stride,
                                        int out_half, hipStream_t stream);

namespace {

void Check(hipError_t status, const char* what) {
  if (status != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(status));
    std::exit(1);
  }
}

template <typename F>
double TimeMs(F&& body) {
  hipEvent_t start = nullptr;
  hipEvent_t end = nullptr;
  Check(hipEventCreate(&start), "event create");
  Check(hipEventCreate(&end), "event create");
  body();
  body();
  Check(hipDeviceSynchronize(), "warm sync");
  Check(hipEventRecord(start), "event record");
  for (int i = 0; i < 8; ++i) body();
  Check(hipEventRecord(end), "event record");
  Check(hipDeviceSynchronize(), "sync");
  float ms = 0.0F;
  Check(hipEventElapsedTime(&ms, start, end), "event elapsed");
  Check(hipEventDestroy(start), "event destroy");
  Check(hipEventDestroy(end), "event destroy");
  return ms / 8;
}

struct Case {
  const char* name;
  std::uint32_t heads;
  std::uint32_t cols;
  std::uint32_t kdim;
};

const Case kCases[] = {
    {"absorb wide", 32, 512, 192},   {"absorb sparse", 16, 512, 192},
    {"value wide", 32, 256, 512},    {"value sparse", 16, 256, 512},
    {"odd columns", 32, 320, 192},
};

struct Difference {
  std::size_t count;  ///< values that differ
  double max;         ///< largest absolute difference
};

Difference Compare(const std::vector<float>& a, const std::vector<float>& b) {
  std::vector<float> delta(a.size());
  std::transform(a.begin(), a.end(), b.begin(), delta.begin(),
                 [](float x, float y) { return std::abs(x - y); });
  return Difference{
      .count = static_cast<std::size_t>(
          std::count_if(delta.begin(), delta.end(), [](float d) { return d != 0.0F; })),
      .max = *std::max_element(delta.begin(), delta.end())};
}

void Run(const Case& c, std::uint32_t tokens) {
  const std::size_t x_values =
      static_cast<std::size_t>(tokens) * c.heads * c.kdim;
  const std::size_t out_values =
      static_cast<std::size_t>(tokens) * c.heads * c.cols;
  const std::size_t blocks =
      static_cast<std::size_t>(c.heads) * c.cols * c.kdim / 32;
  std::mt19937 rng(20261124u + tokens);
  std::normal_distribution<float> value(0.0F, 1.0F);
  std::uniform_real_distribution<float> scale(0.004F, 0.016F);
  std::uniform_int_distribution<int> quant(-128, 127);
  std::vector<float> host_x(x_values);
  for (float& v : host_x) v = value(rng);
  // Q8_0 weights: an F16 scale and 32 int8 values per block.
  std::vector<unsigned char> host_w(blocks * 34);
  for (std::size_t b = 0; b < blocks; ++b) {
    const __half d = __float2half(scale(rng));
    unsigned short bits = 0;
    std::memcpy(&bits, &d, sizeof(bits));
    host_w[b * 34] = static_cast<unsigned char>(bits & 0xff);
    host_w[b * 34 + 1] = static_cast<unsigned char>(bits >> 8);
    for (int i = 0; i < 32; ++i)
      host_w[b * 34 + 2 + i] = static_cast<unsigned char>(quant(rng) & 0xff);
  }

  float* x = nullptr;
  void* w = nullptr;
  float* out_old = nullptr;
  float* out_new = nullptr;
  __half* out_half = nullptr;
  float* out_half_f32 = nullptr;
  Check(hipMalloc(&x, host_x.size() * sizeof(float)), "malloc x");
  Check(hipMalloc(&w, host_w.size()), "malloc w");
  Check(hipMalloc(&out_old, out_values * sizeof(float)), "malloc old");
  Check(hipMalloc(&out_new, out_values * sizeof(float)), "malloc new");
  Check(hipMalloc(&out_half, out_values * sizeof(__half)), "malloc half");
  Check(hipMalloc(&out_half_f32, out_values * sizeof(float)), "malloc half f32");
  Check(hipMemcpy(x, host_x.data(), host_x.size() * sizeof(float),
                  hipMemcpyHostToDevice),
        "copy x");
  Check(hipMemcpy(w, host_w.data(), host_w.size(), hipMemcpyHostToDevice),
        "copy w");

  const int rc_old = hy4_attn_proj_gemm(x, w, out_old, tokens, c.heads, c.cols,
                                        c.kdim, c.cols, nullptr);
  const int rc_new = hy4_attn_proj_gemm_tiled(x, w, out_new, tokens, c.heads,
                                              c.cols, c.kdim, c.cols, 0,
                                              nullptr);
  const int rc_half = hy4_attn_proj_gemm_tiled(x, w, out_half, tokens, c.heads,
                                               c.cols, c.kdim, c.cols, 1,
                                               nullptr);
  hy4_half_to_float(out_half, out_half_f32, out_values);
  Check(hipDeviceSynchronize(), "sync");
  std::vector<float> got_old(out_values);
  std::vector<float> got_new(out_values);
  std::vector<float> got_half(out_values);
  Check(hipMemcpy(got_old.data(), out_old, got_old.size() * sizeof(float),
                  hipMemcpyDeviceToHost),
        "copy old");
  Check(hipMemcpy(got_new.data(), out_new, got_new.size() * sizeof(float),
                  hipMemcpyDeviceToHost),
        "copy new");
  Check(hipMemcpy(got_half.data(), out_half_f32, got_half.size() * sizeof(float),
                  hipMemcpyDeviceToHost),
        "copy half");
  // The F16 output is the F32 one rounded to F16: compare against that.
  std::vector<float> rounded(got_old.size());
  std::transform(got_old.begin(), got_old.end(), rounded.begin(),
                 [](float v) { return __half2float(__float2half(v)); });
  const Difference f32 = Compare(got_old, got_new);
  const Difference half = Compare(rounded, got_half);
  const double peak = *std::max_element(
      got_old.begin(), got_old.end(),
      [](float p, float q) { return std::abs(p) < std::abs(q); });

  const double ms_old = TimeMs([&] {
    hy4_attn_proj_gemm(x, w, out_old, tokens, c.heads, c.cols, c.kdim, c.cols,
                       nullptr);
  });
  const double ms_new = TimeMs([&] {
    hy4_attn_proj_gemm_tiled(x, w, out_new, tokens, c.heads, c.cols, c.kdim,
                             c.cols, 0, nullptr);
  });
  const double ms_half = TimeMs([&] {
    hy4_attn_proj_gemm_tiled(x, w, out_half, tokens, c.heads, c.cols, c.kdim,
                             c.cols, 1, nullptr);
  });
  std::printf("%-14s heads=%u cols=%u kdim=%u tokens=%u  old %7.3f ms, tiled "
              "%7.3f ms (x%.1f), tiled f16 %7.3f ms  differing: f32 %zu "
              "(max %.3g), f16 %zu (max %.3g); peak %.3g (rc %d/%d/%d)\n",
              c.name, c.heads, c.cols, c.kdim, tokens, ms_old, ms_new,
              ms_old / ms_new, ms_half, f32.count, f32.max, half.count,
              half.max, peak, rc_old, rc_new, rc_half);
  std::fflush(stdout);
  hipFree(x);
  hipFree(w);
  hipFree(out_old);
  hipFree(out_new);
  hipFree(out_half);
  hipFree(out_half_f32);
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::uint32_t> tokens;
  for (int i = 1; i < argc; ++i) tokens.push_back(std::stoul(argv[i]));
  if (tokens.empty()) tokens.push_back(2135);
  for (const std::uint32_t count : tokens) {
    for (const Case& c : kCases) Run(c, count);
  }
  return 0;
}
