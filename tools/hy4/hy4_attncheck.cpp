// Compare the attention GEMMs (narrow vs wide tiles) against a CPU reference.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

extern "C" int hy4_attn_gemm_scores(const void* a, int lda, const void* b,
                                    int ldb, float* c, int ldc, int rows,
                                    int ncols, int kdim, float scale, int add,
                                    hipStream_t stream);
extern "C" int hy4_attn_gemm_value(const void* a, int lda, const void* v,
                                   int ldv, float* out, int ldout, int rows,
                                   int ncols, int kdim, hipStream_t stream,
                                   bool add);
extern "C" int hy4_attn_gemm_value_dual(
    const void* a_hi, const void* a_lo, int lda, const void* v, int ldv,
    float* out, int ldout, int rows, int ncols, int kdim,
    hipStream_t stream);

namespace {

using Half = _Float16;

Half MakeHalf(int i) {
  const float v = std::sin(0.0013F * static_cast<float>(i)) * 1.5F;
  return static_cast<Half>(v);
}

float ToFloat(Half h) { return static_cast<float>(h); }

int Fail(const char* what, double diff, double tol, double scale) {
  std::printf("FAIL %s maxdiff=%.6g tol=%.6g scale=%.6g\n", what, diff, tol,
              scale);
  return 1;
}

}  // namespace

int main() {
  int failures = 0;
  struct Shape {
    int rows, ncols, kdim;
  };
  // Multiple of the tile sizes, ragged, and a tiny one.
  const Shape score_shapes[] = {{128, 128, 64}, {200, 300, 576},
                                {130, 129, 256}, {64, 40, 96}};
  for (const auto& sh : score_shapes) {
    const int rows = sh.rows, ncols = sh.ncols, kdim = sh.kdim;
    std::vector<Half> ha(static_cast<size_t>(rows) * kdim);
    std::vector<Half> hb(static_cast<size_t>(ncols) * kdim);
    for (size_t i = 0; i < ha.size(); ++i) ha[i] = MakeHalf(static_cast<int>(i));
    for (size_t i = 0; i < hb.size(); ++i) hb[i] = MakeHalf(static_cast<int>(i + 7919));
    std::vector<double> ref(static_cast<size_t>(rows) * ncols);
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < ncols; ++c) {
        double sum = 0.0;
        for (int k = 0; k < kdim; ++k) {
          sum += static_cast<double>(ToFloat(ha[(size_t)r * kdim + k])) *
                 static_cast<double>(ToFloat(hb[(size_t)c * kdim + k]));
        }
        ref[(size_t)r * ncols + c] = sum * 0.0625;
      }
    }
    Half* da = nullptr;
    Half* db = nullptr;
    float* dc = nullptr;
    hipMalloc(&da, ha.size() * sizeof(Half));
    hipMalloc(&db, hb.size() * sizeof(Half));
    hipMalloc(&dc, ref.size() * sizeof(float));
    hipMemcpy(da, ha.data(), ha.size() * sizeof(Half), hipMemcpyHostToDevice);
    hipMemcpy(db, hb.data(), hb.size() * sizeof(Half), hipMemcpyHostToDevice);
    std::vector<float> got(ref.size());
    for (int wide = 0; wide < 2; ++wide) {
      setenv("HY4_NO_ATTN_WIDE", wide ? "0" : "1", 1);
      if (wide) {
        unsetenv("HY4_NO_ATTN_WIDE");
        setenv("HY4_ATTN_WIDE", "1", 1);
      }
      hipMemset(dc, 0, ref.size() * sizeof(float));
      if (!hy4_attn_gemm_scores(da, kdim, db, kdim, dc, ncols, rows, ncols,
                                kdim, 0.0625F, 0, nullptr)) {
        std::printf("score kernel failed\n");
        return 1;
      }
      hipDeviceSynchronize();
      hipMemcpy(got.data(), dc, ref.size() * sizeof(float),
                hipMemcpyDeviceToHost);
      double mx = 0.0, scale = 0.0;
      for (size_t i = 0; i < ref.size(); ++i) {
        mx = std::fmax(mx, std::fabs(static_cast<double>(got[i]) - ref[i]));
        scale = std::fmax(scale, std::fabs(ref[i]));
      }
      std::printf("score %s rows=%d ncols=%d k=%d maxdiff=%.6g rel=%.3g\n",
                  wide ? "wide" : "narrow", rows, ncols, kdim, mx,
                  scale > 0 ? mx / scale : mx);
      if (mx > 2e-2 + 1e-3 * scale) {
        failures += Fail("score", mx, 2e-2, scale);
      }
    }
    hipFree(da);
    hipFree(db);
    hipFree(dc);
  }

  // Value sweep with split probabilities.
  {
    const int rows = 257, ncols = 520, kdim = 1000;
    std::vector<Half> hhi(static_cast<size_t>(rows) * kdim);
    std::vector<Half> hlo(static_cast<size_t>(rows) * kdim);
    std::vector<Half> hv(static_cast<size_t>(kdim) * ncols);
    for (size_t i = 0; i < hhi.size(); ++i) {
      hhi[i] = MakeHalf(static_cast<int>(i));
      hlo[i] = static_cast<Half>(ToFloat(MakeHalf(static_cast<int>(i) + 3)) * 1e-3F);
    }
    for (size_t i = 0; i < hv.size(); ++i) hv[i] = MakeHalf(static_cast<int>(i + 104729));
    std::vector<double> ref(static_cast<size_t>(rows) * ncols);
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < ncols; ++c) {
        double sum = 0.0;
        for (int k = 0; k < kdim; ++k) {
          sum += (static_cast<double>(ToFloat(hhi[(size_t)r * kdim + k])) +
                  static_cast<double>(ToFloat(hlo[(size_t)r * kdim + k]))) *
                 static_cast<double>(ToFloat(hv[(size_t)k * ncols + c]));
        }
        ref[(size_t)r * ncols + c] = sum;
      }
    }
    Half *dhi = nullptr, *dlo = nullptr, *dv = nullptr;
    float* dc = nullptr;
    hipMalloc(&dhi, hhi.size() * sizeof(Half));
    hipMalloc(&dlo, hlo.size() * sizeof(Half));
    hipMalloc(&dv, hv.size() * sizeof(Half));
    hipMalloc(&dc, ref.size() * sizeof(float));
    hipMemcpy(dhi, hhi.data(), hhi.size() * sizeof(Half), hipMemcpyHostToDevice);
    hipMemcpy(dlo, hlo.data(), hlo.size() * sizeof(Half), hipMemcpyHostToDevice);
    hipMemcpy(dv, hv.data(), hv.size() * sizeof(Half), hipMemcpyHostToDevice);
    std::vector<float> got(ref.size());
    for (int wide = 0; wide < 2; ++wide) {
      setenv("HY4_NO_ATTN_WIDE", wide ? "0" : "1", 1);
      if (wide) {
        unsetenv("HY4_NO_ATTN_WIDE");
        setenv("HY4_ATTN_WIDE", "1", 1);
      }
      hipMemset(dc, 0, ref.size() * sizeof(float));
      if (!hy4_attn_gemm_value_dual(dhi, dlo, kdim, dv, ncols, dc, ncols,
                                    rows, ncols, kdim, nullptr)) {
        std::printf("value kernel failed\n");
        return 1;
      }
      hipDeviceSynchronize();
      hipMemcpy(got.data(), dc, ref.size() * sizeof(float),
                hipMemcpyDeviceToHost);
      double mx = 0.0, scale = 0.0;
      for (size_t i = 0; i < ref.size(); ++i) {
        mx = std::fmax(mx, std::fabs(static_cast<double>(got[i]) - ref[i]));
        scale = std::fmax(scale, std::fabs(ref[i]));
      }
      std::printf("value %s rows=%d ncols=%d k=%d maxdiff=%.6g rel=%.3g\n",
                  wide ? "wide" : "narrow", rows, ncols, kdim, mx,
                  scale > 0 ? mx / scale : mx);
      if (mx > 3e-2 + 2e-3 * scale) {
        failures += Fail("value", mx, 3e-2, scale);
      }
    }
    hipFree(dhi);
    hipFree(dlo);
    hipFree(dv);
    hipFree(dc);
  }
  // Timing at shapes close to a 4K-token prefill chunk (64 heads => the row
  // count is tokens*heads; we use a smaller row count here).
  {
    const int rows = 16384, ncols = 4096, kdim = 576;
    Half* da = nullptr;
    Half* db = nullptr;
    float* dc = nullptr;
    hipMalloc(&da, (size_t)rows * kdim * sizeof(Half));
    hipMalloc(&db, (size_t)ncols * kdim * sizeof(Half));
    hipMalloc(&dc, (size_t)rows * ncols * sizeof(float));
    hipMemset(da, 0x3c, (size_t)rows * kdim * sizeof(Half));
    hipMemset(db, 0x3c, (size_t)ncols * kdim * sizeof(Half));
    for (int wide = 0; wide < 2; ++wide) {
      setenv("HY4_NO_ATTN_WIDE", wide ? "0" : "1", 1);
      if (wide) {
        unsetenv("HY4_NO_ATTN_WIDE");
        setenv("HY4_ATTN_WIDE", "1", 1);
      }
      hy4_attn_gemm_scores(da, kdim, db, kdim, dc, ncols, rows, ncols, kdim,
                           1.0F, 0, nullptr);
      hipDeviceSynchronize();
      hipEvent_t t0, t1;
      hipEventCreate(&t0);
      hipEventCreate(&t1);
      hipEventRecord(t0);
      const int iters = 5;
      for (int i = 0; i < iters; ++i) {
        hy4_attn_gemm_scores(da, kdim, db, kdim, dc, ncols, rows, ncols, kdim,
                             1.0F, 0, nullptr);
      }
      hipEventRecord(t1);
      hipEventSynchronize(t1);
      float ms = 0.0F;
      hipEventElapsedTime(&ms, t0, t1);
      const double flops = 2.0 * rows * ncols * kdim * iters;
      std::printf("bench score %s %.3f ms %.2f TFLOPS\n",
                  wide ? "wide" : "narrow", ms / iters,
                  flops / (ms * 1e-3) / 1e12);
      hipEventDestroy(t0);
      hipEventDestroy(t1);
    }
    hipFree(da);
    hipFree(db);
    hipFree(dc);
  }
  {
    const int rows = 16384, ncols = 512, kdim = 4096;
    Half *dhi = nullptr, *dlo = nullptr, *dv = nullptr;
    float* dc = nullptr;
    hipMalloc(&dhi, (size_t)rows * kdim * sizeof(Half));
    hipMalloc(&dlo, (size_t)rows * kdim * sizeof(Half));
    hipMalloc(&dv, (size_t)kdim * ncols * sizeof(Half));
    hipMalloc(&dc, (size_t)rows * ncols * sizeof(float));
    hipMemset(dhi, 0x3c, (size_t)rows * kdim * sizeof(Half));
    hipMemset(dlo, 0x3c, (size_t)rows * kdim * sizeof(Half));
    hipMemset(dv, 0x3c, (size_t)kdim * ncols * sizeof(Half));
    for (int wide = 0; wide < 2; ++wide) {
      setenv("HY4_NO_ATTN_WIDE", wide ? "0" : "1", 1);
      if (wide) {
        unsetenv("HY4_NO_ATTN_WIDE");
        setenv("HY4_ATTN_WIDE", "1", 1);
      }
      hy4_attn_gemm_value_dual(dhi, dlo, kdim, dv, ncols, dc, ncols, rows,
                               ncols, kdim, nullptr);
      hipDeviceSynchronize();
      hipEvent_t t0, t1;
      hipEventCreate(&t0);
      hipEventCreate(&t1);
      hipEventRecord(t0);
      const int iters = 5;
      for (int i = 0; i < iters; ++i) {
        hy4_attn_gemm_value_dual(dhi, dlo, kdim, dv, ncols, dc, ncols, rows,
                                 ncols, kdim, nullptr);
      }
      hipEventRecord(t1);
      hipEventSynchronize(t1);
      float ms = 0.0F;
      hipEventElapsedTime(&ms, t0, t1);
      const double flops = 2.0 * rows * ncols * kdim * iters * 2.0;
      std::printf("bench value %s %.3f ms %.2f TFLOPS\n",
                  wide ? "wide" : "narrow", ms / iters,
                  flops / (ms * 1e-3) / 1e12);
      hipEventDestroy(t0);
      hipEventDestroy(t1);
    }
    hipFree(dhi);
    hipFree(dlo);
    hipFree(dv);
    hipFree(dc);
  }
  std::printf("%s\n", failures == 0 ? "OK" : "FAILED");
  return failures == 0 ? 0 : 1;
}
