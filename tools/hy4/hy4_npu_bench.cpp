#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/npu/bfp_gemm.hpp"
#include "src/core/npu/npu.hpp"
#include "src/families/qwen/kernels/ops/prefill_fp16.hpp"
#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"

namespace {

constexpr std::uint32_t kK = 3072u;
constexpr std::uint32_t kBand = 512u;
constexpr std::uint32_t kKb = kK / 64u;   // 48
constexpr std::uint32_t kKc = kK / 512u;  // 6
constexpr std::uint32_t kStripWords = (kBand / 4u) * 512u / 8u * 9u / 4u;  // 18432
constexpr std::uint32_t kTileWords = 2304u;

void CheckHip(hipError_t err, const char* what) {
  if (err != hipSuccess) {
    std::fprintf(stderr, "HIP error (%s): %s\n", what, hipGetErrorString(err));
    std::exit(1);
  }
}

struct __attribute__((packed)) Q8_0Blk {
  std::uint16_t d;
  std::int8_t qs[32];
};

double UsSince(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::micro>(
             std::chrono::steady_clock::now() - t0)
      .count();
}

struct BenchNpuRunner {
  gufo::npu::Device dev;
  gufo::npu::Program prog;
  gufo::npu::DispatchLibrary gen;
  gufo::npu::Buffer arena;
  struct Slot {
    gufo::npu::Buffer a_bo, c_bo;
    gufo::npu::Instructions ins;
    std::uint8_t* pin_a{nullptr};
    std::uint16_t* pin_c{nullptr};
    hipEvent_t ev_packed{nullptr};
    bool done{true};
  };
  Slot slots[2];
  hipStream_t pack_stream{nullptr};
  std::mutex mu;
  std::condition_variable cv;
  struct Job {
    int slot;
    std::uint32_t b_words;
    std::uint32_t rows;
    std::uint32_t n;
    std::uint32_t k;
  };
  std::deque<Job> queue;
  bool stop{false};
  std::thread worker;

  // Profiling accumulators from worker thread.
  double wait_pack_us{0}, h2bo_us{0}, to_dev_us{0}, npu_us{0}, from_dev_us{0},
      bo2h_us{0};
  std::uint64_t jobs_done{0};

  void Init(std::size_t arena_bytes, gufo::npu::Memory a_mem,
            gufo::npu::Memory c_mem) {
    dev = gufo::npu::Device::Open(0);
    const auto dir = gufo::npu::FindDesign("bfpgemm");
    prog = gufo::npu::Program::Load(dev, dir / "bfpgemm.xclbin");
    gen = gufo::npu::DispatchLibrary::Open(dir / "bfpgemm_dispatch.so", 16);
    arena = prog.Allocate(arena_bytes, 4, gufo::npu::Memory::kHostOnly);
    CheckHip(hipStreamCreateWithFlags(&pack_stream, hipStreamNonBlocking),
             "create npu pack stream");
    for (int i = 0; i < 2; ++i) {
      slots[i].a_bo = prog.Allocate(std::size_t(16) << 20, 3, a_mem);
      slots[i].c_bo = prog.Allocate(std::size_t(32) << 20, 5, c_mem);
      slots[i].ins = prog.AllocateInstructions(1 << 16);
      CheckHip(hipHostMalloc(reinterpret_cast<void**>(&slots[i].pin_a),
                             std::size_t(16) << 20, hipHostMallocNonCoherent),
               "alloc pin_a");
      CheckHip(hipHostMalloc(reinterpret_cast<void**>(&slots[i].pin_c),
                             std::size_t(32) << 20, hipHostMallocNonCoherent),
               "alloc pin_c");
      CheckHip(hipEventCreateWithFlags(&slots[i].ev_packed,
                                       hipEventDisableTiming),
               "create ev_packed");
    }
    worker = std::thread([this] { WorkerLoop(); });
  }

  ~BenchNpuRunner() {
    {
      std::lock_guard lock(mu);
      stop = true;
    }
    cv.notify_all();
    if (worker.joinable()) worker.join();
    for (int i = 0; i < 2; ++i) {
      if (slots[i].ev_packed) (void)hipEventDestroy(slots[i].ev_packed);
      if (slots[i].pin_a) (void)hipHostFree(slots[i].pin_a);
      if (slots[i].pin_c) (void)hipHostFree(slots[i].pin_c);
    }
    if (pack_stream) (void)hipStreamDestroy(pack_stream);
  }

  void BuildIns(Slot& s, std::uint32_t b_words, std::uint32_t bands,
                std::uint32_t groups, std::uint32_t k) {
    const std::int32_t kc = static_cast<std::int32_t>((k + 511u) / 512u);
    const std::int32_t kb = static_cast<std::int32_t>((k + 63u) / 64u);
    const std::int32_t ng = static_cast<std::int32_t>(groups);
    std::vector<std::uint32_t> txn(4, 0);
    std::uint32_t ops = 0;
    for (std::uint32_t b = 0; b < bands; ++b) {
      const std::size_t a_base =
          static_cast<std::size_t>(b) * kc * kStripWords;
      const std::size_t a_row = static_cast<std::size_t>(bands) * kc * kStripWords;
      const std::size_t b_col = static_cast<std::size_t>(groups) * kb * kTileWords;
      const std::size_t c_base =
          static_cast<std::size_t>(b) * groups * 8u * kBand * 64u;
      const std::int32_t c_col = static_cast<std::int32_t>(groups * kBand * 128u / 2u);
      const std::int32_t sc[16] = {
          ng,
          1,
          kb,
          ng,
          kc,
          ng * kb,
          0,
          static_cast<std::int32_t>(a_base),
          static_cast<std::int32_t>(a_row),
          static_cast<std::int32_t>(b_words),
          static_cast<std::int32_t>(b_col),
          static_cast<std::int32_t>(c_base),
          c_col,
          ng,
          ng,
          ng,
      };
      const auto words = gen.Generate(sc);
      if (ops == 0) {
        txn[0] = words[0];
        txn[1] = words[1];
      }
      ops += words[2];
      txn.insert(txn.end(), words.begin() + 4, words.end());
    }
    txn[2] = ops;
    txn[3] = static_cast<std::uint32_t>(txn.size() * 4u);
    s.ins.Assign(txn);
  }

  void Enqueue(int slot, std::uint32_t b_words, const void* x_f16_dev,
               std::uint32_t rows, std::uint32_t n, std::uint32_t k,
               hipEvent_t ev_src_ready) {
    if (ev_src_ready != nullptr) {
      CheckHip(hipStreamWaitEvent(pack_stream, ev_src_ready, 0), "wait src");
    }
    hy4_npu_pack_a_f16(x_f16_dev, slots[slot].pin_a, rows, k, pack_stream);
    CheckHip(hipEventRecord(slots[slot].ev_packed, pack_stream),
             "record packed");
    {
      std::lock_guard lock(mu);
      slots[slot].done = false;
      queue.push_back(Job{slot, b_words, rows, n, k});
    }
    cv.notify_one();
  }

  const std::uint16_t* WaitSlot(int slot) {
    std::unique_lock lock(mu);
    cv.wait(lock, [&] { return slots[slot].done; });
    return slots[slot].pin_c;
  }

  void ResetStats() {
    std::lock_guard lock(mu);
    wait_pack_us = h2bo_us = to_dev_us = npu_us = from_dev_us = bo2h_us = 0;
    jobs_done = 0;
  }

  void WorkerLoop() {
    for (;;) {
      Job job;
      {
        std::unique_lock lock(mu);
        cv.wait(lock, [&] { return stop || !queue.empty(); });
        if (stop) return;
        job = queue.front();
        queue.pop_front();
      }
      Slot& s = slots[job.slot];
      const std::uint32_t bands = (job.rows + kBand - 1u) / kBand;
      const std::uint32_t groups = (job.n + 1023u) / 1024u;
      const std::uint32_t kc = (job.k + 511u) / 512u;
      const std::size_t a_bytes =
          static_cast<std::size_t>(bands) * 4u * kc * kStripWords * 4u;
      const std::size_t c_bytes =
          static_cast<std::size_t>(bands) * 8u * groups * kBand * 128u * 2u;

      auto t0 = std::chrono::steady_clock::now();
      CheckHip(hipEventSynchronize(s.ev_packed), "sync packed");
      const double wp = UsSince(t0);

      t0 = std::chrono::steady_clock::now();
      std::memcpy(s.a_bo.data(), s.pin_a, a_bytes);
      const double h2b = UsSince(t0);

      t0 = std::chrono::steady_clock::now();
      BuildIns(s, job.b_words, bands, groups, job.k);
      s.a_bo.ToDevice(0, a_bytes);
      const double td = UsSince(t0);

      t0 = std::chrono::steady_clock::now();
      prog.Start(s.ins, {&s.a_bo, &arena, &s.c_bo}).Wait();
      const double npu = UsSince(t0);

      t0 = std::chrono::steady_clock::now();
      s.c_bo.FromDevice(0, c_bytes);
      const double fd = UsSince(t0);

      t0 = std::chrono::steady_clock::now();
      std::memcpy(s.pin_c, s.c_bo.data(), c_bytes);
      const double b2h = UsSince(t0);

      {
        std::lock_guard lock(mu);
        wait_pack_us += wp;
        h2bo_us += h2b;
        to_dev_us += td;
        npu_us += npu;
        from_dev_us += fd;
        bo2h_us += b2h;
        ++jobs_done;
        s.done = true;
      }
      cv.notify_all();
    }
  }
};

void FillQ8Matrix(std::uint32_t n, std::uint32_t k, std::uint32_t seed,
                  std::vector<Q8_0Blk>* out_q8,
                  std::vector<float>* out_f32) {
  const std::uint32_t nb = k / 32u;
  out_q8->resize(static_cast<std::size_t>(n) * nb);
  out_f32->resize(static_cast<std::size_t>(n) * k);
  for (std::uint32_t r = 0; r < n; ++r) {
    for (std::uint32_t b = 0; b < nb; ++b) {
      const std::uint32_t s = seed + r * 97u + b * 19u;
      Q8_0Blk blk{};
      const float scale = 0.002f * static_cast<float>(1u + (s % 5u));
      const __half d_h = __float2half(scale);
      std::memcpy(&blk.d, &d_h, 2);
      const float sc_actual = __half2float(d_h);
      for (int i = 0; i < 32; ++i) {
        const std::int8_t q = static_cast<std::int8_t>(
            static_cast<int>((s * 7u + i * 11u) % 33u) - 16);
        blk.qs[i] = q;
        (*out_f32)[(static_cast<std::size_t>(r) * k) + b * 32u + i] =
            sc_actual * static_cast<float>(q);
      }
      (*out_q8)[static_cast<std::size_t>(r) * nb + b] = blk;
    }
  }
}

void CheckKernelAccuracy(BenchNpuRunner& npu) {
  std::printf("=== Step 1: Kernel & End-to-End Accuracy Check ===\n");
  for (std::uint32_t n : {4096u, 8192u}) {
    std::vector<Q8_0Blk> h_w_q8;
    std::vector<float> h_w_f32;
    FillQ8Matrix(n, kK, 42u + n, &h_w_q8, &h_w_f32);

    const std::uint32_t rows = 2048u;
    std::vector<__half> h_x(rows * kK), h_proj(rows * n);
    for (std::size_t i = 0; i < h_x.size(); ++i) {
      h_x[i] = __float2half(0.05f * std::sin(0.017f * static_cast<float>((i % 997u) + 1u)));
    }
    for (std::size_t i = 0; i < h_proj.size(); ++i) {
      h_proj[i] = __float2half(0.2f * std::cos(0.013f * static_cast<float>((i % 887u) + 1u)));
    }

    // Compare hy4_npu_encode_q8_weights against gufo::npu::BfpGemm::Upload.
    auto ref_gemm = gufo::npu::BfpGemm::Open(
        npu.dev, gufo::npu::FindDesign("bfpgemm"), std::size_t(64) << 20);
    std::vector<float> ref_y(static_cast<std::size_t>(rows) * n);
    std::vector<float> h_x_f32(h_x.size());
    for (std::size_t i = 0; i < h_x.size(); ++i) h_x_f32[i] = __half2float(h_x[i]);
    const int ref_id = ref_gemm.Upload(static_cast<int>(n), static_cast<int>(kK), h_w_f32);
    ref_gemm.Run(ref_id, h_x_f32.data(), static_cast<int>(rows), ref_y.data());

    void *d_w = nullptr, *d_x = nullptr, *d_proj = nullptr, *d_out_gpu = nullptr,
         *d_out_npu = nullptr;
    std::uint8_t* pin_w_stage = nullptr;
    const std::size_t w_npu_bytes = static_cast<std::size_t>(n / 1024u) * 8u * kKb * 9216u;
    CheckHip(hipMalloc(&d_w, h_w_q8.size() * sizeof(Q8_0Blk)), "m d_w");
    CheckHip(hipMalloc(&d_x, h_x.size() * 2u), "m d_x");
    CheckHip(hipMalloc(&d_proj, h_proj.size() * 2u), "m d_proj");
    CheckHip(hipMalloc(&d_out_gpu, h_proj.size() * 2u), "m d_ogpu");
    CheckHip(hipMalloc(&d_out_npu, h_proj.size() * 2u), "m d_onpu");
    CheckHip(hipHostMalloc(reinterpret_cast<void**>(&pin_w_stage), w_npu_bytes,
                           hipHostMallocNonCoherent),
             "m pin_w");
    CheckHip(hipMemcpy(d_w, h_w_q8.data(), h_w_q8.size() * sizeof(Q8_0Blk),
                       hipMemcpyHostToDevice),
             "cp w");
    CheckHip(hipMemcpy(d_x, h_x.data(), h_x.size() * 2u, hipMemcpyHostToDevice),
             "cp x");
    CheckHip(hipMemcpy(d_proj, h_proj.data(), h_proj.size() * 2u,
                       hipMemcpyHostToDevice),
             "cp proj");

    if (!hy4_npu_encode_q8_weights(d_w, pin_w_stage, n, kK, nullptr)) {
      std::fprintf(stderr, "encode_q8_weights failed\n");
      std::exit(1);
    }
    CheckHip(hipDeviceSynchronize(), "sync enc");
    std::memcpy(npu.arena.data(), pin_w_stage, w_npu_bytes);
    npu.arena.ToDevice(0, w_npu_bytes);

    gufo::hip::LaunchBatchedQuantGEMMAttnGateFp16InHalf(
        gufo::core::GgmlType::kQ8_0, d_w, d_x, d_proj, d_out_gpu, rows, n, kK,
        nullptr);
    CheckHip(hipDeviceSynchronize(), "sync gpu ref");

    npu.Enqueue(0, 0, d_x, rows, n, kK, nullptr);
    const std::uint16_t* pin_c = npu.WaitSlot(0);
    if (!hy4_npu_attn_gate_epilogue_f16(pin_c, d_proj, 1, d_out_npu, rows, n,
                                        nullptr)) {
      std::fprintf(stderr, "epilogue failed\n");
      std::exit(1);
    }
    CheckHip(hipDeviceSynchronize(), "sync epilogue");

    std::vector<__half> gpu_h(h_proj.size()), npu_h(h_proj.size());
    CheckHip(hipMemcpy(gpu_h.data(), d_out_gpu, gpu_h.size() * 2u,
                       hipMemcpyDeviceToHost),
             "d2h gpu");
    CheckHip(hipMemcpy(npu_h.data(), d_out_npu, npu_h.size() * 2u,
                       hipMemcpyDeviceToHost),
             "d2h npu");
    double num = 0, den = 0;
    for (std::size_t i = 0; i < gpu_h.size(); ++i) {
      const double a = __half2float(gpu_h[i]);
      const double b = __half2float(npu_h[i]);
      num += (a - b) * (a - b);
      den += a * a;
    }
    const double rel_gate = std::sqrt(num / std::max(den, 1e-30));

    // Also check raw matmul output (c_bf16) vs BfpGemm::Run!
    double raw_num = 0, raw_den = 0, max_abs = 0;
    const std::uint32_t groups = n / 1024u;
    for (std::uint32_t r = 0; r < rows; ++r) {
      const std::uint32_t b = r >> 9;
      const std::uint32_t rb = r & 511u;
      for (std::uint32_t col_idx = 0; col_idx < n; ++col_idx) {
        const std::uint32_t nt = col_idx >> 7;
        const std::uint32_t g = nt >> 3;
        const std::uint32_t col = nt & 7u;
        const std::size_t ci =
            ((((std::size_t(b) * 8u + col) * groups + g) * 512u + rb) * 128u) +
            (col_idx & 127u);
        const std::uint32_t bits = static_cast<std::uint32_t>(pin_c[ci]) << 16;
        float got = 0;
        std::memcpy(&got, &bits, 4);
        const double rf = ref_y[std::size_t(r) * n + col_idx];
        raw_num += (got - rf) * (got - rf);
        raw_den += rf * rf;
        max_abs = std::max(max_abs, std::fabs(got - rf));
      }
    }
    const double rel_raw = std::sqrt(raw_num / std::max(raw_den, 1e-30));
    std::printf("  n=%u k=%u rows=%u: raw_bfp_vs_cpu_ref=%.3e (max_abs=%.4f), "
                "gated_npu_vs_gpu_q8=%.3e\n",
                n, kK, rows, rel_raw, max_abs, rel_gate);
    if (rel_raw > 5e-4 || rel_gate > 2e-2) {
      std::fprintf(stderr, "Accuracy check FAILED (rel_raw=%.3e, rel_gate=%.3e)\n",
                   rel_raw, rel_gate);
      std::exit(1);
    }
    (void)hipFree(d_w);
    (void)hipFree(d_x);
    (void)hipFree(d_proj);
    (void)hipFree(d_out_gpu);
    (void)hipFree(d_out_npu);
    (void)hipHostFree(pin_w_stage);
  }
}

void BenchStandaloneAndPowerWall(BenchNpuRunner& npu) {
  // Upload both 8192x3072 (SWA, 27 MiB) and 4096x3072 (MLA, 13.5 MiB) +
  // heavy simulated GPU layer weights (wq_b 8192x1024, wo 3072x8192, dense 9216x3072).
  std::vector<Q8_0Blk> q8_gate_swa, q8_gate_mla, q8_wqb, q8_wo, q8_dense, q8_dn;
  std::vector<float> tmp_f32;
  FillQ8Matrix(8192, 3072, 100, &q8_gate_swa, &tmp_f32);
  FillQ8Matrix(4096, 3072, 200, &q8_gate_mla, &tmp_f32);
  FillQ8Matrix(8192, 1024, 300, &q8_wqb, &tmp_f32);
  FillQ8Matrix(3072, 8192, 400, &q8_wo, &tmp_f32);
  FillQ8Matrix(9216, 3072, 500, &q8_dense, &tmp_f32);
  FillQ8Matrix(3072, 9216, 600, &q8_dn, &tmp_f32);

  void *d_gate_swa = nullptr, *d_gate_mla = nullptr, *d_wqb = nullptr,
       *d_wo = nullptr, *d_dense = nullptr, *d_dn = nullptr;
  CheckHip(hipMalloc(&d_gate_swa, q8_gate_swa.size() * 34), "gswa");
  CheckHip(hipMalloc(&d_gate_mla, q8_gate_mla.size() * 34), "gmla");
  CheckHip(hipMalloc(&d_wqb, q8_wqb.size() * 34), "wqb");
  CheckHip(hipMalloc(&d_wo, q8_wo.size() * 34), "wo");
  CheckHip(hipMalloc(&d_dense, q8_dense.size() * 34), "dense");
  CheckHip(hipMalloc(&d_dn, q8_dn.size() * 34), "dn");
  CheckHip(hipMemcpy(d_gate_swa, q8_gate_swa.data(), q8_gate_swa.size() * 34, hipMemcpyHostToDevice), "c1");
  CheckHip(hipMemcpy(d_gate_mla, q8_gate_mla.data(), q8_gate_mla.size() * 34, hipMemcpyHostToDevice), "c2");
  CheckHip(hipMemcpy(d_wqb, q8_wqb.data(), q8_wqb.size() * 34, hipMemcpyHostToDevice), "c3");
  CheckHip(hipMemcpy(d_wo, q8_wo.data(), q8_wo.size() * 34, hipMemcpyHostToDevice), "c4");
  CheckHip(hipMemcpy(d_dense, q8_dense.data(), q8_dense.size() * 34, hipMemcpyHostToDevice), "c5");
  CheckHip(hipMemcpy(d_dn, q8_dn.data(), q8_dn.size() * 34, hipMemcpyHostToDevice), "c6");

  const std::size_t swa_w_bytes = 8u * 8u * kKb * 9216u;
  const std::size_t mla_w_bytes = 4u * 8u * kKb * 9216u;
  std::uint8_t* pin_w = nullptr;
  CheckHip(hipHostMalloc(reinterpret_cast<void**>(&pin_w), swa_w_bytes,
                         hipHostMallocNonCoherent),
           "pin_w");
  hy4_npu_encode_q8_weights(d_gate_swa, pin_w, 8192, 3072, nullptr);
  CheckHip(hipDeviceSynchronize(), "e1");
  std::memcpy(npu.arena.data(), pin_w, swa_w_bytes);
  hy4_npu_encode_q8_weights(d_gate_mla, pin_w, 4096, 3072, nullptr);
  CheckHip(hipDeviceSynchronize(), "e2");
  std::memcpy(npu.arena.data() + swa_w_bytes, pin_w, mla_w_bytes);
  npu.arena.ToDevice(0, swa_w_bytes + mla_w_bytes);
  const std::uint32_t swa_b_words = 0;
  const std::uint32_t mla_b_words = static_cast<std::uint32_t>(swa_w_bytes / 4u);

  void *d_x = nullptr, *d_q_x = nullptr, *d_proj = nullptr, *d_gate_out = nullptr,
       *d_qout = nullptr, *d_wo_out = nullptr, *d_dmid = nullptr, *d_dout = nullptr;
  CheckHip(hipMalloc(&d_x, 4096u * 3072u * 2u), "dx");
  CheckHip(hipMalloc(&d_q_x, 4096u * 1024u * 2u), "dqx");
  CheckHip(hipMalloc(&d_proj, 2048u * 8192u * 2u), "dproj");
  CheckHip(hipMalloc(&d_gate_out, 2048u * 8192u * 2u), "dgo");
  CheckHip(hipMalloc(&d_qout, 4096u * 8192u * 4u), "dqo");
  CheckHip(hipMalloc(&d_wo_out, 2048u * 3072u * 4u), "dwo");
  CheckHip(hipMalloc(&d_dmid, 2048u * 9216u * 2u), "ddm");
  CheckHip(hipMalloc(&d_dout, 2048u * 3072u * 4u), "ddo");
  CheckHip(hipMemset(d_x, 0x3c, 4096u * 3072u * 2u), "ms1");
  CheckHip(hipMemset(d_q_x, 0x3c, 4096u * 1024u * 2u), "ms2");
  CheckHip(hipMemset(d_proj, 0x3c, 2048u * 8192u * 2u), "ms3");
  CheckHip(hipMemset(d_gate_out, 0x3c, 2048u * 8192u * 2u), "ms4");
  CheckHip(hipMemset(d_dmid, 0x3c, 2048u * 9216u * 2u), "ms5");
  CheckHip(hipDeviceSynchronize(), "ms_sync");

  std::printf("\n=== Step 2: Standalone Latency (NPU vs GPU Q8_0) ===\n");
  for (std::uint32_t n : {8192u, 4096u}) {
    const std::uint32_t bw = (n == 8192u) ? swa_b_words : mla_b_words;
    void* d_w_gpu = (n == 8192u) ? d_gate_swa : d_gate_mla;
    for (std::uint32_t rows : {512u, 1024u, 1536u, 2048u}) {
      // Warm
      for (int i = 0; i < 3; ++i) {
        npu.Enqueue(0, bw, d_x, rows, n, kK, nullptr);
        const std::uint16_t* pc = npu.WaitSlot(0);
        hy4_npu_attn_gate_epilogue_f16(pc, d_proj, 1, d_gate_out, rows, n, nullptr);
        gufo::hip::LaunchBatchedQuantGEMMAttnGateFp16InHalf(
            gufo::core::GgmlType::kQ8_0, d_w_gpu, d_x, d_proj, d_gate_out, rows,
            n, kK, nullptr);
      }
      CheckHip(hipDeviceSynchronize(), "warm st");
      npu.ResetStats();
      constexpr int kReps = 20;
      const auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < kReps; ++i) {
        npu.Enqueue(0, bw, d_x, rows, n, kK, nullptr);
        const std::uint16_t* pc = npu.WaitSlot(0);
        hy4_npu_attn_gate_epilogue_f16(pc, d_proj, 1, d_gate_out, rows, n, nullptr);
        CheckHip(hipDeviceSynchronize(), "st epi");
      }
      const double npu_total_ms = UsSince(t0) / (kReps * 1e3);

      const auto tg0 = std::chrono::steady_clock::now();
      for (int i = 0; i < kReps; ++i) {
        gufo::hip::LaunchBatchedQuantGEMMAttnGateFp16InHalf(
            gufo::core::GgmlType::kQ8_0, d_w_gpu, d_x, d_proj, d_gate_out, rows,
            n, kK, nullptr);
      }
      CheckHip(hipDeviceSynchronize(), "st gpu");
      const double gpu_ms = UsSince(tg0) / (kReps * 1e3);
      const double flops = 2.0 * rows * n * kK;
      std::printf(
          "  N=%4u rows=%4u: GPU=%.3f ms (%.2f TF) | NPU_wall=%.3f ms (%.2f TF) "
          "[pack=%.0fus h2bo=%.0fus todev=%.0fus npu=%.0fus fromdev=%.0fus bo2h=%.0fus]\n",
          n, rows, gpu_ms, flops / (gpu_ms * 1e9), npu_total_ms,
          flops / (npu_total_ms * 1e9),
          npu.wait_pack_us / kReps, npu.h2bo_us / kReps, npu.to_dev_us / kReps,
          npu.npu_us / kReps, npu.from_dev_us / kReps, npu.bo2h_us / kReps);
    }
  }

  std::printf("\n=== Step 3: Sustained 5s 118W Concurrent GPU + XDNA2 Overlap ===\n");
  std::printf("(Simulating full SP2 SWA layer: ~55-65ms GPU WMMA + own(2048) + peer(2048) attn_gate)\n");
  hipEvent_t ev_src = nullptr;
  CheckHip(hipEventCreateWithFlags(&ev_src, hipEventDisableTiming), "ev_src");

  auto run_sustain = [&](const char* label, std::uint32_t npu_own,
                         std::uint32_t npu_peer, std::uint32_t n) {
    const std::uint32_t bw = (n == 8192u) ? swa_b_words : mla_b_words;
    void* d_w_gpu = (n == 8192u) ? d_gate_swa : d_gate_mla;

    auto one_iter = [&]() {
      if (npu_own > 0) {
        CheckHip(hipEventRecord(ev_src, nullptr), "rec own");
        npu.Enqueue(0, bw, d_x, npu_own, n, kK, ev_src);
      }
      // Phase 1 (~10 ms before q_norm ready): wq_b + 1x wo proxy
      gufo::hip::LaunchBatchedQuantGEMMFp16(
          gufo::core::GgmlType::kQ8_0, d_wqb, d_q_x, static_cast<float*>(d_qout),
          4096, 8192, 1024, nullptr);
      // Launch NPU peer once q_norm arrives (~10 ms before peer attn_gate needed)
      if (npu_peer > 0) {
        CheckHip(hipEventRecord(ev_src, nullptr), "rec peer");
        npu.Enqueue(1, bw, static_cast<const std::uint16_t*>(d_x) + 2048u * kK,
                    npu_peer, n, kK, ev_src);
      }
      // Phase 2 (~14 ms): attention/wv_b proxy (two wo-sized GEMMs + one dense)
      gufo::hip::LaunchBatchedQuantGEMMFp16(
          gufo::core::GgmlType::kQ8_0, d_wo, d_gate_out,
          static_cast<float*>(d_wo_out), 2048, 3072, 8192, nullptr);
      gufo::hip::LaunchBatchedQuantGEMMFp16(
          gufo::core::GgmlType::kQ8_0, d_dense, d_x, static_cast<float*>(d_qout),
          2048, 9216, 3072, nullptr);

      // Step 7a: attn_gate(peer)
      if (npu_peer > 0) {
        const std::uint16_t* pc1 = npu.WaitSlot(1);
        hy4_npu_attn_gate_epilogue_f16(pc1, d_proj, 1, d_gate_out, npu_peer, n,
                                       nullptr);
      }
      const std::uint32_t gpu_peer_tail = 2048u - npu_peer;
      if (gpu_peer_tail > 0) {
        gufo::hip::LaunchBatchedQuantGEMMAttnGateFp16InHalf(
            gufo::core::GgmlType::kQ8_0, d_w_gpu,
            static_cast<const __half*>(d_x) + npu_peer * kK,
            static_cast<const __half*>(d_proj) + npu_peer * n,
            static_cast<__half*>(d_gate_out) + npu_peer * n, gpu_peer_tail, n,
            kK, nullptr);
      }
      // wo(peer)
      gufo::hip::LaunchBatchedQuantGEMMFp16(
          gufo::core::GgmlType::kQ8_0, d_wo, d_gate_out,
          static_cast<float*>(d_wo_out), 2048, 3072, 8192, nullptr);

      // Step 7b: attn_gate(own)
      if (npu_own > 0) {
        const std::uint16_t* pc0 = npu.WaitSlot(0);
        hy4_npu_attn_gate_epilogue_f16(pc0, d_proj, 1, d_gate_out, npu_own, n,
                                       nullptr);
      } else {
        gufo::hip::LaunchBatchedQuantGEMMAttnGateFp16InHalf(
            gufo::core::GgmlType::kQ8_0, d_w_gpu, d_x, d_proj, d_gate_out, 2048,
            n, kK, nullptr);
      }
      // wo(own) + Step 8 FFN proxy
      gufo::hip::LaunchBatchedQuantGEMMFp16(
          gufo::core::GgmlType::kQ8_0, d_wo, d_gate_out,
          static_cast<float*>(d_wo_out), 2048, 3072, 8192, nullptr);
      gufo::hip::LaunchBatchedQuantGEMMFp16(
          gufo::core::GgmlType::kQ8_0, d_dn, d_dmid,
          static_cast<float*>(d_dout), 2048, 3072, 9216, nullptr);
      CheckHip(hipDeviceSynchronize(), "iter sync");
    };

    for (int w = 0; w < 5; ++w) one_iter();
    npu.ResetStats();
    const auto t0 = std::chrono::steady_clock::now();
    int iters = 0;
    while (UsSince(t0) < 5.0e6) {
      one_iter();
      ++iters;
    }
    const double total_ms = UsSince(t0) / 1e3;
    const double ms_per_iter = total_ms / iters;
    std::printf(
        "  %-22s N=%4u: iters=%3d total=%.0fms ms/iter=%.3f (npu=%.2fms/job, h2bo+from=%.2fms/job)\n",
        label, n, iters, total_ms, ms_per_iter,
        npu.jobs_done ? (npu.npu_us / npu.jobs_done / 1e3) : 0.0,
        npu.jobs_done ? ((npu.h2bo_us + npu.to_dev_us + npu.from_dev_us + npu.bo2h_us) / npu.jobs_done / 1e3) : 0.0);
    std::fflush(stdout);
    return ms_per_iter;
  };

  const double base_swa = run_sustain("gpu_only", 0, 0, 8192);
  const double own_swa = run_sustain("own_2048", 2048, 0, 8192);
  const double p1024_swa = run_sustain("own_2048+peer_1024", 2048, 1024, 8192);
  const double p1536_swa = run_sustain("own_2048+peer_1536", 2048, 1536, 8192);
  const double p2048_swa = run_sustain("own_2048+peer_2048", 2048, 2048, 8192);
  std::printf("  SWA Summary speedups: own=%.2f%% | own+p1024=%.2f%% | own+p1536=%.2f%% | own+p2048=%.2f%%\n",
              (base_swa / own_swa - 1.0) * 100.0,
              (base_swa / p1024_swa - 1.0) * 100.0,
              (base_swa / p1536_swa - 1.0) * 100.0,
              (base_swa / p2048_swa - 1.0) * 100.0);

  const double base_mla = run_sustain("gpu_only_mla", 0, 0, 4096);
  const double both_mla = run_sustain("own+peer_2048_mla", 2048, 2048, 4096);
  std::printf("  MLA Summary speedup : own+p2048=%.2f%%\n",
              (base_mla / both_mla - 1.0) * 100.0);

  (void)hipEventDestroy(ev_src);
  (void)hipFree(d_dout);
  (void)hipFree(d_dmid);
  (void)hipFree(d_wo_out);
  (void)hipFree(d_qout);
  (void)hipFree(d_gate_out);
  (void)hipFree(d_proj);
  (void)hipFree(d_q_x);
  (void)hipFree(d_x);
  (void)hipHostFree(pin_w);
  (void)hipFree(d_dn);
  (void)hipFree(d_dense);
  (void)hipFree(d_wo);
  (void)hipFree(d_wqb);
  (void)hipFree(d_gate_mla);
  (void)hipFree(d_gate_swa);
}

}  // namespace

int main(int argc, char** argv) {
  bool cacheable_a = false;
  bool cacheable_c = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--cacheable-a") cacheable_a = true;
    if (a == "--cacheable-c") cacheable_c = true;
  }
  BenchNpuRunner npu;
  npu.Init(std::size_t(128) << 20,
           cacheable_a ? gufo::npu::Memory::kCacheable : gufo::npu::Memory::kHostOnly,
           cacheable_c ? gufo::npu::Memory::kCacheable : gufo::npu::Memory::kHostOnly);
  std::printf("Opened NPU device: %s (a=%s, c=%s)\n",
              npu.dev.name().c_str(),
              cacheable_a ? "cacheable" : "host_only",
              cacheable_c ? "cacheable" : "host_only");
  CheckKernelAccuracy(npu);
  BenchStandaloneAndPowerWall(npu);
  return 0;
}
