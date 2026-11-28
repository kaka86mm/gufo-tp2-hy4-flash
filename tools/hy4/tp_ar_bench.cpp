// Standalone TP2 exchange profile. Splits the queued exchange (stage, wait,
// add) for a range of partial sizes with GPU events, next to the same staging
// and add kernels on device memory, so transport time is separated from the
// GPU's access to the RDMA host windows. Run one rank per host:
//   tp_ar_bench --rank 0            (on the bootstrap host)
//   tp_ar_bench --rank 1            (the peer)
// Counts of 1M floats and up exchange as F16, as in the engine.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/verbs.hpp"

extern "C" int hy4_add_rows_f16_peer(float* dst, const void* peer,
                                     std::uint32_t count);

// The block sums a staged partial carries right after its payload.
std::uint32_t* SumsAfter(void* send, std::size_t bytes) {
  return reinterpret_cast<std::uint32_t*>(static_cast<std::uint8_t*>(send) +
                                          bytes);
}

using gufo::models::qwen38_flash_next::rocm::Communicator;
using gufo::models::qwen38_flash_next::rocm::CreateIbrverbsCommunicator;
using gufo::models::qwen38_flash_next::rocm::IbrverbsConfig;

namespace {

void Check(hipError_t status, const char* what) {
  if (status != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(status));
    std::exit(1);
  }
}

void CheckKernel(int ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "%s failed\n", what);
    std::exit(1);
  }
}

/// A rank's partial (`local`), a second buffer for the device-memory
/// reference (`staging`), and that reference's F16 copy and flags.
struct Buffers {
  float* local = nullptr;
  float* staging = nullptr;
  __half* half = nullptr;
  std::uint32_t* arrivals = nullptr;
  std::uint64_t* ready = nullptr;
  std::vector<float> host;

  void Allocate(std::uint32_t count) {
    const std::size_t bytes = static_cast<std::size_t>(count) * sizeof(float);
    Check(hipMalloc(&local, bytes), "malloc local");
    Check(hipMalloc(&staging, bytes), "malloc staging");
    // The half buffer ends with the staged partial's block sums.
    Check(hipMalloc(&half, bytes / 2 + 4096), "malloc half");
    Check(hipMalloc(&arrivals, sizeof(std::uint32_t)), "malloc arrivals");
    Check(hipMalloc(&ready, sizeof(std::uint64_t)), "malloc ready");
    Check(hipMemset(ready, 0, sizeof(std::uint64_t)), "clear ready");
    host.assign(count, 1.0F);
    Reset();
  }

  /// Both partials are 1, so every exchange must leave a sum of 2.
  void Reset() {
    const std::size_t bytes = host.size() * sizeof(float);
    Check(hipMemcpy(local, host.data(), bytes, hipMemcpyHostToDevice),
          "reset local");
    Check(hipMemcpy(staging, host.data(), bytes, hipMemcpyHostToDevice),
          "reset staging");
  }
};

}  // namespace

int main(int argc, char** argv) {
  std::uint32_t rank = 0;
  std::uint32_t port = 18650;
  std::string bootstrap = "192.168.110.228";
  std::string device = "usb4_rdma0";
  std::uint32_t iterations = 20;
  std::vector<std::uint32_t> counts;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--rank" && i + 1 < argc) rank = std::stoul(argv[++i]);
    else if (a == "--port" && i + 1 < argc) port = std::stoul(argv[++i]);
    else if (a == "--bootstrap" && i + 1 < argc) bootstrap = argv[++i];
    else if (a == "--device" && i + 1 < argc) device = argv[++i];
    else if (a == "--iterations" && i + 1 < argc)
      iterations = std::stoul(argv[++i]);
    else counts.push_back(std::stoul(a));
  }
  if (counts.empty()) counts = {1536, 65536, 1048576, 3145728, 6291456};
  constexpr std::uint32_t kWarmup = 3;
  if (iterations <= kWarmup) {
    std::fprintf(stderr, "--iterations must exceed %u\n", kWarmup);
    return 2;
  }

  std::string error;
  auto comm = CreateIbrverbsCommunicator(
      IbrverbsConfig{.rank = rank,
                     .world_size = 2,
                     .bootstrap_host = bootstrap,
                     .bootstrap_port = static_cast<std::uint16_t>(port),
                     .device_index = 0,
                     .rdma_device = device,
                     .rdma_port = 1,
                     .gid_index = std::nullopt},
      &error);
  if (!comm || !comm->BeginOperation(7, &error)) {
    std::fprintf(stderr, "communicator: %s\n", error.c_str());
    return 1;
  }

  hipEvent_t event[4] = {};
  for (auto& e : event) Check(hipEventCreate(&e), "event create");
  std::printf("rank %u: %s\n", rank, comm->Describe().c_str());
  std::printf("%10s %4s %9s  %8s %8s %8s %8s  %9s %8s\n", "count", "mode",
              "bytes", "stage", "wait", "add", "total", "dev-stage",
              "dev-add");
  for (const std::uint32_t count : counts) {
    Buffers buffers;
    buffers.Allocate(count);
    const bool f16 = count >= (1u << 20);
    const std::size_t bytes = static_cast<std::size_t>(count) *
                              (f16 ? sizeof(__half) : sizeof(float));
    std::vector<double> stage(iterations), wait(iterations), add(iterations);
    std::vector<double> dev_stage(iterations), dev_add(iterations);
    for (std::uint32_t i = 0; i < iterations; ++i) {
      const bool timed = i >= kWarmup;
      Communicator::QueuedPartial q;
      if (!comm->QueuePartial(bytes, &q, &error)) {
        std::fprintf(stderr, "queue: %s\n", error.c_str());
        return 1;
      }
      Check(hipMemsetAsync(q.arrivals, 0, sizeof(std::uint32_t), nullptr),
            "reset arrivals");
      if (timed) Check(hipEventRecord(event[0]), "event 0");
      if (f16) {
        CheckKernel(hy4_stage_partial_f16(buffers.local, q.send, count,
                                          SumsAfter(q.send, 2u * count),
                                          q.arrivals, q.ready, q.value),
                    "stage f16");
        if (timed) Check(hipEventRecord(event[1]), "event 1");
        hy4_wait_value(q.arrived, q.value, q.wait_ticks, q.timed_out);
        if (timed) Check(hipEventRecord(event[2]), "event 2");
        CheckKernel(hy4_add_rows_f16_peer(buffers.local, q.peer, count),
                    "add f16");
      } else {
        hy4_stage_partial(buffers.local, q.send, count,
                          SumsAfter(q.send, 4u * count), q.arrivals, q.ready,
                          q.value);
        if (timed) Check(hipEventRecord(event[1]), "event 1");
        hy4_wait_value(q.arrived, q.value, q.wait_ticks, q.timed_out);
        if (timed) Check(hipEventRecord(event[2]), "event 2");
        CheckKernel(hy4_add_rows(buffers.local, q.peer, count), "add");
      }
      if (timed) Check(hipEventRecord(event[3]), "event 3");
      Check(hipStreamSynchronize(nullptr), "sync");
      if (!comm->CheckQueued(&error)) {
        std::fprintf(stderr, "queued: %s\n", error.c_str());
        return 1;
      }
      float sum = 0.0F;
      Check(hipMemcpy(&sum, buffers.local + count / 2, sizeof(sum),
                      hipMemcpyDeviceToHost),
            "read sum");
      if (sum != 2.0F) {
        std::fprintf(stderr, "count %u iteration %u: sum %g\n", count, i, sum);
        return 1;
      }
      if (timed) {
        float ms[3] = {};
        for (int e = 0; e < 3; ++e) {
          Check(hipEventElapsedTime(&ms[e], event[e], event[e + 1]),
                "elapsed");
        }
        stage[i] = ms[0];
        wait[i] = ms[1];
        add[i] = ms[2];
        if (f16) {
          // The same kernels against device memory: no window, no exchange.
          Check(hipMemset(buffers.arrivals, 0, sizeof(std::uint32_t)),
                "reset dev arrivals");
          Check(hipEventRecord(event[0]), "ref event 0");
          CheckKernel(hy4_stage_partial_f16(buffers.local, buffers.half, count,
                                            SumsAfter(buffers.half, 2u * count),
                                            buffers.arrivals, buffers.ready,
                                            1),
                      "dev stage");
          Check(hipEventRecord(event[1]), "ref event 1");
          CheckKernel(
              hy4_add_rows_f16_peer(buffers.staging, buffers.half, count),
              "dev add");
          Check(hipEventRecord(event[2]), "ref event 2");
          Check(hipStreamSynchronize(nullptr), "ref sync");
          Check(hipEventElapsedTime(&ms[0], event[0], event[1]), "ref stage");
          Check(hipEventElapsedTime(&ms[1], event[1], event[2]), "ref add");
          dev_stage[i] = ms[0];
          dev_add[i] = ms[1];
        }
      }
      buffers.Reset();
    }
    const auto mean = [&kWarmup](const std::vector<double>& samples) {
      double sum = 0.0;
      for (std::size_t k = kWarmup; k < samples.size(); ++k) sum += samples[k];
      return sum / static_cast<double>(samples.size() - kWarmup);
    };
    std::printf("%10u %4s %9zu  %8.3f %8.3f %8.3f %8.3f  %9.3f %8.3f\n", count,
                f16 ? "f16" : "f32", bytes, mean(stage), mean(wait),
                mean(add), mean(stage) + mean(wait) + mean(add),
                mean(dev_stage), mean(dev_add));
    std::fflush(stdout);
  }
  for (auto& e : event) Check(hipEventDestroy(e), "event destroy");
  if (!comm->EndOperation(7, &error)) {
    std::fprintf(stderr, "end: %s\n", error.c_str());
    return 1;
  }
  return 0;
}
