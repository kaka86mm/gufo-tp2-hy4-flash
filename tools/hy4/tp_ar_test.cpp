#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/verbs.hpp"

using gufo::models::qwen38_flash_next::rocm::Communicator;
using gufo::models::qwen38_flash_next::rocm::CreateIbrverbsCommunicator;
using gufo::models::qwen38_flash_next::rocm::IbrverbsConfig;

static void Check(hipError_t status, const char* what) {
  if (status != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(status));
    std::exit(1);
  }
}

int main(int argc, char** argv) {
  std::uint32_t rank = 0;
  std::uint32_t port = 18650;
  std::string bootstrap = "192.168.110.228";
  std::string device = "usb4_rdma0";
  std::uint32_t iterations = 20;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--rank" && i + 1 < argc) rank = std::stoul(argv[++i]);
    else if (a == "--port" && i + 1 < argc) port = std::stoul(argv[++i]);
    else if (a == "--bootstrap" && i + 1 < argc) bootstrap = argv[++i];
    else if (a == "--device" && i + 1 < argc) device = argv[++i];
    else if (a == "--iterations" && i + 1 < argc)
      iterations = std::stoul(argv[++i]);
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
  if (!comm) {
    std::fprintf(stderr, "communicator: %s\n", error.c_str());
    return 1;
  }
  if (!comm->BeginOperation(7, &error)) {
    std::fprintf(stderr, "begin: %s\n", error.c_str());
    return 1;
  }
  constexpr std::uint32_t kCount = 1536;
  float* local = nullptr;
  float* sum = nullptr;
  Check(hipMalloc(&local, kCount * sizeof(float)), "malloc local");
  Check(hipMalloc(&sum, kCount * sizeof(float)), "malloc sum");
  std::vector<float> host(kCount, static_cast<float>(rank + 1));
  Check(hipMemcpy(local, host.data(), host.size() * sizeof(float),
                  hipMemcpyHostToDevice), "copy local");
  Check(hipMemcpy(sum, host.data(), host.size() * sizeof(float),
                  hipMemcpyHostToDevice), "copy sum");

  const auto start = std::chrono::steady_clock::now();
  for (std::uint32_t i = 0; i < iterations; ++i) {
    Communicator::QueuedPartial q;
    if (!comm->QueuePartial(kCount * sizeof(float), &q, &error)) {
      std::fprintf(stderr, "queue: %s\n", error.c_str());
      return 1;
    }
    Check(hipMemsetAsync(q.arrivals, 0, sizeof(std::uint32_t), nullptr),
          "reset arrivals");
    hy4_stage_partial(local, q.send, kCount,
                      reinterpret_cast<std::uint32_t*>(
                          static_cast<std::uint8_t*>(q.send) +
                          kCount * sizeof(float)),
                      q.arrivals, q.ready, q.value);
    hy4_wait_value(q.arrived, q.value, q.wait_ticks, q.timed_out);
    hy4_add_rows(sum, q.peer, kCount);
    Check(hipStreamSynchronize(nullptr), "sync");
    if (!comm->CheckQueued(&error)) {
      std::fprintf(stderr, "queued: %s\n", error.c_str());
      return 1;
    }
    std::vector<float> got(kCount);
    Check(hipMemcpy(got.data(), sum, got.size() * sizeof(float),
                    hipMemcpyDeviceToHost), "copy back");
    if (got[0] != 3.0F || got[kCount - 1] != 3.0F) {
      std::fprintf(stderr, "iteration %u wrong value %f\n", i, got[0]);
      return 1;
    }
    Check(hipMemcpy(sum, host.data(), host.size() * sizeof(float),
                    hipMemcpyHostToDevice), "reset sum");
  }
  const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - start)
                        .count();
  std::printf("rank %u device exchange avg %.3f ms (%u iterations)\n", rank,
              ms / iterations, iterations);
  if (!comm->EndOperation(7, &error)) {
    std::fprintf(stderr, "end: %s\n", error.c_str());
    return 1;
  }
  return 0;
}
