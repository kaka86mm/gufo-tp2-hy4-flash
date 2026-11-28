// Checks that what one kernel wrote into device memory is still there after
// a kernel that polls a flag the way the exchange's wait kernel does: with
// system-scope acquire loads, which invalidate the caches on every poll.
//
//   l2_kept_test [mib] [rounds] [mode] [polls]
//
// Each round a producer kernel fills a buffer with values derived from the
// round and the index, and a verifier then counts the elements that are not
// what the producer wrote. In between, by mode: 0 a wait-like kernel polls a
// flag `polls` times; 1 a reader reads the whole buffer once before that;
// 2 the reader runs instead of the wait-like kernel; 3 nothing runs.
#include <cstdint>
#include <cstdlib>
#include <hip/hip_runtime.h>
#include <iostream>

namespace {

void Check(hipError_t result, const char* what) {
  if (result != hipSuccess) {
    std::cerr << what << ": " << hipGetErrorString(result) << "\n";
    std::exit(1);
  }
}

__device__ __forceinline__ float ValueAt(std::uint32_t round,
                                         std::uint64_t index) {
  return static_cast<float>((round * 7919u + static_cast<std::uint32_t>(index)) %
                            997u) *
         0.25f;
}

__global__ void ProduceKernel(float* out, std::uint64_t count,
                              std::uint32_t round) {
  const std::uint64_t i =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) out[i] = ValueAt(round, i);
}

// Reads the whole buffer once, and only looks at it.
__global__ void ReadKernel(const float* in, std::uint64_t count,
                           float* largest) {
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  float best = 0.0f;
  for (std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                         threadIdx.x;
       i < count; i += stride) {
    best = in[i] > best ? in[i] : best;
  }
  if (best > *largest) *largest = best;
}

// Polls a flag with system-scope acquire loads, as the wait kernel does.
__global__ void PollKernel(const unsigned long long* flag,
                           unsigned long long value, int polls) {
  for (int poll = 0; poll < polls; ++poll) {
    if (__hip_atomic_load(flag, __ATOMIC_ACQUIRE,
                          __HIP_MEMORY_SCOPE_SYSTEM) >= value) {
      return;
    }
    __builtin_amdgcn_s_sleep(1);
  }
}

__global__ void VerifyKernel(const float* in, std::uint64_t count,
                             std::uint32_t round, unsigned int* differing,
                             unsigned long long* first) {
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                         threadIdx.x;
       i < count; i += stride) {
    if (in[i] != ValueAt(round, i)) {
      atomicAdd(differing, 1U);
      atomicMin(first, i);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  const double mib = argc > 1 ? std::atof(argv[1]) : 503.0;
  const int rounds = argc > 2 ? std::atoi(argv[2]) : 20;
  const int mode = argc > 3 ? std::atoi(argv[3]) : 0;
  const int polls = argc > 4 ? std::atoi(argv[4]) : 3000;
  const std::uint64_t count =
      static_cast<std::uint64_t>(mib * 1048576.0 / sizeof(float));
  float* buffer = nullptr;
  unsigned long long* flag = nullptr;
  unsigned int* differing = nullptr;
  unsigned long long* first = nullptr;
  float* largest = nullptr;
  Check(hipMalloc(&buffer, count * sizeof(float)), "buffer");
  Check(hipMalloc(&flag, sizeof(*flag)), "flag");
  Check(hipMemset(flag, 0, sizeof(*flag)), "flag clear");
  Check(hipMalloc(&differing, sizeof(*differing)), "differing");
  Check(hipMalloc(&first, sizeof(*first)), "first");
  Check(hipMalloc(&largest, sizeof(*largest)), "largest");
  const unsigned blocks = 2048;
  int failed = 0;
  for (int round = 0; round < rounds; ++round) {
    Check(hipMemset(differing, 0, sizeof(*differing)), "clear differing");
    Check(hipMemset(first, 0xff, sizeof(*first)), "arm first");
    ProduceKernel<<<(count + 255) / 256, 256>>>(buffer, count, round);
    if (mode == 1 || mode == 2) {
      ReadKernel<<<blocks, 256>>>(buffer, count, largest);
    }
    if (mode == 0 || mode == 1) {
      PollKernel<<<1, 1>>>(flag, ~0ull, polls);
    }
    VerifyKernel<<<blocks, 256>>>(buffer, count, round, differing, first);
    unsigned int got = 0;
    unsigned long long at = 0;
    Check(hipMemcpy(&got, differing, sizeof(got), hipMemcpyDeviceToHost),
          "differing");
    Check(hipMemcpy(&at, first, sizeof(at), hipMemcpyDeviceToHost), "first");
    if (got != 0) {
      ++failed;
      std::cout << "round " << round << " mode " << mode << ": " << got
                << " elements differ, first at " << at << "\n";
    }
  }
  std::cout << "mib " << mib << " rounds " << rounds << " mode " << mode
            << " polls " << polls << ": " << failed
            << " rounds with differences\n";
  return failed == 0 ? 0 : 1;
}
