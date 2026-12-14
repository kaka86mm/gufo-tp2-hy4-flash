// Two-process protocol test for the single-host HIP IPC / POSIX SHM
// communicator. Built with -DHY4_IPC_TEST_HOST_ONLY=1 it needs no GPU and no
// libibverbs: the test plays the role of the GPU (stage the partial, publish
// `ready`, spin on `arrived`, read `peer`) exactly as the device side of the
// Communicator contract does.
//
// Both ranks run the same sequence of collectives; the parent process is rank
// 0 and a fork()ed child is rank 1. Every exchange is verified bit-exactly
// against local[i] + peer[i] computed from the deterministic fill below.
//
// Three phases pin down the review fixes:
//  - `sliced-pipeline` runs 24 slices in the engine's depth-2 order (stage k,
//    then wait for and add k - 2), cycling all three slots, and checks the
//    payload and the checksum trailer of every slice;
//  - `max-partial` exchanges exactly MaxPartialBytes() with the stage
//    kernel's trailer written at `send + bytes`, so the slot stride must carry
//    payload plus trailer;
//  - `stale-recovery` leaves a crashed run's segment behind, starts rank 1
//    first, and verifies it rejects the stale creator and joins the fresh
//    segment rank 0 then creates.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include "src/models/hy4_flash/distributed/ipc_comm.hpp"

namespace {

using Clock = std::chrono::steady_clock;
using gufo::models::hy4_flash::distributed::CreateIpcCommunicator;
using gufo::models::hy4_flash::distributed::IpcConfig;
using gufo::models::qwen38_flash_next::rocm::Communicator;

/// The deterministic partial both ranks exchange: small integers plus a half,
/// so float sums are exact and a mismatch is a byte mismatch.
float Value(std::uint32_t rank, std::size_t index) {
  return static_cast<float>(rank * 100000u + static_cast<std::uint32_t>(
                                                  index % 1000u)) +
         0.5f;
}

std::size_t ExchangeSizes(std::size_t round) {
  switch (round % 4) {
    case 0:
      return 16;  // 4 floats: the smallest partial
    case 1:
      return 4 * 1024;
    case 2:
      return 64 * 1024;
    default:
      return 512 * 1024;
  }
}

struct TestContext {
  std::uint32_t rank{0};
  int failures{0};
  std::string phase;

  void Check(bool ok, const std::string& what) {
    if (!ok) {
      ++failures;
      std::fprintf(stderr, "[ipc-test rank %u %s] FAIL: %s\n", rank,
                   phase.c_str(), what.c_str());
    }
  }
};

const char* ShmName(const std::string& describe) {
  static std::string scratch;
  scratch.clear();
  const std::string token = " shm=";
  const std::size_t at = describe.find(token);
  if (at == std::string::npos) {
    return nullptr;
  }
  std::size_t end = describe.find(' ', at + token.size());
  if (end == std::string::npos) {
    end = describe.size();
  }
  scratch = describe.substr(at + token.size(), end - (at + token.size()));
  return scratch.c_str();
}

/// Validates an exchange result against the expected sums.
void VerifyExchange(TestContext& test, const float* peer, std::size_t bytes,
                    std::size_t round, const std::string& what) {
  if (peer == nullptr) {
    test.Check(false, what + ": no peer partial");
    return;
  }
  const std::size_t count = bytes / sizeof(float);
  std::size_t mismatches = 0;
  float first_local = 0.0f;
  float first_peer = 0.0f;
  float first_expected = 0.0f;
  for (std::size_t index = 0; index < count; ++index) {
    const float local = Value(test.rank, index + round * 7);
    const float remote = Value(1 - test.rank, index + round * 7);
    const float expected = Value(0, index + round * 7) +
                           Value(1, index + round * 7);
    if (local + peer[index] != expected || remote != peer[index]) {
      if (mismatches == 0) {
        first_local = local;
        first_peer = peer[index];
        first_expected = expected;
      }
      ++mismatches;
    }
  }
  if (mismatches != 0) {
    test.Check(false, what + ": " + std::to_string(mismatches) + " of " +
                          std::to_string(count) +
                          " sums differ (local=" + std::to_string(first_local) +
                          " peer=" + std::to_string(first_peer) +
                          " expected=" + std::to_string(first_expected) + ")");
  }
}

/// Fills `buffer` with this rank's partial of `round`.
void FillPartial(std::uint32_t rank, std::size_t bytes, std::size_t round,
                 std::vector<float>* buffer) {
  const std::size_t count = bytes / sizeof(float);
  for (std::size_t index = 0; index < count; ++index) {
    (*buffer)[index] = Value(rank, index + round * 7);
  }
}

// The staging side of the contract. `hy4_stage_partial` writes one wrapping sum
// of every 8 KiB block's 32-bit words to the 4 bytes right after the payload,
// exactly where the receiver's gate looks for them, so the communicator must
// carry that trailer along with the partial.
constexpr std::size_t kSumBlockBytes = 8192;

std::size_t SumTrailerBytes(std::size_t payload_bytes) {
  if (payload_bytes == 0) {
    return 0;
  }
  return ((payload_bytes + kSumBlockBytes - 1) / kSumBlockBytes) *
         sizeof(std::uint32_t);
}

/// Mixes the exchange and the block into a mask, so a window still holding an
/// earlier exchange's sums cannot vouch for itself (as the stage kernel does).
std::uint32_t SumMask(std::uint64_t value, std::size_t block) {
  std::uint64_t x =
      value * 0x9E3779B97F4A7C15ull + static_cast<std::uint64_t>(block);
  x ^= x >> 29;
  x *= 0xBF58476D1CE4E5B9ull;
  return static_cast<std::uint32_t>(x ^ (x >> 32));
}

/// The trailer word `block` of `round`'s partial of `rank`.
std::uint32_t TrailerWord(std::uint32_t rank, std::size_t bytes,
                          std::size_t round, std::size_t block) {
  const std::size_t count = bytes / sizeof(float);
  const std::size_t per_block = kSumBlockBytes / sizeof(float);
  const std::size_t first = block * per_block;
  const std::size_t last = std::min(count, first + per_block);
  std::uint32_t sum = 0;
  for (std::size_t index = first; index < last; ++index) {
    const float value = Value(rank, index + round * 7);
    std::uint32_t word = 0;
    std::memcpy(&word, &value, sizeof(word));
    sum += word;
  }
  return sum ^ SumMask(round, block);
}

/// Writes the trailer this rank's stage would leave after `bytes` of payload.
void WriteTrailer(std::uint32_t rank, float* send, std::size_t bytes,
                  std::size_t round) {
  auto* words = reinterpret_cast<std::uint32_t*>(
      reinterpret_cast<std::uint8_t*>(send) + bytes);
  const std::size_t blocks = SumTrailerBytes(bytes) / sizeof(std::uint32_t);
  for (std::size_t block = 0; block < blocks; ++block) {
    words[block] = TrailerWord(rank, bytes, round, block);
  }
}

/// Validates the checksum trailer that must follow the peer's partial.
void VerifyTrailer(TestContext& test, const float* peer, std::size_t bytes,
                   std::size_t round, const std::string& what) {
  if (peer == nullptr) {
    return;
  }
  const auto* words = reinterpret_cast<const std::uint32_t*>(
      reinterpret_cast<const std::uint8_t*>(peer) + bytes);
  const std::size_t blocks = SumTrailerBytes(bytes) / sizeof(std::uint32_t);
  if (blocks == 0) {
    test.Check(false, what + ": a gated partial carries no checksum words");
    return;
  }
  for (std::size_t block = 0; block < blocks; ++block) {
    const std::uint32_t expected =
        TrailerWord(1 - test.rank, bytes, round, block);
    if (words[block] != expected) {
      test.Check(false, what + ": checksum trailer word " +
                            std::to_string(block) + " of " +
                            std::to_string(blocks) + " is " +
                            std::to_string(words[block]) + ", expected " +
                            std::to_string(expected));
      return;
    }
  }
}

// ---------------------------------------------------------------------------
// Phases
// ---------------------------------------------------------------------------

/// 64 blocking exchanges across four sizes, alternating the two slots.
void RunBlockingExchanges(TestContext& test, Communicator* comm,
                          std::size_t rounds) {
  test.phase = "blocking";
  const std::size_t capacity = 512 * 1024;
  std::vector<float> buffer(capacity / sizeof(float), 0.0f);
  for (std::size_t round = 0; round < rounds; ++round) {
    const std::size_t bytes = ExchangeSizes(round);
    FillPartial(test.rank, bytes, round, &buffer);
    std::string error;
    const float* peer =
        comm->ExchangePartial(buffer.data(), bytes, nullptr, &error);
    VerifyExchange(test, peer, bytes, round,
                   "blocking round " + std::to_string(round) + " (" +
                       std::to_string(bytes) + " bytes)");
    if (peer == nullptr) {
      test.Check(false, "blocking round " + std::to_string(round) +
                            " failed: " + error);
      return;
    }
  }
}

/// Overlapped StartPartial/FinishPartial pairs at depth 1 and depth 2.
void RunOverlappedExchanges(TestContext& test, Communicator* comm,
                            std::size_t rounds) {
  test.phase = "overlapped";
  const std::size_t capacity = 512 * 1024;
  std::vector<std::vector<float>> buffers(
      2, std::vector<float>(capacity / sizeof(float), 0.0f));
  const std::size_t pair_sizes[2] = {64 * 1024, 512 * 1024};
  for (std::size_t round = 0; round < rounds; ++round) {
    const std::size_t size = pair_sizes[round % 2];
    const std::size_t depth = (round % 4 < 2) ? 1 : 2;
    if (depth == 1) {
      FillPartial(test.rank, size, round, &buffers[0]);
      std::string error;
      if (!comm->StartPartial(buffers[0].data(), size, nullptr, &error)) {
        test.Check(false, "overlapped start round " + std::to_string(round) +
                              " failed: " + error);
        return;
      }
      const float* peer = comm->FinishPartial(size, &error);
      VerifyExchange(test, peer, size, round,
                     "overlapped depth1 round " + std::to_string(round));
      if (peer == nullptr) {
        test.Check(false, "overlapped finish round " + std::to_string(round) +
                              " failed: " + error);
        return;
      }
      continue;
    }
    // Depth 2: two exchanges in flight, finished in order.
    for (std::size_t index = 0; index < 2; ++index) {
      FillPartial(test.rank, size, round + index, &buffers[index]);
      std::string error;
      if (!comm->StartPartial(buffers[index].data(), size, nullptr, &error)) {
        test.Check(false, "overlapped start depth2 round " +
                              std::to_string(round) + " failed: " + error);
        return;
      }
    }
    for (std::size_t index = 0; index < 2; ++index) {
      std::string error;
      const float* peer = comm->FinishPartial(size, &error);
      VerifyExchange(test, peer, size, round + index,
                     "overlapped depth2 round " + std::to_string(round) + "/" +
                         std::to_string(index));
      if (peer == nullptr) {
        test.Check(false, "overlapped depth2 finish round " +
                              std::to_string(round) + " failed: " + error);
        return;
      }
    }
  }
}

/// 16 queued exchanges, staged and completed the way the GPU does it.
void RunQueuedExchanges(TestContext& test, Communicator* comm,
                        std::size_t rounds) {
  test.phase = "queued";
  const std::size_t capacity = 256 * 1024;
  std::vector<float> buffer(capacity / sizeof(float), 0.0f);
  for (std::size_t round = 0; round < rounds; ++round) {
    const std::size_t bytes = (round % 2 == 0) ? 64 * 1024 : 256 * 1024;
    std::string error;
    Communicator::QueuedPartial partial;
    if (!comm->QueuePartial(bytes, &partial, &error)) {
      test.Check(false, "queued round " + std::to_string(round) +
                            " could not queue: " + error);
      return;
    }
    if (partial.send == nullptr || partial.peer == nullptr ||
        partial.ready == nullptr || partial.arrived == nullptr ||
        partial.arrivals == nullptr || partial.timed_out == nullptr ||
        partial.wait_ticks == 0 || partial.value == 0) {
      test.Check(false, "queued round " + std::to_string(round) +
                            " has an incomplete partial");
      return;
    }
    FillPartial(test.rank, bytes, round, &buffer);
    std::memcpy(partial.send, buffer.data(), bytes);
    // The GPU's StagePartial: publish the value after the copy, visibly.
    std::atomic_ref<std::uint64_t>(*partial.ready)
        .store(partial.value, std::memory_order_release);
    // `arrived` is a read-only pointer in the Communicator contract: the GPU
    // spins on it, the host only polls it here.
    auto& arrived = const_cast<std::uint64_t&>(*partial.arrived);
    const auto deadline = Clock::now() + std::chrono::seconds(20);
    while (std::atomic_ref<std::uint64_t>(arrived).load(
               std::memory_order_acquire) != partial.value) {
      if (std::atomic_ref<std::uint64_t>(arrived).load(
              std::memory_order_acquire) ==
          std::numeric_limits<std::uint64_t>::max()) {
        test.Check(false, "queued round " + std::to_string(round) +
                              " was released as failed");
        break;
      }
      if (Clock::now() >= deadline) {
        test.Check(false, "queued round " + std::to_string(round) +
                              " timed out waiting for the peer partial");
        break;
      }
      std::this_thread::yield();
    }
    VerifyExchange(test, partial.peer, bytes, round,
                   "queued round " + std::to_string(round));
  }
  std::string error;
  test.Check(comm->CheckQueued(&error),
             "CheckQueued after " + std::to_string(rounds) +
                 " queued exchanges: " + error);
}

/// Two queued exchanges in flight at once: both slots are occupied before
/// either arrival is consumed, which is the reuse pattern the engine's decode
/// loop produces.
void RunQueuedPipeline(TestContext& test, Communicator* comm,
                        std::size_t pairs) {
  test.phase = "queued-pipeline";
  const std::size_t bytes = 128 * 1024;
  std::vector<float> buffer(bytes / sizeof(float), 0.0f);
  for (std::size_t pair = 0; pair < pairs; ++pair) {
    Communicator::QueuedPartial partials[2];
    const std::size_t rounds[2] = {100 + pair * 2, 100 + pair * 2 + 1};
    for (std::size_t index = 0; index < 2; ++index) {
      std::string error;
      if (!comm->QueuePartial(bytes, &partials[index], &error)) {
        test.Check(false, "queued pipeline pair " + std::to_string(pair) +
                              " could not queue: " + error);
        return;
      }
      FillPartial(test.rank, bytes, rounds[index], &buffer);
      std::memcpy(partials[index].send, buffer.data(), bytes);
      std::atomic_ref<std::uint64_t>(*partials[index].ready)
          .store(partials[index].value, std::memory_order_release);
    }
    for (std::size_t index = 0; index < 2; ++index) {
      auto& arrived = const_cast<std::uint64_t&>(*partials[index].arrived);
      const auto deadline = Clock::now() + std::chrono::seconds(20);
      while (std::atomic_ref<std::uint64_t>(arrived).load(
                 std::memory_order_acquire) != partials[index].value) {
        if (std::atomic_ref<std::uint64_t>(arrived).load(
                std::memory_order_acquire) ==
            std::numeric_limits<std::uint64_t>::max()) {
          test.Check(false, "queued pipeline pair " + std::to_string(pair) +
                                " was released as failed");
          break;
        }
        if (Clock::now() >= deadline) {
          test.Check(false, "queued pipeline pair " + std::to_string(pair) +
                                " timed out");
          break;
        }
        std::this_thread::yield();
      }
      VerifyExchange(test, partials[index].peer, bytes, rounds[index],
                     "queued pipeline pair " + std::to_string(pair) + "/" +
                         std::to_string(index));
    }
  }
  std::string error;
  test.Check(comm->CheckQueued(&error),
             "CheckQueued after the queued pipeline: " + error);
}

/// Simulates a full 64-layer Hy4-Flash decode step: all 128 QueuePartial
/// exchanges are queued onto the communicator up-front, and then the simulated
/// GPU stream executes StagePartial -> WaitValue -> Add sequentially in order.
void RunQueuedDecodeBurst(TestContext& test, Communicator* comm,
                          std::size_t count) {
  test.phase = "queued-decode-128";
  const std::size_t bytes = 16 * 1024;
  std::vector<Communicator::QueuedPartial> partials(count);
  for (std::size_t i = 0; i < count; ++i) {
    std::string error;
    if (!comm->QueuePartial(bytes, &partials[i], &error)) {
      test.Check(false, "queued decode burst op " + std::to_string(i) +
                            " failed to queue: " + error);
      return;
    }
  }
  std::vector<float> buffer(bytes / sizeof(float), 0.0f);
  for (std::size_t i = 0; i < count; ++i) {
    const std::size_t round = 500 + i;
    FillPartial(test.rank, bytes, round, &buffer);
    std::memcpy(partials[i].send, buffer.data(), bytes);
    std::atomic_ref<std::uint64_t>(*partials[i].ready)
        .store(partials[i].value, std::memory_order_release);
    auto& arrived = const_cast<std::uint64_t&>(*partials[i].arrived);
    const auto deadline = Clock::now() + std::chrono::seconds(20);
    while (std::atomic_ref<std::uint64_t>(arrived).load(
               std::memory_order_acquire) < partials[i].value) {
      if (Clock::now() >= deadline) {
        test.Check(false, "queued decode burst op " + std::to_string(i) +
                              " timed out");
        return;
      }
      std::this_thread::yield();
    }
    if (std::atomic_ref<std::uint64_t>(arrived).load(
            std::memory_order_acquire) ==
        std::numeric_limits<std::uint64_t>::max()) {
      test.Check(false, "queued decode burst op " + std::to_string(i) +
                            " failed");
      return;
    }
    VerifyExchange(test, partials[i].peer, bytes, round,
                   "queued decode burst op " + std::to_string(i));
  }
  std::string error;
  test.Check(comm->CheckQueued(&error),
             "CheckQueued after 128-op decode burst: " + error);
}

/// The depth-2 slicing the engine's `ProjectOutSliced` runs (`engine.cpp`
/// 1513-1522): stage slice k, and once two slices are in flight wait for and
/// add slice k - 2, whose peer partial the GPU still holds while slice k + 1 is
/// staged. 24 slices cycle all three slots eight times, so an exchange keeps
/// its receive slot until the one two operations later has landed.
void RunSlicedPipeline(TestContext& test, Communicator* comm,
                       std::size_t slices) {
  test.phase = "sliced-pipeline";
  // Hy4-Flash's hidden size, four rows per slice: 48 KiB per exchange, i.e.
  // six 8 KiB checksum blocks.
  const std::size_t hidden = 3072;
  const std::size_t bytes = 4 * hidden * sizeof(float);
  std::vector<float> buffer(bytes / sizeof(float), 0.0f);
  std::vector<Communicator::QueuedPartial> queued(slices);
  std::vector<std::size_t> rounds(slices, 0);

  auto stage = [&](std::size_t slice) {
    std::string error;
    if (!comm->QueuePartial(bytes, &queued[slice], &error)) {
      test.Check(false, "sliced pipeline slice " + std::to_string(slice) +
                            " could not queue: " + error);
      return false;
    }
    rounds[slice] = 700 + slice;
    FillPartial(test.rank, bytes, rounds[slice], &buffer);
    std::memcpy(queued[slice].send, buffer.data(), bytes);
    WriteTrailer(test.rank, queued[slice].send, bytes, rounds[slice]);
    std::atomic_ref<std::uint64_t>(*queued[slice].ready)
        .store(queued[slice].value, std::memory_order_release);
    return true;
  };

  auto finish = [&](std::size_t slice) {
    auto& arrived = const_cast<std::uint64_t&>(*queued[slice].arrived);
    const auto deadline = Clock::now() + std::chrono::seconds(20);
    while (std::atomic_ref<std::uint64_t>(arrived).load(
               std::memory_order_acquire) != queued[slice].value) {
      if (std::atomic_ref<std::uint64_t>(arrived).load(
              std::memory_order_acquire) ==
          std::numeric_limits<std::uint64_t>::max()) {
        test.Check(false, "sliced pipeline slice " + std::to_string(slice) +
                              " was released as failed");
        return false;
      }
      if (Clock::now() >= deadline) {
        test.Check(false, "sliced pipeline slice " + std::to_string(slice) +
                              " timed out");
        return false;
      }
      std::this_thread::yield();
    }
    const std::string what = "sliced pipeline slice " + std::to_string(slice) +
                             " (slot-reuse cycle " + std::to_string(slice / 3) +
                             ")";
    VerifyExchange(test, queued[slice].peer, bytes, rounds[slice], what);
    VerifyTrailer(test, queued[slice].peer, bytes, rounds[slice], what);
    return true;
  };

  for (std::size_t slice = 0; slice < slices; ++slice) {
    if (!stage(slice)) {
      return;
    }
    if (slice >= 2 && !finish(slice - 2)) {
      return;
    }
  }
  for (std::size_t slice = slices > 2 ? slices - 2 : 0; slice < slices;
       ++slice) {
    if (!finish(slice)) {
      return;
    }
  }
  std::string error;
  test.Check(comm->CheckQueued(&error),
             "CheckQueued after the sliced pipeline: " + error);
}

/// Exactly MaxPartialBytes() of payload plus the trailer the stage kernel
/// writes right after it: the largest exchange must fit its slot without
/// corrupting the next one.
void RunMaxPartialBoundary(TestContext& test, Communicator* comm) {
  test.phase = "max-partial";
  const std::size_t bytes = comm->MaxPartialBytes();
  test.Check(bytes >= 64 * 1024, "MaxPartialBytes() covers a gated partial");
  if (bytes == 0 || bytes > (1u << 26)) {
    test.Check(false, "MaxPartialBytes() is not a usable payload size");
    return;
  }
  const std::size_t round = 900;
  std::vector<float> buffer(bytes / sizeof(float), 0.0f);
  std::string error;
  Communicator::QueuedPartial partial;
  if (!comm->QueuePartial(bytes, &partial, &error)) {
    test.Check(false, "max-partial could not queue: " + error);
    return;
  }
  FillPartial(test.rank, bytes, round, &buffer);
  std::memcpy(partial.send, buffer.data(), bytes);
  WriteTrailer(test.rank, partial.send, bytes, round);
  std::atomic_ref<std::uint64_t>(*partial.ready)
      .store(partial.value, std::memory_order_release);
  auto& arrived = const_cast<std::uint64_t&>(*partial.arrived);
  const auto deadline = Clock::now() + std::chrono::seconds(30);
  while (std::atomic_ref<std::uint64_t>(arrived).load(
             std::memory_order_acquire) != partial.value) {
    if (std::atomic_ref<std::uint64_t>(arrived).load(
            std::memory_order_acquire) ==
        std::numeric_limits<std::uint64_t>::max()) {
      test.Check(false, "max-partial was released as failed");
      return;
    }
    if (Clock::now() >= deadline) {
      test.Check(false, "max-partial timed out");
      return;
    }
    std::this_thread::yield();
  }
  VerifyExchange(test, partial.peer, bytes, round,
                 "max-partial (" + std::to_string(bytes) + " bytes)");
  VerifyTrailer(test, partial.peer, bytes, round,
                "max-partial (" + std::to_string(bytes) + " byte trailer)");
  test.Check(comm->CheckQueued(&error),
             "CheckQueued after the max-partial exchange: " + error);
}

/// Scope handling that must not poison the communicator.
void RunScopeChecks(TestContext& test, Communicator* comm) {
  test.phase = "scope";
  std::string error;
  test.Check(comm->BeginOperation(7, &error),
             "BeginOperation(7): " + error);
  error.clear();
  test.Check(!comm->BeginOperation(7, &error),
             "a second BeginOperation must be rejected");
  test.Check(!error.empty(), "the rejected BeginOperation must explain itself");
  error.clear();
  test.Check(comm->EndOperation(7, &error), "EndOperation(7): " + error);
  error.clear();
  test.Check(!comm->EndOperation(7, &error),
             "EndOperation without a bound scope must be rejected");
}

/// Scope and size mismatches, which must fail loudly instead of hanging or
/// quietly corrupting the peer. These poison the communicator.
void RunScopeMismatch(TestContext& test, Communicator* comm) {
  test.phase = "scope-mismatch";
  const std::uint64_t scope = test.rank == 0 ? 100 : 200;
  std::string error;
  test.Check(comm->BeginOperation(scope, &error),
             "BeginOperation for the scope mismatch: " + error);
  std::vector<float> buffer(1024, 1.0f);
  error.clear();
  const float* peer =
      comm->ExchangePartial(buffer.data(), buffer.size() * sizeof(float),
                            nullptr, &error);
  test.Check(peer == nullptr,
             "a scope mismatch must not return a peer partial");
  test.Check(!error.empty(), "a scope mismatch must report an error");
  test.Check(error.find("scope") != std::string::npos,
             "the scope mismatch error names the scope: " + error);
}

void RunSizeMismatch(TestContext& test, Communicator* comm) {
  test.phase = "size-mismatch";
  std::string error;
  test.Check(comm->BeginOperation(11, &error),
             "BeginOperation for the size mismatch: " + error);
  std::vector<float> buffer(2048, 2.0f);
  const std::size_t bytes =
      (test.rank == 0 ? 4096 : 8192);
  error.clear();
  const float* peer = comm->ExchangePartial(buffer.data(), bytes, nullptr,
                                            &error);
  test.Check(peer == nullptr,
             "a size mismatch must not return a peer partial");
  test.Check(!error.empty(), "a size mismatch must report an error");
  test.Check(error.find("size") != std::string::npos,
             "the size mismatch error names the size: " + error);
}

/// Exchanges outside a bound operation, which poison the communicator.
void RunUnboundExchanges(TestContext& test, Communicator* comm) {
  test.phase = "unbound";
  std::vector<float> buffer(64, 3.0f);
  std::string error;
  test.Check(!comm->ExchangePartial(buffer.data(), buffer.size() * sizeof(float),
                                    nullptr, &error),
             "ExchangePartial outside an operation must be rejected");
  test.Check(!error.empty(), "the rejected exchange must explain itself");
  error.clear();
  test.Check(!comm->StartPartial(buffer.data(), buffer.size() * sizeof(float),
                                 nullptr, &error),
             "StartPartial outside an operation must be rejected");
  error.clear();
  test.Check(!comm->QueuePartial(64 * sizeof(float), nullptr, &error),
             "QueuePartial outside an operation must be rejected");
  error.clear();
  test.Check(!comm->CheckQueued(&error),
             "CheckQueued on a poisoned communicator must be false");
}

/// Runs every phase on this rank. Returns the number of failures.
int RunRank(std::uint32_t rank, const std::string& base_channel) {
  TestContext test{.rank = rank, .phase = "create"};
  std::vector<std::string> shm_names;

  {
    IpcConfig config;
    config.rank = rank;
    config.world_size = 2;
    config.device_index = static_cast<int>(rank);
    config.channel_name = base_channel + "_a";
    config.force_shm_staging = true;
    config.timeout_ms = 20000;
    std::string error;
    auto comm = CreateIpcCommunicator(config, &error);
    test.Check(comm != nullptr, "CreateIpcCommunicator phase a: " + error);
    if (comm == nullptr) {
      return test.failures;
    }
    const std::string describe = comm->Describe();
    test.phase = "create";
    test.Check(describe.find("ipc_shm") != std::string::npos,
               "Describe reports the staging transport: " + describe);
    test.Check(describe.find("max_bytes=") != std::string::npos,
               "Describe reports the payload limit: " + describe);
    test.Check(comm->rank() == rank, "rank()");
    test.Check(comm->world_size() == 2, "world_size()");
    test.Check(comm->device_index() == static_cast<int>(rank),
               "device_index()");
    test.Check(comm->MaxPartialBytes() >= 512 * 1024,
               "MaxPartialBytes() covers the largest test partial");
    if (const char* name = ShmName(describe)) {
      shm_names.push_back(name);
    } else {
      test.Check(false, "Describe does not resolve the POSIX shm name");
    }

    RunScopeChecks(test, comm.get());
    error.clear();
    test.Check(comm->BeginOperation(4242, &error),
               "BeginOperation(4242): " + error);
    RunBlockingExchanges(test, comm.get(), 64);
    RunOverlappedExchanges(test, comm.get(), 32);
    RunQueuedExchanges(test, comm.get(), 16);
    RunQueuedPipeline(test, comm.get(), 4);
    RunQueuedDecodeBurst(test, comm.get(), 128);
    RunSlicedPipeline(test, comm.get(), 24);
    RunMaxPartialBoundary(test, comm.get());
    error.clear();
    test.Check(comm->EndOperation(4242, &error),
               "EndOperation(4242): " + error);
    RunUnboundExchanges(test, comm.get());
    comm.reset();
  }

  {
    IpcConfig config;
    config.rank = rank;
    config.world_size = 2;
    config.device_index = static_cast<int>(rank);
    config.channel_name = base_channel + "_b";
    config.force_shm_staging = true;
    config.timeout_ms = 20000;
    std::string error;
    auto comm = CreateIpcCommunicator(config, &error);
    test.Check(comm != nullptr, "CreateIpcCommunicator phase b: " + error);
    if (comm != nullptr) {
      RunScopeMismatch(test, comm.get());
      comm.reset();
    }
  }

  {
    IpcConfig config;
    config.rank = rank;
    config.world_size = 2;
    config.device_index = static_cast<int>(rank);
    config.channel_name = base_channel + "_c";
    config.force_shm_staging = true;
    config.timeout_ms = 20000;
    std::string error;
    auto comm = CreateIpcCommunicator(config, &error);
    test.Check(comm != nullptr, "CreateIpcCommunicator phase c: " + error);
    if (comm != nullptr) {
      RunSizeMismatch(test, comm.get());
      comm.reset();
    }
  }

  // Both ranks destroyed every communicator: no segment may linger. The child
  // reports nothing, so the parent re-checks the names it recorded.
  if (rank == 0) {
    for (const std::string& name : shm_names) {
      errno = 0;
      const int fd = shm_open(name.c_str(), O_RDONLY, 0);
      if (fd >= 0) {
        (void)close(fd);
        test.Check(false, "the shared-memory segment " + name +
                              " survived the communicator");
      } else {
        test.Check(errno == ENOENT,
                   "shm_open of the removed segment " + name +
                       " reports ENOENT");
      }
    }
  }
  return test.failures;
}

// ---------------------------------------------------------------------------
// Crash recovery from a stale segment
// ---------------------------------------------------------------------------

/// The communicator's shared header, declared exactly as `ipc_comm.cpp` lays it
/// out (each group on its own cache line) so this test can publish a segment a
/// killed run left behind. The mirrored constants below come from the same
/// file: the magic, the version, the slot count and the resolved payload limit.
struct alignas(64) StaleChannel {
  std::atomic<std::uint64_t> magic;
  std::atomic<std::uint32_t> version;
  std::atomic<std::uint32_t> slots;
  std::atomic<std::uint64_t> max_bytes;

  alignas(64) std::atomic<std::uint32_t> rank_ready[2];
  alignas(64) std::atomic<std::uint32_t> rank_pid[2];
  alignas(64) std::atomic<std::int32_t> rank_device[2];
  alignas(64) std::atomic<std::uint32_t> p2p_capable[2];
  alignas(64) std::atomic<std::uint32_t> p2p_export[2];
  alignas(64) std::atomic<std::uint32_t> p2p_open[2];
  alignas(64) std::atomic<std::uint32_t> use_p2p;
  alignas(64) std::atomic<std::uint32_t> closed;

  alignas(64) std::atomic<std::uint64_t> slot_seq[2][3];
  alignas(64) std::atomic<std::uint64_t> slot_scope[2][3];
  alignas(64) std::atomic<std::uint64_t> slot_bytes[2][3];
  alignas(64) std::atomic<std::uint64_t> slot_consumed[2][3];
};

static_assert(sizeof(StaleChannel) <= 4096,
              "the mirrored stale header must fit the header page");

constexpr std::uint64_t kStaleMagic = 0x4755464F49504331ULL;
constexpr std::size_t kStaleHeaderBytes = 4096;
constexpr std::size_t kStaleSlots = 3;
constexpr std::size_t kStaleMaxChannelLength = 24;

std::uint64_t ChannelHash(std::string_view key) {
  std::uint64_t hash = 1469598103934665603ULL;
  for (const char ch : key) {
    hash ^= static_cast<std::uint64_t>(static_cast<unsigned char>(ch));
    hash *= 1099511628211ULL;
  }
  return hash;
}

/// The POSIX name the communicator maps `key` onto, so this test can publish a
/// stale segment under exactly the name rank 1 will look for.
std::string SanitizeChannelName(std::string_view key) {
  std::string safe;
  for (const char ch : key) {
    const bool ok = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                    (ch >= '0' && ch <= '9');
    if (!ok || safe.size() == 6) {
      break;
    }
    safe.push_back(ch);
  }
  char hash[17];
  std::snprintf(hash, sizeof(hash), "%016llx",
                static_cast<unsigned long long>(ChannelHash(key)));
  std::string name = "/gh_";
  if (!safe.empty()) {
    name += safe;
    name += "_";
  }
  name += hash;
  if (name.size() > kStaleMaxChannelLength) {
    name.resize(kStaleMaxChannelLength);
  }
  return name;
}

/// The payload limit the communicator resolves for this build and environment.
std::uint64_t StaleMaxBytes() {
  std::uint64_t max_bytes = 48ULL << 20;
#if defined(HY4_IPC_TEST_HOST_ONLY)
  max_bytes = 2ULL << 20;
#endif
  if (const char* value = std::getenv("HY4_IPC_MAX_BYTES")) {
    const long long parsed = std::atoll(value);
    if (parsed > 0) {
      max_bytes = std::min<std::uint64_t>(static_cast<std::uint64_t>(parsed),
                                          256ULL << 20);
    }
  }
  constexpr std::uint64_t kPage = 4096;
  return std::max<std::uint64_t>(((max_bytes + kPage - 1) / kPage) * kPage,
                                 kPage);
}

std::size_t SlotStrideBytes(std::uint64_t max_bytes) {
  constexpr std::uint64_t kPage = 4096;
  const std::uint64_t total =
      max_bytes + SumTrailerBytes(static_cast<std::size_t>(max_bytes));
  return static_cast<std::size_t>(((total + kPage - 1) / kPage) * kPage);
}

/// A PID that `kill(pid, 0)` provably reports as ESRCH: a child that has exited
/// and been reaped, which is what a SIGKILLed run leaves in `rank_pid[0]`.
std::uint32_t DeadPid() {
  const pid_t child = fork();
  if (child < 0) {
    return 0;
  }
  if (child == 0) {
    _exit(0);
  }
  int status = 0;
  (void)waitpid(child, &status, 0);
  return static_cast<std::uint32_t>(child);
}

/// Publishes a segment exactly as a run killed before teardown left it: a
/// complete header, both ranks marked ready, and a creator that no longer
/// exists.
bool CreateStaleSegment(const std::string& name, std::uint64_t max_bytes,
                        std::uint32_t dead_pid, bool follower_joined,
                        std::string* error) {
  (void)shm_unlink(name.c_str());
  const int fd = shm_open(name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0666);
  if (fd < 0) {
    *error = "shm_open of the stale segment failed: " +
             std::string(std::strerror(errno));
    return false;
  }
  const std::size_t region =
      kStaleHeaderBytes + 2 * kStaleSlots * SlotStrideBytes(max_bytes);
  if (ftruncate(fd, static_cast<off_t>(region)) != 0) {
    *error = "ftruncate of the stale segment failed: " +
             std::string(std::strerror(errno));
    (void)close(fd);
    (void)shm_unlink(name.c_str());
    return false;
  }
  void* mapped = mmap(nullptr, region, PROT_READ | PROT_WRITE, MAP_SHARED, fd,
                      0);
  if (mapped == MAP_FAILED) {
    *error = "mmap of the stale segment failed: " +
             std::string(std::strerror(errno));
    (void)close(fd);
    (void)shm_unlink(name.c_str());
    return false;
  }
  std::memset(mapped, 0, region);
  auto* header = static_cast<StaleChannel*>(mapped);
  header->version.store(1, std::memory_order_relaxed);
  header->slots.store(static_cast<std::uint32_t>(kStaleSlots),
                      std::memory_order_relaxed);
  header->max_bytes.store(max_bytes, std::memory_order_relaxed);
  header->rank_pid[0].store(dead_pid, std::memory_order_relaxed);
  header->rank_device[0].store(0, std::memory_order_relaxed);
  header->rank_ready[0].store(1, std::memory_order_relaxed);
  // `follower_joined` covers the two shapes a killed run leaves behind: a
  // rank 1 that had already joined (its ready flag blocks a new claim) and one
  // that had not (only the dead creator's PID gives the segment away).
  header->rank_ready[1].store(follower_joined ? 1U : 0U,
                              std::memory_order_relaxed);
  header->closed.store(0, std::memory_order_relaxed);
  header->magic.store(kStaleMagic, std::memory_order_release);
  (void)munmap(mapped, region);
  (void)close(fd);
  return true;
}

/// The peer PID a communicator reports, so a rank 1 that joined the wrong
/// segment is caught rather than merely slow.
std::string PeerPid(const std::string& describe) {
  const std::string token = " peer_pid=";
  const std::size_t at = describe.find(token);
  if (at == std::string::npos) {
    return {};
  }
  std::size_t end = describe.find(' ', at + token.size());
  if (end == std::string::npos) {
    end = describe.size();
  }
  return describe.substr(at + token.size(), end - (at + token.size()));
}

/// One rank of the recovery pair: create the communicator, exchange, and check
/// that both ranks agree.
int RunStaleRank(std::uint32_t rank, const std::string& key) {
  TestContext test{.rank = rank, .phase = "stale-create"};
  IpcConfig config;
  config.rank = rank;
  config.world_size = 2;
  config.device_index = static_cast<int>(rank);
  config.channel_name = key;
  config.force_shm_staging = true;
  config.timeout_ms = 20000;
  std::string error;
  auto comm = CreateIpcCommunicator(config, &error);
  test.Check(comm != nullptr,
             "CreateIpcCommunicator after a stale segment: " + error);
  if (comm == nullptr) {
    return test.failures;
  }
  // Rank 0 is this process's parent, so a rank 1 that joined the segment a
  // killed run left behind would report the dead PID instead.
  const std::string peer_pid = PeerPid(comm->Describe());
  if (rank == 1) {
    const std::string parent = std::to_string(
        static_cast<unsigned long>(getppid()));
    test.Check(peer_pid == parent,
               "rank 1 joined the live rank 0 (peer_pid=" + peer_pid +
                   ", expected " + parent + ")");
  }

  test.phase = "stale-exchange";
  error.clear();
  test.Check(comm->BeginOperation(9191, &error),
             "BeginOperation(9191): " + error);
  const std::size_t bytes = 64 * 1024;
  std::vector<float> buffer(bytes / sizeof(float), 0.0f);
  for (std::size_t round = 0; round < 4; ++round) {
    FillPartial(rank, bytes, 950 + round, &buffer);
    error.clear();
    const float* peer =
        comm->ExchangePartial(buffer.data(), bytes, nullptr, &error);
    VerifyExchange(test, peer, bytes, 950 + round,
                   "stale recovery round " + std::to_string(round));
    if (peer == nullptr) {
      test.Check(false, "stale recovery round " + std::to_string(round) +
                            " failed: " + error);
      break;
    }
  }
  {
    // One queued exchange, trailer included, so the recovered channel carries a
    // gated partial as well.
    const std::size_t round = 960;
    Communicator::QueuedPartial partial;
    error.clear();
    if (!comm->QueuePartial(bytes, &partial, &error)) {
      test.Check(false,
                 "stale recovery queued exchange could not queue: " + error);
    } else {
      FillPartial(rank, bytes, round, &buffer);
      std::memcpy(partial.send, buffer.data(), bytes);
      WriteTrailer(rank, partial.send, bytes, round);
      std::atomic_ref<std::uint64_t>(*partial.ready)
          .store(partial.value, std::memory_order_release);
      auto& arrived = const_cast<std::uint64_t&>(*partial.arrived);
      const auto deadline = Clock::now() + std::chrono::seconds(20);
      while (std::atomic_ref<std::uint64_t>(arrived).load(
                 std::memory_order_acquire) != partial.value) {
        if (Clock::now() >= deadline) {
          test.Check(false, "stale recovery queued exchange timed out");
          break;
        }
        std::this_thread::yield();
      }
      VerifyExchange(test, partial.peer, bytes, round,
                     "stale recovery queued exchange");
      VerifyTrailer(test, partial.peer, bytes, round,
                    "stale recovery queued exchange");
      error.clear();
      test.Check(comm->CheckQueued(&error),
                 "CheckQueued after the stale recovery exchange: " + error);
    }
  }
  error.clear();
  test.Check(comm->EndOperation(9191, &error), "EndOperation(9191): " + error);
  comm.reset();
  return test.failures;
}

/// A crashed run's segment must not be joined: rank 1 starts first, sees the
/// dead creator, waits for rank 0's fresh segment, connects, exchanges, and
/// both ranks remove the name.
int RunStaleRecovery(const std::string& key, bool follower_joined) {
  const std::string name = SanitizeChannelName(key);
  std::uint32_t dead_pid = 0;
  for (int attempt = 0; attempt < 8 && dead_pid == 0; ++attempt) {
    const std::uint32_t candidate = DeadPid();
    errno = 0;
    if (candidate != 0 && ::kill(static_cast<pid_t>(candidate), 0) != 0 &&
        errno == ESRCH) {
      dead_pid = candidate;
    }
  }
  if (dead_pid == 0) {
    std::fprintf(stderr, "[ipc-test stale] no unused PID to fake a crash\n");
    return 1;
  }
  std::string error;
  if (!CreateStaleSegment(name, StaleMaxBytes(), dead_pid, follower_joined,
                          &error)) {
    std::fprintf(stderr, "[ipc-test stale] %s\n", error.c_str());
    (void)shm_unlink(name.c_str());
    return 1;
  }

  std::fflush(stdout);
  std::fflush(stderr);
  const pid_t child = fork();
  if (child == 0) {
    std::fflush(stdout);
    std::fflush(stderr);
    // Rank 1 runs immediately against the stale segment, while rank 0 sleeps.
    const int child_failures = RunStaleRank(1, key);
    std::fflush(stdout);
    std::fflush(stderr);
    _exit(child_failures == 0 ? 0 : 1);
  }
  if (child < 0) {
    std::fprintf(stderr, "[ipc-test stale] fork failed: %s\n",
                 std::strerror(errno));
    (void)shm_unlink(name.c_str());
    return 1;
  }

  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  int failures = RunStaleRank(0, key);

  int status = 0;
  if (waitpid(child, &status, 0) != child) {
    std::fprintf(stderr, "[ipc-test stale] waitpid failed: %s\n",
                 std::strerror(errno));
    (void)shm_unlink(name.c_str());
    return failures + 1;
  }
  if (!(WIFEXITED(status) && WEXITSTATUS(status) == 0)) {
    std::fprintf(stderr, "[ipc-test stale] rank 1 reported a failure\n");
    ++failures;
  }
  errno = 0;
  const int fd = shm_open(name.c_str(), O_RDONLY, 0);
  if (fd >= 0) {
    (void)close(fd);
    std::fprintf(stderr, "[ipc-test stale] the segment %s survived teardown\n",
                 name.c_str());
    (void)shm_unlink(name.c_str());
    ++failures;
  } else if (errno != ENOENT) {
    std::fprintf(stderr, "[ipc-test stale] shm_open of %s did not report "
                         "ENOENT\n", name.c_str());
    ++failures;
  }
  if (failures == 0) {
    std::printf("[ipc-test] stale-segment recovery passed (%s, dead pid %u, "
                "rank 1 joined=%d)\n",
                name.c_str(), dead_pid, follower_joined ? 1 : 0);
  }
  return failures;
}

/// Runs every protocol phase on both ranks; returns the number of failures.
int RunProtocolPhases(const std::string& base_channel) {
  std::fflush(stdout);
  std::fflush(stderr);
  const pid_t child = fork();
  if (child == 0) {
    std::fflush(stdout);
    std::fflush(stderr);
    const int failures = RunRank(1, base_channel);
    std::fflush(stdout);
    std::fflush(stderr);
    _exit(failures == 0 ? 0 : 1);
  }
  if (child < 0) {
    std::fprintf(stderr, "[ipc-test] fork failed: %s\n", std::strerror(errno));
    return 1;
  }

  const int failures = RunRank(0, base_channel);

  int status = 0;
  if (waitpid(child, &status, 0) != child) {
    std::fprintf(stderr, "[ipc-test] waitpid failed: %s\n",
                 std::strerror(errno));
    return 1;
  }
  int child_failures = 0;
  if (WIFEXITED(status)) {
    child_failures = WEXITSTATUS(status) == 0 ? 0 : 1;
  } else {
    child_failures = 1;
  }
  if (child_failures != 0) {
    std::fprintf(stderr, "[ipc-test] rank 1 reported a failure\n");
  }
  return failures + child_failures;
}

}  // namespace

int main() {
  const std::string base_channel =
      "hy4_ipc_test_" + std::to_string(static_cast<unsigned long>(getpid()));

  int total = RunProtocolPhases(base_channel);
  // A separate pair per shape, because this phase needs rank 1 to start first.
  total += RunStaleRecovery(base_channel + "_stalea", true);
  total += RunStaleRecovery(base_channel + "_staleb", false);

  if (total == 0) {
    std::printf("[ipc-test] all sub-tests passed (channel %s)\n",
                base_channel.c_str());
    return 0;
  }
  std::fprintf(stderr, "[ipc-test] %d failure(s)\n", total);
  return 1;
}
