#include "src/models/qwen38_flash_next/kernels/rocm/verbs.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <infiniband/verbs.h>
#include <netdb.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#ifdef __linux__
#include <sched.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "src/models/qwen38_flash_next/distributed/rdma_gid.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/verbs_step41_detail.hpp"

#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif
#ifndef MAP_FIXED_NOREPLACE
#define MAP_FIXED_NOREPLACE 0x100000
#endif

namespace gufo::models::qwen38_flash_next::rocm {
namespace {

constexpr std::uint32_t kWireMagic = 0x47554654U;  // "GUFT"
constexpr std::uint32_t kWireVersion = 9;
constexpr std::uint32_t kPlacementMagic = 0x4755504CU;   // "GUPL"
constexpr std::uint32_t kCollectiveMagic = 0x47554348U;  // "GUCH"
constexpr std::uint32_t kCollectiveVersion = 5;
constexpr std::uint32_t kReadyMagic = 0x47555244U;  // "GURD"
// Exchanges use the send and receive windows in turn. Three, because the add
// reading an overlapped exchange's partial may still be queued when the
// exchange after the next one lands (see Communicator), and a queued
// exchange's partial is staged while the previous one is in flight. A window
// starts with the writer's header; the partial follows at kDataOffset. A
// window holds one prefill batch's partial: 4,224 rows of 2,560 floats.
constexpr std::size_t kWindowBytes = 48U << 20;
constexpr std::size_t kWindows = 3;
constexpr std::size_t kBufferBytes = kWindows * kWindowBytes;
constexpr std::size_t kDataOffset = 64;
// The hy4 stage kernels write, right after a partial's payload, one 32-bit
// sum per 8 KiB of it (a whole 48 MiB window at most), and the receiver
// checks them before it reads the partial. A write carries them along.
constexpr std::size_t kSumBlockBytes = 8192;
constexpr std::size_t kSumTrailerBytes = (kWindowBytes / kSumBlockBytes) * 4;
constexpr std::size_t SumTrailerBytes(std::size_t bytes) noexcept {
  return ((bytes + kSumBlockBytes - 1) / kSumBlockBytes) * 4;
}
constexpr std::uint32_t kPostedReceives = 4;
constexpr std::uint64_t kWriteTag = 1ULL << 63;
constexpr std::uint64_t kRecvTag = 1ULL << 62;
// GPU windows are DMA-BUF memory registered with the RDMA device and filled
// by RDMA_WRITE_WITH_IMM directly into one receive window: the partial starts
// at the window, on a page as direct GPU placement requires, and the
// completion's length and immediate replace the header. Device writes, unlike
// sends, also let thunderbolt_ibverbs stripe a large exchange over every
// active USB4 rail. Lengths are padded to this.
constexpr std::size_t kGpuLengthAlign = 32;
constexpr int kGpuSendAccess = IBV_ACCESS_LOCAL_WRITE;
constexpr int kGpuRecvAccess =
    IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
// SEND_WITH_IMM receive windows need only local write access; the USB4
// thunderbolt_ibverbs provider refuses remote-write registration.
constexpr int kGpuRecvSendAccess = IBV_ACCESS_LOCAL_WRITE;
constexpr std::uintptr_t kSendAddress = 0x0000600000000000ULL;
constexpr std::uintptr_t kRecvAddress = kSendAddress + kBufferBytes;
// Overlapped exchanges started and not yet finished; each has its own
// readiness event.
constexpr std::size_t kStartedExchanges = 4;
// Queued exchanges not yet complete; a forward queues one per layer.
constexpr std::size_t kQueuedExchanges = 4096;
// A GPU wait gives up well after the exchange thread's own timeout.
constexpr std::uint64_t kWaitSeconds = 240;
// Flag words, a cache line apart: written by the GPU, by the host, and by a
// GPU wait that timed out.
constexpr std::size_t kReadyOffset = 0;
constexpr std::size_t kArrivedOffset = 64;
constexpr std::size_t kTimedOutOffset = 128;
constexpr std::size_t kFlagBytes = 4096;
constexpr auto kCollectiveTimeout = std::chrono::seconds(30);
// A living peer may fall far behind, e.g. while its n-gram reads wait on a
// throttled SSD; a dead one closes the bootstrap socket, and a vanished host
// fails its TCP keepalive, both long before this.
constexpr auto kExchangeTimeout = std::chrono::seconds(180);
constexpr int kKeepaliveIdleSeconds = 10;
constexpr int kKeepaliveIntervalSeconds = 5;
constexpr int kKeepaliveProbes = 3;
constexpr auto kReceiveSpinWindow = std::chrono::microseconds(500);
// An exchange waits for a layer of GPU work, or a peer that is a layer behind:
// spinning that long keeps the wake-up latency off every decode exchange.
constexpr auto kExchangeSpinWindow = std::chrono::milliseconds(5);
constexpr int kMemoryAccessFlags =
    IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;

// Eases a spin loop off the core's shared resources and the SoC power budget,
// which the GPU draws from too.
inline void CpuRelax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#endif
}

// One step of a spin wait that lets the CPU's kernel workers run now and
// then. A per-CPU worker finishes the RDMA device's completions (the USB4
// driver's ring work); a thread spinning on that CPU holds it off for a
// scheduler slice, about 3 ms, which surfaced as exchange tails once direct
// placement removed the round trip before each send.
inline void SpinPause(std::uint32_t* spins,
                      std::uint32_t yield_mask = 63U) noexcept {
  if ((++*spins & yield_mask) == 0) {
    std::this_thread::yield();
  } else {
    CpuRelax();
  }
}

void SetError(std::string* error_msg, std::string message) {
  if (error_msg != nullptr) {
    *error_msg = std::move(message);
  }
}

std::string SystemError(const char* operation) {
  return std::string(operation) + ": " + std::strerror(errno);
}

bool Step41EnvActive(const char* name) {
  const char* value = std::getenv(name);
  return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
}

bool Step41SentinelActive(const char* path) {
  std::FILE* file = std::fopen(path, "r");
  if (file == nullptr) {
    return false;
  }
  std::fclose(file);
  return true;
}

bool Step41RdmaEnabled() {
  return !Step41EnvActive("HY4_NO_STEP41") &&
         !Step41EnvActive("HY4_NO_STEP41_RDMA") &&
         !Step41SentinelActive("/tmp/hy4-no-step41") &&
         !Step41SentinelActive("/tmp/hy4-no-step41-rdma");
}

[[maybe_unused]] bool Step41IrqAffinityEnabled() {
  return Step41RdmaEnabled() &&
         !Step41EnvActive("HY4_NO_STEP41_IRQ_AFFINITY") &&
         !Step41SentinelActive("/tmp/hy4-no-step41-irq-affinity") &&
         (Step41EnvActive("HY4_STEP41_IRQ_AFFINITY") ||
          Step41SentinelActive("/tmp/hy4-step41-irq-affinity"));
}

bool Step41BlockingSyncEnabled() {
  return Step41RdmaEnabled() &&
         !Step41EnvActive("HY4_NO_STEP41_BLOCKING_SYNC") &&
         !Step41SentinelActive("/tmp/hy4-no-step41-blocking-sync") &&
         (Step41EnvActive("HY4_STEP41_BLOCKING_SYNC") ||
          Step41SentinelActive("/tmp/hy4-step41-blocking-sync"));
}

bool Step41DeviceSendWindowsEnabled() {
  return Step41RdmaEnabled() &&
         (Step41EnvActive("HY4_STEP41_DEVICE_SEND_WINDOWS") ||
          Step41SentinelActive("/tmp/hy4-step41-device-send-windows"));
}

bool Step43RdmaEnabled() {
  return !Step41EnvActive("HY4_NO_STEP43") &&
         !Step41EnvActive("HY4_NO_STEP43_RDMA") &&
         !Step41SentinelActive("/tmp/hy4-no-step43") &&
         !Step41SentinelActive("/tmp/hy4-no-step43-rdma");
}

bool Step43HostArEnabled() {
  return Step43RdmaEnabled() &&
         !Step41EnvActive("HY4_NO_STEP43_HOST_AR") &&
         !Step41SentinelActive("/tmp/hy4-no-step43-host-ar") &&
         (Step41EnvActive("HY4_STEP43_HOST_AR") ||
          Step41SentinelActive("/tmp/hy4-step43-host-ar"));
}

void ConfigureBlockingSync() {
  unsigned flags = 0;
  const hipError_t query_error = hipGetDeviceFlags(&flags);
  if (query_error != hipSuccess) {
    (void)hipGetLastError();
    std::fprintf(stderr, "[tp] step41 hip_sync: auto (flag query failed)\n");
    return;
  }
  const unsigned schedule =
      flags & static_cast<unsigned>(hipDeviceScheduleMask);
  if (schedule == static_cast<unsigned>(hipDeviceScheduleBlockingSync)) {
    std::fprintf(stderr, "[tp] step41 hip_sync: blocking\n");
    return;
  }
  const hipError_t set_error = hipSetDeviceFlags(
      (flags & ~static_cast<unsigned>(hipDeviceScheduleMask)) |
      static_cast<unsigned>(hipDeviceScheduleBlockingSync));
  if (set_error == hipSuccess) {
    std::fprintf(stderr, "[tp] step41 hip_sync: blocking\n");
  } else {
    // The runtime is already active, e.g. hipErrorSetOnActiveProcess.
    (void)hipGetLastError();
    std::fprintf(stderr,
                 "[tp] step41 hip_sync: auto (already_initialized)\n");
  }
}

#ifdef __linux__
void KeepOffInterruptCpus(const std::vector<std::string>& device_names) {
  if (!Step41IrqAffinityEnabled()) {
    return;
  }
  cpu_set_t mask;
  CPU_ZERO(&mask);
  if (::sched_getaffinity(0, sizeof(mask), &mask) != 0) {
    std::fprintf(stderr, "[tp] step41 cpu_affinity: skipped (%s)\n",
                 std::strerror(errno));
    return;
  }
  std::vector<int> current;
  for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
    if (CPU_ISSET(cpu, &mask)) {
      current.push_back(cpu);
    }
  }
  std::vector<int> excluded;
  std::vector<std::string> scan_names = device_names;
  {
    std::error_code ec;
    const std::filesystem::path ib_dir("/sys/class/infiniband");
    if (std::filesystem::is_directory(ib_dir, ec) && !ec) {
      for (const auto& entry :
           std::filesystem::directory_iterator(ib_dir, ec)) {
        if (ec) {
          break;
        }
        const std::string name = entry.path().filename().string();
        if (!name.empty() &&
            std::find(scan_names.begin(), scan_names.end(), name) ==
                scan_names.end()) {
          scan_names.push_back(name);
        }
      }
    }
  }
  for (const std::string& name : scan_names) {
    const auto irq_cpus = step41::CollectInterruptCpusFromSysfs("/sys", name);
    excluded.insert(excluded.end(), irq_cpus.begin(), irq_cpus.end());
  }
  std::sort(excluded.begin(), excluded.end());
  excluded.erase(std::unique(excluded.begin(), excluded.end()),
                 excluded.end());
  const std::vector<int> remaining =
      step41::ComputeRemainingCpus(current, excluded);
  if (remaining.size() < 2 || remaining.size() >= current.size()) {
    return;
  }
  cpu_set_t next;
  CPU_ZERO(&next);
  for (const int cpu : remaining) {
    if (cpu >= 0 && cpu < CPU_SETSIZE) {
      CPU_SET(cpu, &next);
    }
  }
  if (::sched_setaffinity(0, sizeof(next), &next) != 0) {
    std::fprintf(stderr, "[tp] step41 cpu_affinity: skipped (%s)\n",
                 std::strerror(errno));
    return;
  }
  std::fprintf(stderr,
               "[tp] step41 cpu_affinity: excluded_irq_cpus=%zu "
               "active_cpus=%zu\n",
               current.size() - remaining.size(), remaining.size());
}
#endif

bool MapFixedBuffer(std::uintptr_t address, std::size_t bytes, void** buffer,
                    std::string* error) {
  void* mapped =
      ::mmap(reinterpret_cast<void*>(address), bytes, PROT_READ | PROT_WRITE,
             MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
  if (mapped == MAP_FAILED) {
    SetError(error, "fixed RDMA buffer mmap failed: " +
                        std::string(std::strerror(errno)));
    return false;
  }
  if (reinterpret_cast<std::uintptr_t>(mapped) != address) {
    ::munmap(mapped, bytes);
    SetError(error, "fixed RDMA buffer address mismatch");
    return false;
  }
  // Populate every physical page first. KFD registers the buffer as userptr
  // at the mmap's own size; a page still unmapped when ibv_reg_mr pins it
  // faults in later through an MMU-notifier invalidation of the whole region,
  // which tears the registration down mid-exchange.
  std::memset(mapped, 0, bytes);
  // The registration is process-private: a fork would copy the PTEs and
  // leave both processes sharing pages the NIC DMA-writes.
#ifdef MADV_DONTFORK
  (void)::madvise(mapped, bytes, MADV_DONTFORK);
#endif
  // Pin the buffer against Linux 2 MiB compaction migrating or evicting it
  // while the NIC holds its addresses. Best effort: a tight RLIMIT_MEMLOCK
  // must not fail startup, the pre-fault above already removed the common
  // MMU-notifier invalidation.
  if (::mlock(mapped, bytes) != 0) {
    std::fprintf(stderr,
                 "[tp] warning: mlock fixed RDMA buffer (%zu MiB) failed: "
                 "%s\n",
                 bytes >> 20, std::strerror(errno));
  }
  if (hipHostRegister(mapped, bytes, hipHostRegisterMapped) != hipSuccess) {
    ::munmap(mapped, bytes);
    SetError(error, "hipHostRegister for fixed RDMA buffer failed");
    return false;
  }
  *buffer = mapped;
  return true;
}

void UnmapFixedBuffer(void* buffer, std::size_t bytes) {
  if (buffer == nullptr) {
    return;
  }
  (void)hipHostUnregister(buffer);
  (void)::munlock(buffer, bytes);
  (void)::munmap(buffer, bytes);
}

/// The immediate of a GPU-window exchange: both ranks derive it from the
/// bound scope and the operation ordinal, so a collective sent for another
/// request or position fails as the header check does for host windows.
std::uint32_t ExchangeImmediate(std::uint64_t scope_id,
                                std::uint64_t operation_id) noexcept {
  std::uint64_t x = scope_id * 0x9E3779B97F4A7C15ULL ^
                    (operation_id + 1) * 0xC2B2AE3D27D4EB4FULL;
  x ^= x >> 29;
  x *= 0xBF58476D1CE4E5B9ULL;
  return static_cast<std::uint32_t>(x ^ (x >> 32));
}

/// One window set in device memory. Each window is its own allocation,
/// exported as its own DMA-BUF and registered as its own memory region, so the
/// set may exceed the largest DMA-BUF the RDMA device imports; a window's I/O
/// address is its device pointer.
struct GpuWindows {
  struct Window {
    void* device{nullptr};
    int fd{-1};
    ibv_mr* mr{nullptr};
  };
  std::array<Window, kWindows> windows{};

  [[nodiscard]] std::uint8_t* Device(std::uint64_t operation_id) const {
    return static_cast<std::uint8_t*>(windows[operation_id % kWindows].device);
  }
  [[nodiscard]] std::uint32_t Lkey(std::uint64_t operation_id) const {
    return windows[operation_id % kWindows].mr->lkey;
  }
  [[nodiscard]] std::uint32_t Rkey(std::uint64_t operation_id) const {
    return windows[operation_id % kWindows].mr->rkey;
  }

  [[nodiscard]] bool Allocate(ibv_pd* pd, std::size_t window_bytes, int access,
                              std::string* error) {
    for (Window& window : windows) {
      // Uncached: the NIC reads what the stage kernel wrote and the add reads
      // what the NIC placed, with no cache between them.
      if (hipExtMallocWithFlags(&window.device, window_bytes,
                                hipDeviceMallocUncached) != hipSuccess ||
          window.device == nullptr) {
        window.device = nullptr;
        SetError(error, "uncached exchange window allocation failed");
        return false;
      }
      if (hipMemset(window.device, 0, window_bytes) != hipSuccess ||
          hipDeviceSynchronize() != hipSuccess ||
          hipMemGetHandleForAddressRange(
              &window.fd, reinterpret_cast<hipDeviceptr_t>(window.device),
              window_bytes, hipMemRangeHandleTypeDmaBufFd, 0) != hipSuccess ||
          window.fd < 0) {
        window.fd = -1;
        SetError(error, "exchange window DMA-BUF export failed");
        return false;
      }
      window.mr = ibv_reg_dmabuf_mr(
          pd, 0, window_bytes, reinterpret_cast<std::uint64_t>(window.device),
          window.fd, access);
      if (window.mr == nullptr) {
        SetError(error,
                 "ibv_reg_dmabuf_mr: " + std::string(std::strerror(errno)));
        return false;
      }
    }
    return true;
  }

  void Release() noexcept {
    for (Window& window : windows) {
      if (window.mr != nullptr) {
        (void)ibv_dereg_mr(window.mr);
        window.mr = nullptr;
      }
      if (window.fd >= 0) {
        (void)::close(window.fd);
        window.fd = -1;
      }
      if (window.device != nullptr) {
        (void)hipFree(window.device);
        window.device = nullptr;
      }
    }
  }
};

class Socket {
public:
  Socket() = default;
  explicit Socket(int fd) : fd_(fd) {}
  Socket(const Socket&) = delete;
  Socket& operator=(const Socket&) = delete;
  Socket(Socket&& other) noexcept : fd_(std::exchange(other.fd_, -1)) {}
  Socket& operator=(Socket&& other) noexcept {
    if (this != &other) {
      Close();
      fd_ = std::exchange(other.fd_, -1);
    }
    return *this;
  }
  ~Socket() { Close(); }

  [[nodiscard]] bool valid() const noexcept { return fd_ >= 0; }
  [[nodiscard]] int fd() const noexcept { return fd_; }

  void Close() noexcept {
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
  }

  [[nodiscard]] static Socket Listen(const std::string& host,
                                     std::uint16_t port, std::string* error) {
    struct addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    const std::string service = std::to_string(port);
    struct addrinfo* addresses = nullptr;
    const int result = ::getaddrinfo(host.empty() ? nullptr : host.c_str(),
                                     service.c_str(), &hints, &addresses);
    if (result != 0) {
      SetError(error,
               "bootstrap getaddrinfo: " + std::string(::gai_strerror(result)));
      return {};
    }
    int fd = -1;
    for (auto* address = addresses; address != nullptr;
         address = address->ai_next) {
      fd = ::socket(address->ai_family, address->ai_socktype,
                    address->ai_protocol);
      if (fd < 0) {
        continue;
      }
      int reuse = 1;
      (void)::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
      if (::bind(fd, address->ai_addr, address->ai_addrlen) == 0 &&
          ::listen(fd, 1) == 0) {
        break;
      }
      ::close(fd);
      fd = -1;
    }
    ::freeaddrinfo(addresses);
    if (fd < 0) {
      SetError(error, SystemError("bootstrap listen"));
      return {};
    }
    SetTimeouts(fd);
    pollfd poll_fd{.fd = fd, .events = POLLIN, .revents = 0};
    const int poll_result = ::poll(&poll_fd, 1, 30000);
    if (poll_result <= 0) {
      SetError(error, poll_result == 0 ? "bootstrap accept timed out"
                                       : SystemError("bootstrap poll"));
      ::close(fd);
      return {};
    }
    int peer = -1;
    do {
      peer = ::accept(fd, nullptr, nullptr);
    } while (peer < 0 && errno == EINTR);
    if (peer < 0) {
      SetError(error, SystemError("bootstrap accept"));
      ::close(fd);
      return {};
    }
    Socket listener(fd);
    SetTimeouts(peer);
    return Socket(peer);
  }

  [[nodiscard]] static Socket Connect(const std::string& host,
                                      std::uint16_t port, std::string* error) {
    if (host.empty()) {
      SetError(error, "rank one requires a bootstrap host");
      return {};
    }
    const auto deadline = std::chrono::steady_clock::now() + kCollectiveTimeout;
    for (;;) {
      struct addrinfo hints{};
      hints.ai_family = AF_INET;
      hints.ai_socktype = SOCK_STREAM;
      const std::string service = std::to_string(port);
      struct addrinfo* addresses = nullptr;
      const int result =
          ::getaddrinfo(host.c_str(), service.c_str(), &hints, &addresses);
      if (result != 0) {
        SetError(error, "bootstrap getaddrinfo: " +
                            std::string(::gai_strerror(result)));
        return {};
      }
      int fd = -1;
      for (auto* address = addresses; address != nullptr;
           address = address->ai_next) {
        fd = ::socket(address->ai_family, address->ai_socktype,
                      address->ai_protocol);
        if (fd < 0) {
          continue;
        }
        const int flags = ::fcntl(fd, F_GETFL, 0);
        if (flags < 0 || ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) != 0) {
          ::close(fd);
          fd = -1;
          continue;
        }
        bool connected =
            ::connect(fd, address->ai_addr, address->ai_addrlen) == 0;
        if (!connected && errno == EINPROGRESS) {
          pollfd poll_fd{.fd = fd, .events = POLLOUT, .revents = 0};
          const int poll_result = ::poll(&poll_fd, 1, 1000);
          int socket_error = 0;
          socklen_t error_size = sizeof(socket_error);
          connected = poll_result > 0 &&
                      ::getsockopt(fd, SOL_SOCKET, SO_ERROR, &socket_error,
                                   &error_size) == 0 &&
                      socket_error == 0;
        }
        if (connected) {
          if (::fcntl(fd, F_SETFL, flags) != 0) {
            ::close(fd);
            fd = -1;
            continue;
          }
          break;
        }
        ::close(fd);
        fd = -1;
      }
      ::freeaddrinfo(addresses);
      if (fd >= 0) {
        SetTimeouts(fd);
        return Socket(fd);
      }
      if (std::chrono::steady_clock::now() >= deadline) {
        SetError(error, SystemError("bootstrap connect"));
        return {};
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
  }

  [[nodiscard]] bool SendAll(const void* data, std::size_t bytes,
                             std::string* error) const {
    const auto* cursor = static_cast<const std::uint8_t*>(data);
    std::size_t sent = 0;
    while (sent < bytes) {
      const ssize_t n = ::send(fd_, cursor + sent, bytes - sent, MSG_NOSIGNAL);
      if (n < 0 && errno == EINTR) {
        continue;
      }
      if (n <= 0) {
        SetError(error, SystemError("bootstrap send"));
        return false;
      }
      sent += static_cast<std::size_t>(n);
    }
    return true;
  }

  [[nodiscard]] bool RecvAll(void* data, std::size_t bytes,
                             std::string* error) const {
    auto* cursor = static_cast<std::uint8_t*>(data);
    std::size_t received = 0;
    // A collective peer usually answers within a few hundred microseconds.
    // Polling that long avoids the scheduler wake-up a blocking receive pays
    // on every exchange; a slower peer falls back to the blocking receive.
    const auto spin_deadline =
        std::chrono::steady_clock::now() + kReceiveSpinWindow;
    while (received < bytes) {
      const bool spinning = std::chrono::steady_clock::now() < spin_deadline;
      const ssize_t n = ::recv(fd_, cursor + received, bytes - received,
                               spinning ? MSG_DONTWAIT : 0);
      if (n < 0 && spinning && (errno == EAGAIN || errno == EWOULDBLOCK)) {
        continue;
      }
      if (n < 0 && errno == EINTR) {
        continue;
      }
      if (n <= 0) {
        SetError(error, SystemError("bootstrap receive"));
        return false;
      }
      received += static_cast<std::size_t>(n);
    }
    return true;
  }

private:
  static void SetTimeouts(int fd) noexcept {
    struct timeval timeout{};
    timeout.tv_sec = 30;
    timeout.tv_usec = 0;
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
    const int no_delay = 1;
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &no_delay,
                       sizeof(no_delay));
    // After setup the socket only reports a dead peer; keepalive also
    // reports a host that vanished without closing it.
    const int on = 1;
    (void)::setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &on, sizeof(on));
#if defined(TCP_KEEPIDLE) && defined(TCP_KEEPINTVL) && defined(TCP_KEEPCNT)
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &kKeepaliveIdleSeconds,
                       sizeof(kKeepaliveIdleSeconds));
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL,
                       &kKeepaliveIntervalSeconds,
                       sizeof(kKeepaliveIntervalSeconds));
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &kKeepaliveProbes,
                       sizeof(kKeepaliveProbes));
#endif
  }

  int fd_{-1};
};

struct Wire {
  std::uint32_t magic{kWireMagic};
  std::uint32_t version{kWireVersion};
  std::uint32_t rank{0};
  std::uint32_t world_size{0};
  std::uint32_t qp_num{0};
  std::uint16_t lid{0};
  std::uint8_t mtu{0};
  std::uint8_t gid_index{0};
  std::uint8_t link_layer{0};
  std::uint16_t port_num{1};
  ibv_gid sgid{};
  std::uint64_t recv_address{0};
  std::uint32_t recv_rkey{0};
  // Device-window peers advertise every receive window for RDMA writes.
  std::uint64_t gpu_recv_address[kWindows]{};
  std::uint32_t gpu_recv_rkey[kWindows]{};
};

/// Exchanged first: both ranks use device windows only if both can.
struct Placement {
  std::uint32_t magic{kPlacementMagic};
  std::uint32_t version{kWireVersion};
  std::uint32_t gpu_windows{0};
};

struct CollectiveHeader {
  std::uint32_t magic{kCollectiveMagic};
  std::uint32_t version{kCollectiveVersion};
  std::uint64_t scope_id{0};
  std::uint64_t operation_id{0};
  std::uint64_t bytes{0};
};

static_assert(sizeof(CollectiveHeader) <= kDataOffset);

class Ibrverbs final : public Communicator {
public:
  explicit Ibrverbs(const IbrverbsConfig& config) : config_(config) {}
  ~Ibrverbs() override { Cleanup(); }

  Ibrverbs(const Ibrverbs&) = delete;
  Ibrverbs& operator=(const Ibrverbs&) = delete;

  [[nodiscard]] bool Initialize(std::string* error) {
    if (config_.world_size != 2 || config_.rank > 1 ||
        config_.bootstrap_port == 0 || config_.rdma_port == 0 ||
        config_.rdma_port > std::numeric_limits<std::uint8_t>::max() ||
        config_.gid_index.value_or(0) >
            std::numeric_limits<std::uint8_t>::max() ||
        config_.device_index >
            static_cast<std::uint32_t>(std::numeric_limits<int>::max())) {
      SetError(error,
               "verbs communicator requires two ranks and a bootstrap port");
      return false;
    }
    RefreshStep43TogglesIfDue();
    if (hipSetDevice(static_cast<int>(config_.device_index)) != hipSuccess) {
      SetError(error, "hipSetDevice for verbs communicator failed");
      return false;
    }
    if (Step41BlockingSyncEnabled()) {
      ConfigureBlockingSync();
    }
    if (!OpenDevice(error)) {
      return false;
    }
#ifdef __linux__
    KeepOffInterruptCpus(std::vector<std::string>{device_name_});
#endif
    pd_ = ibv_alloc_pd(context_);
    if (pd_ == nullptr) {
      SetError(error, "ibv_alloc_pd failed");
      return false;
    }
    completion_channel_ = ibv_create_comp_channel(context_);
    cq_ = ibv_create_cq(context_, 16, nullptr, completion_channel_, 0);
    if (cq_ == nullptr) {
      SetError(error, "ibv_create_cq failed");
      return false;
    }

    ibv_port_attr port{};
    if (ibv_query_port(context_, Port(), &port) != 0 ||
        port.state != IBV_PORT_ACTIVE) {
      SetError(error, "RDMA port " + std::to_string(config_.rdma_port) +
                          " of " + device_name_ + " is not active");
      return false;
    }
    if (port.link_layer != IBV_LINK_LAYER_INFINIBAND &&
        port.link_layer != IBV_LINK_LAYER_ETHERNET) {
      SetError(error, "RDMA port link layer is neither InfiniBand nor RoCE");
      return false;
    }
    link_layer_ = port.link_layer;
    full_trailer_.store(
        std::getenv("HY4_AR_FULL_TRAILER") != nullptr ||
            ::access("/tmp/hy4-ar-full-trailer", F_OK) == 0,
        std::memory_order_relaxed);
    if (!SelectGid(port, error)) {
      return false;
    }

    if (hipHostMalloc(&flags_, kFlagBytes,
                      hipHostMallocMapped | hipHostMallocCoherent) !=
            hipSuccess ||
        hipHostGetDevicePointer(&flags_device_, flags_, 0) != hipSuccess ||
        hipMalloc(&arrivals_, sizeof(std::uint32_t)) != hipSuccess ||
        hipMemset(arrivals_, 0, sizeof(std::uint32_t)) != hipSuccess) {
      SetError(error, "exchange flag allocation failed");
      return false;
    }
    std::memset(flags_, 0, kFlagBytes);
    int clock_khz = 0;
    if (hipDeviceGetAttribute(&clock_khz, hipDeviceAttributeWallClockRate,
                              static_cast<int>(config_.device_index)) !=
            hipSuccess ||
        clock_khz <= 0) {
      SetError(error, "device wall clock rate is unknown");
      return false;
    }
    wait_ticks_ = static_cast<std::uint64_t>(clock_khz) * 1000 * kWaitSeconds;
    // GUFO_AR_TRACE=<exchanges>: host timing of that many queued exchanges.
    // GUFO_AR_SPIN_US=<microseconds>: after an exchange, poll for the next
    // job this long before sleeping on the condition variable, so
    // back-to-back decode exchanges do not pay its wake-up latency.
    if (const char* value = std::getenv("GUFO_AR_TRACE")) {
      trace_left_.store(std::atoll(value), std::memory_order_relaxed);
    }
    auto env_disabled = [](const char* name) {
      const char* v = std::getenv(name);
      return v != nullptr && v[0] != '\0' && v[0] != '0';
    };
    const bool step21_rdma_off =
        env_disabled("HY4_NO_STEP21") || env_disabled("HY4_NO_STEP21_RDMA") ||
        ::access("/tmp/hy4-no-step21", F_OK) == 0 ||
        ::access("/tmp/hy4-no-step21-rdma", F_OK) == 0;
    job_spin_us_.store(step21_rdma_off ? 0 : 2000, std::memory_order_relaxed);
    if (const char* value = std::getenv("GUFO_AR_SPIN_US")) {
      job_spin_us_.store(std::max(0, std::atoi(value)),
                         std::memory_order_relaxed);
    }

    // Device windows when the RDMA device can register DMA-BUF memory, on both
    // ranks; otherwise mapped host windows. The choice needs no option: a
    // device without DMA-BUF support refuses the registration.
    const bool host_ar =
        std::getenv("HY4_NO_GPU_WINDOWS") != nullptr ||
        std::getenv("HY4_HOST_AR") != nullptr;
    const bool device_send_windows = Step41DeviceSendWindowsEnabled();
    const bool local_gpu =
        !host_ar &&
        send_gpu_.Allocate(pd_, kWindowBytes, kGpuSendAccess,
                           &gpu_unavailable_) &&
        recv_gpu_.Allocate(pd_, kWindowBytes,
                           device_send_windows ? kGpuRecvSendAccess
                                               : kGpuRecvAccess,
                           &gpu_unavailable_);
    if (host_ar) {
      gpu_unavailable_ = "host windows requested";
    }
    Socket control = config_.rank == 0
                         ? Socket::Listen(config_.bootstrap_host,
                                          config_.bootstrap_port, error)
                         : Socket::Connect(config_.bootstrap_host,
                                           config_.bootstrap_port, error);
    if (!control.valid()) {
      return false;
    }
    const Placement local_placement{
        .gpu_windows = local_gpu ? (device_send_windows ? 2U : 1U) : 0U};
    Placement remote_placement{};
    if (!control.SendAll(&local_placement, sizeof(local_placement), error) ||
        !control.RecvAll(&remote_placement, sizeof(remote_placement), error)) {
      return false;
    }
    if (remote_placement.magic != kPlacementMagic ||
        remote_placement.version != kWireVersion ||
        remote_placement.gpu_windows > 2U) {
      SetError(error, "verbs window placement metadata is invalid");
      return false;
    }
    gpu_send_mode_ = local_gpu && device_send_windows &&
                     remote_placement.gpu_windows == 2U;
    gpu_windows_ =
        gpu_send_mode_ ||
        (local_gpu && !device_send_windows &&
         remote_placement.gpu_windows == 1U);
    if (local_gpu && !gpu_windows_) {
      gpu_unavailable_ = "the peer has no DMA-BUF windows";
    }
    if (gpu_send_mode_) {
      std::fprintf(stderr, "[tp] rdma exchange windows: device_send\n");
    } else {
      std::fprintf(stderr, "[tp] rdma exchange windows: %s%s\n",
                   gpu_windows_ ? "device" : "host",
                   gpu_windows_ ? "" : " (USB4 write-striping eligible)");
    }
    if (gpu_windows_) {
      send_device_ = send_gpu_.windows[0].device;
      recv_device_ = recv_gpu_.windows[0].device;
      data_offset_ = 0;
    } else {
      send_gpu_.Release();
      recv_gpu_.Release();
      if (!SetupHostWindows(error)) {
        return false;
      }
    }

    struct ibv_qp_init_attr init{};
    init.send_cq = cq_;
    init.recv_cq = cq_;
    init.cap.max_send_wr = 16;
    init.cap.max_recv_wr = 16;
    init.cap.max_send_sge = 1;
    init.cap.max_recv_sge = 1;
    init.qp_type = IBV_QPT_RC;
    init.sq_sig_all = 0;
    const bool step43_rdma = Step43RdmaEnabled();
    init.cap.max_inline_data = step43_rdma ? 256U : 0U;
    qp_ = ibv_create_qp(pd_, &init);
    if (qp_ == nullptr && step43_rdma) {
      init.cap.max_inline_data = 0U;
      qp_ = ibv_create_qp(pd_, &init);
    }
    if (qp_ == nullptr) {
      SetError(error, "ibv_create_qp failed");
      return false;
    }
    max_inline_data_ = step43_rdma ? init.cap.max_inline_data : 0U;

    struct ibv_qp_attr attr{};
    attr.qp_state = IBV_QPS_INIT;
    attr.pkey_index = 0;
    attr.port_num = Port();
    attr.qp_access_flags = kMemoryAccessFlags;
    if (ibv_modify_qp(qp_, &attr,
                      IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT |
                          IBV_QP_ACCESS_FLAGS) != 0) {
      SetError(error, "ibv_modify_qp INIT failed");
      return false;
    }

    Wire local{};
    local.rank = config_.rank;
    local.world_size = config_.world_size;
    local.qp_num = qp_->qp_num;
    local.lid = port.lid;
    local.mtu = static_cast<std::uint8_t>(port.active_mtu);
    local.gid_index = gid_index_;
    local.port_num = Port();
    local.link_layer = static_cast<std::uint8_t>(port.link_layer);
    local.sgid = local_sgid_;
    if (gpu_windows_) {
      // Device windows use RDMA_WRITE_WITH_IMM so the USB4 driver can stripe
      // a large exchange across rails. The peer needs each window's address
      // and remote-write key.
      for (std::size_t i = 0; i < kWindows; ++i) {
        local.gpu_recv_address[i] = reinterpret_cast<std::uint64_t>(
            recv_gpu_.Device(static_cast<std::uint64_t>(i)));
        local.gpu_recv_rkey[i] = recv_gpu_.Rkey(static_cast<std::uint64_t>(i));
      }
    } else {
      // The peer writes each partial into this rank's receive windows.
      local.recv_address = reinterpret_cast<std::uint64_t>(recv_buffer_);
      local.recv_rkey = recv_mr_->rkey;
    }

    if (!control.SendAll(&local, sizeof(local), error)) {
      return false;
    }
    Wire remote{};
    if (!control.RecvAll(&remote, sizeof(remote), error)) {
      return false;
    }
    if (remote.magic != kWireMagic || remote.version != kWireVersion ||
        remote.world_size != config_.world_size ||
        remote.rank != 1U - config_.rank || remote.qp_num == 0 ||
        remote.port_num == 0 || remote.link_layer != local.link_layer ||
        remote.mtu < IBV_MTU_256 || remote.mtu > IBV_MTU_4096 ||
        (gpu_windows_
             ? remote.recv_address != 0 || remote.recv_rkey != 0 ||
                   std::any_of(std::begin(remote.gpu_recv_address),
                               std::end(remote.gpu_recv_address),
                               [](std::uint64_t address) {
                                 return address == 0;
                               }) ||
                   std::any_of(std::begin(remote.gpu_recv_rkey),
                               std::end(remote.gpu_recv_rkey),
                               [](std::uint32_t rkey) { return rkey == 0; })
             : remote.recv_address != kRecvAddress || remote.recv_rkey == 0)) {
      SetError(error, "verbs bootstrap metadata is invalid");
      return false;
    }

    const auto mtu = static_cast<ibv_mtu>(std::min(
        static_cast<unsigned>(local.mtu), static_cast<unsigned>(remote.mtu)));
    mtu_ = mtu;
    attr = {};
    attr.qp_state = IBV_QPS_RTR;
    attr.path_mtu = mtu;
    attr.dest_qp_num = remote.qp_num;
    attr.rq_psn = 0;
    attr.max_dest_rd_atomic = 1;
    attr.min_rnr_timer = 12;
    attr.ah_attr.dlid = remote.lid;
    // RoCE v2 is routed over UDP/IP; InfiniBand stays within the subnet.
    attr.ah_attr.grh.hop_limit =
        link_layer_ == IBV_LINK_LAYER_ETHERNET ? 64 : 1;
    attr.ah_attr.grh.sgid_index = local.gid_index;
    attr.ah_attr.is_global = 1;
    attr.ah_attr.port_num = Port();
    std::memcpy(&attr.ah_attr.grh.dgid, &remote.sgid, sizeof(remote.sgid));
    if (ibv_modify_qp(qp_, &attr,
                      IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                          IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                          IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) !=
        0) {
      SetError(error, "ibv_modify_qp RTR failed");
      return false;
    }
    attr = {};
    attr.qp_state = IBV_QPS_RTS;
    attr.sq_psn = 0;
    attr.timeout = 14;
    attr.retry_cnt = 7;
    attr.rnr_retry = 7;
    attr.max_rd_atomic = 1;
    if (ibv_modify_qp(qp_, &attr,
                      IBV_QP_STATE | IBV_QP_SQ_PSN | IBV_QP_TIMEOUT |
                          IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                          IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
      SetError(error, "ibv_modify_qp RTS failed");
      return false;
    }
    remote_recv_address_ = remote.recv_address;
    remote_recv_rkey_ = remote.recv_rkey;
    for (std::size_t i = 0; i < kWindows; ++i) {
      remote_gpu_recv_address_[i] = remote.gpu_recv_address[i];
      remote_gpu_recv_rkey_[i] = remote.gpu_recv_rkey[i];
    }
    // Each exchange consumes a posted receive: a generic one for a write with
    // immediate data, or its own window's. Post them before the peer can be
    // told this rank is ready; every window is free before the first one.
    if (gpu_windows_) {
      while (next_window_receive_ < kWindows) {
        if (!PostWindowReceive(next_window_receive_, error)) {
          return false;
        }
        ++next_window_receive_;
      }
    } else {
      for (std::uint32_t i = 0; i < kPostedReceives; ++i) {
        if (!PostReceive(error)) {
          return false;
        }
      }
    }
    const std::uint32_t ready = kReadyMagic;
    std::uint32_t peer_ready = 0;
    if (!control.SendAll(&ready, sizeof(ready), error) ||
        !control.RecvAll(&peer_ready, sizeof(peer_ready), error) ||
        peer_ready != kReadyMagic) {
      SetError(error, "verbs post-RTS readiness exchange failed");
      return false;
    }
    control_ = std::make_unique<Socket>(std::move(control));
    return true;
  }

  [[nodiscard]] std::uint32_t rank() const noexcept override {
    return config_.rank;
  }
  [[nodiscard]] std::uint32_t world_size() const noexcept override {
    return config_.world_size;
  }
  [[nodiscard]] int device_index() const noexcept override {
    return static_cast<int>(config_.device_index);
  }
  [[nodiscard]] std::size_t MaxPartialBytes() const noexcept override {
    return kWindowBytes - data_offset_ - kSumTrailerBytes;
  }
  [[nodiscard]] std::string Describe() const override {
    return "rdma_device=" + device_name_ +
           " port=" + std::to_string(config_.rdma_port) + " link=" +
           (link_layer_ == IBV_LINK_LAYER_ETHERNET ? "roce_v2" : "infiniband") +
           " gid_index=" + std::to_string(gid_index_) +
           " mtu=" + std::to_string(128U << static_cast<unsigned>(mtu_)) +
           (gpu_send_mode_
                ? std::string(" windows=device_send")
                : gpu_windows_ ? " windows=gpu_send"
                               : " windows=host_write" +
                                     (gpu_unavailable_.empty()
                                          ? std::string()
                                          : " (" + gpu_unavailable_ + ")")) +
           (max_inline_data_ != 0U
                ? " max_inline_data=" + std::to_string(max_inline_data_)
                : std::string());
  }

  [[nodiscard]] bool BeginOperation(std::uint64_t scope_id,
                                    std::string* error) override {
    std::lock_guard lock(mutex_);
    if (qp_ == nullptr || control_ == nullptr) {
      SetError(error, "verbs communicator is not initialized");
      return false;
    }
    if (poisoned_) {
      PoisonedError(error);
      return false;
    }
    if (bound_scope_.has_value()) {
      Poison(error, "another verbs operation scope is already bound");
      return false;
    }
    scope_lengths_.Reset();
    bound_scope_ = scope_id;
    return true;
  }

  [[nodiscard]] bool EndOperation(std::uint64_t scope_id,
                                  std::string* error) override {
    std::lock_guard lock(mutex_);
    if (poisoned_) {
      PoisonedError(error);
      return false;
    }
    if (!bound_scope_.has_value()) {
      SetError(error, "verbs operation scope is not bound");
      return false;
    }
    if (*bound_scope_ != scope_id) {
      Poison(error, "verbs operation scope end mismatch: bound=" +
                        std::to_string(*bound_scope_) +
                        " requested=" + std::to_string(scope_id));
      return false;
    }
    if (started_ != 0 || queued_ != 0) {
      Poison(error, "verbs operation scope ended with exchanges in flight");
      return false;
    }
    scope_lengths_.Reset();
    bound_scope_.reset();
    return true;
  }

  [[nodiscard]] const float* ExchangePartial(const float* data,
                                             std::size_t bytes,
                                             hipStream_t stream,
                                             std::string* error) override {
    std::lock_guard lock(mutex_);
    if (!CheckExchange(data, bytes, error)) {
      return nullptr;
    }
    if (started_ != 0 || queued_ != 0) {
      Poison(error, "verbs exchange started with overlapped ones in flight");
      return nullptr;
    }
    // Synchronizing retires this rank's adds of earlier exchanges, whose
    // windows the peer's next writes reuse.
    if (bytes != 0 && (hipStreamSynchronize(stream) != hipSuccess ||
                       hipMemcpy(SendWindow(next_operation_) + data_offset_,
                                 data, bytes, StagingKind()) != hipSuccess)) {
      Poison(error, "HIP all-reduce staging failed");
      return nullptr;
    }
    if (bytes != 0 && stream == nullptr) {
      unretired_queued_adds_.store(false, std::memory_order_release);
    }
    std::string transfer_error;
    const float* peer =
        Transfer(*bound_scope_, next_operation_, bytes, &transfer_error);
    if (peer == nullptr) {
      Poison(error, std::move(transfer_error));
      return nullptr;
    }
    ++next_operation_;
    return peer;
  }

  [[nodiscard]] bool StartPartial(const float* data, std::size_t bytes,
                                  hipStream_t stream,
                                  std::string* error) override {
    std::lock_guard lock(mutex_);
    if (!CheckExchange(data, bytes, error)) {
      return false;
    }
    if (started_ == kStartedExchanges) {
      Poison(error, "too many overlapped verbs exchanges in flight");
      return false;
    }
    if (std::string worker_error; !StartWorker(&worker_error)) {
      Poison(error, std::move(worker_error));
      return false;
    }
    // At most kStartedExchanges are in flight, so the exchange that last used
    // this event has finished and the worker no longer waits on it.
    const std::uint64_t operation_id = next_operation_;
    hipEvent_t ready = ready_events_[operation_id % kStartedExchanges];
    if (hipEventRecord(ready, stream) != hipSuccess) {
      Poison(error, "overlapped exchange event record failed");
      return false;
    }
    {
      std::lock_guard jobs(jobs_mutex_);
      jobs_.push_back({.ready = ready,
                       .data = data,
                       .bytes = bytes,
                       .scope_id = *bound_scope_,
                       .operation_id = operation_id});
      // Mirrors QueuePartial: Work() retires the count when it pops the job, so
      // a start that skipped this would underflow jobs_pending_ to UINT64_MAX
      // and cause Work() to bypass the spin window and sleep on every collective
      // after EncodeTp2.
      jobs_pending_.fetch_add(1, std::memory_order_release);
    }
    ++next_operation_;
    ++started_;
    jobs_ready_.notify_one();
    return true;
  }

  [[nodiscard]] const float* FinishPartial(std::size_t bytes,
                                           std::string* error) override {
    {
      std::lock_guard lock(mutex_);
      if (started_ == 0) {
        Poison(error, "no overlapped verbs exchange is in flight");
        return nullptr;
      }
    }
    Finished finished;
    {
      std::unique_lock jobs(jobs_mutex_);
      finished_ready_.wait(jobs, [this] { return !finished_.empty(); });
      finished = std::move(finished_.front());
      finished_.pop_front();
    }
    std::lock_guard lock(mutex_);
    --started_;
    if (finished.peer != nullptr && finished.bytes != bytes) {
      finished.peer = nullptr;
      finished.error = "overlapped verbs exchange size mismatch";
    }
    if (finished.peer == nullptr) {
      Poison(error, finished.error);
    } else {
      unretired_queued_adds_.store(true, std::memory_order_release);
    }
    return finished.peer;
  }

  [[nodiscard]] bool QueuePartial(std::size_t bytes, QueuedPartial* partial,
                                  std::string* error) override {
    std::lock_guard lock(mutex_);
    ArmTrace();
    if (!CheckExchange(static_cast<const float*>(send_device_), bytes, error)) {
      return false;
    }
    if (started_ != 0 || queued_ == kQueuedExchanges) {
      Poison(error, "verbs exchange queued with too many in flight");
      return false;
    }
    if (std::string worker_error; !StartWorker(&worker_error)) {
      Poison(error, std::move(worker_error));
      return false;
    }
    const std::uint64_t operation_id = next_operation_;
    auto* flags = static_cast<std::uint8_t*>(flags_device_);
    *partial = {
        .send = reinterpret_cast<float*>(SendDeviceWindow(operation_id) +
                                         data_offset_),
        .peer = reinterpret_cast<const float*>(RecvDeviceWindow(operation_id) +
                                               data_offset_),
        .ready = reinterpret_cast<std::uint64_t*>(flags + kReadyOffset),
        .arrived =
            reinterpret_cast<const std::uint64_t*>(flags + kArrivedOffset),
        // Flags start at zero, so exchange k publishes k + 1.
        .value = operation_id + 1,
        .arrivals = static_cast<std::uint32_t*>(arrivals_),
        .timed_out = reinterpret_cast<std::uint32_t*>(flags + kTimedOutOffset),
        .wait_ticks = wait_ticks_,
    };
    {
      std::lock_guard jobs(jobs_mutex_);
      jobs_.push_back({.bytes = bytes,
                       .scope_id = *bound_scope_,
                       .operation_id = operation_id,
                       .queued = true,
                       .queued_at = std::chrono::steady_clock::now()});
      jobs_pending_.fetch_add(1, std::memory_order_release);
    }
    ++next_operation_;
    ++queued_;
    unretired_queued_adds_.store(true, std::memory_order_release);
    jobs_ready_.notify_one();
    return true;
  }

  [[nodiscard]] bool AllReduceHost(float* host_data, std::size_t count,
                                   hipStream_t drain_stream,
                                   std::string* error) override {
    constexpr std::size_t kStep43MaxHostArFloats = 4096U;
    RefreshStep43TogglesIfDue();
    if (host_data == nullptr || count == 0 ||
        count > kStep43MaxHostArFloats || gpu_windows_ ||
        !host_ar_enabled_.load(std::memory_order_relaxed)) {
      return false;
    }
    if (drain_stream != nullptr &&
        hipStreamSynchronize(drain_stream) != hipSuccess) {
      SetError(error, "HIP host all-reduce stream drain failed");
      return false;
    }
    if (queued_.load(std::memory_order_acquire) != 0 ||
        unretired_queued_adds_.load(std::memory_order_acquire)) {
      if (hipStreamSynchronize(nullptr) != hipSuccess) {
        SetError(error, "HIP host all-reduce queue drain failed");
        return false;
      }
      const auto spin_until =
          std::chrono::steady_clock::now() + kExchangeSpinWindow;
      std::uint32_t spins = 0;
      while (queued_.load(std::memory_order_acquire) != 0 &&
             std::chrono::steady_clock::now() < spin_until) {
        SpinPause(&spins, spin_yield_mask_.load(std::memory_order_relaxed));
      }
      if (queued_.load(std::memory_order_acquire) == 0) {
        unretired_queued_adds_.store(false, std::memory_order_release);
      }
    }
    std::lock_guard lock(mutex_);
    if (qp_ == nullptr) {
      SetError(error, "verbs communicator is not initialized");
      return false;
    }
    if (control_ == nullptr) {
      SetError(error, "verbs control channel is not initialized");
      return false;
    }
    if (poisoned_) {
      PoisonedError(error);
      return false;
    }
    if (!bound_scope_.has_value()) {
      SetError(error, "verbs collective has no bound operation scope");
      return false;
    }
    if (started_ != 0 || queued_.load(std::memory_order_acquire) != 0) {
      return false;
    }
    const std::size_t bytes = count * sizeof(float);
    if (!CheckExchange(host_data, bytes, error)) {
      return false;
    }
    const std::uint64_t op = next_operation_;
    std::uint8_t* send_payload = SendWindow(op) + data_offset_;
    std::memcpy(send_payload, host_data, bytes);
    step41::WriteHostStageSums(
        host_data, count, op + 1U,
        reinterpret_cast<std::uint32_t*>(send_payload + bytes),
        full_trailer_.load(std::memory_order_relaxed),
        kSumTrailerBytes / sizeof(std::uint32_t));
    std::string transfer_error;
    const float* peer = Transfer(*bound_scope_, op, bytes, &transfer_error);
    if (peer == nullptr) {
      Poison(error, std::move(transfer_error));
      return false;
    }
    const auto* peer_sums = reinterpret_cast<const std::uint32_t*>(
        reinterpret_cast<const std::uint8_t*>(peer) + bytes);
    bool verified = false;
    for (int tries = 0; tries < 65536; ++tries) {
      if (step41::VerifyHostStageSums(peer, count, op + 1U, peer_sums)) {
        verified = true;
        break;
      }
      CpuRelax();
    }
    if (!verified) {
      Poison(error, "verbs host all-reduce checksum mismatch");
      return false;
    }
    for (std::size_t i = 0; i < count; ++i) {
      host_data[i] += peer[i];
    }
    ++next_operation_;
    return true;
  }

  void RefreshStep43TogglesIfDue() {
    const std::int64_t now_ns = static_cast<std::int64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
    std::int64_t last = last_step43_ns_.load(std::memory_order_relaxed);
    if (last != 0 && now_ns - last < 250'000'000LL) {
      return;
    }
    if (!last_step43_ns_.compare_exchange_strong(
            last, now_ns, std::memory_order_relaxed)) {
      return;
    }
    const bool rdma = Step43RdmaEnabled();
    spin_yield_mask_.store(rdma ? 511U : 63U, std::memory_order_relaxed);
    host_ar_enabled_.store(Step43HostArEnabled(), std::memory_order_relaxed);
  }

  /// While /tmp/hy4-ar-trace holds a positive count (read at most every
  /// quarter second), reports the host timing of that many queued exchanges.
  /// /tmp/hy4-ar-spin-us in the same pass sets the job poll window.
  void ArmTrace() {
    const auto now = std::chrono::steady_clock::now();
    if (now - trace_read_ < std::chrono::milliseconds(250)) return;
    trace_read_ = now;
    if (std::FILE* f = std::fopen("/tmp/hy4-ar-trace", "r")) {
      long long value = 0;
      const bool read = std::fscanf(f, "%lld", &value) == 1;
      std::fclose(f);
      if (read && value > 0) {
        trace_left_.store(value, std::memory_order_relaxed);
      }
    }
    if (std::FILE* f = std::fopen("/tmp/hy4-ar-spin-us", "r")) {
      int value = 0;
      const bool read = std::fscanf(f, "%d", &value) == 1;
      std::fclose(f);
      if (read && value >= 0) {
        job_spin_us_.store(value, std::memory_order_relaxed);
      }
    } else if (std::getenv("GUFO_AR_SPIN_US") == nullptr) {
      auto env_disabled = [](const char* name) {
        const char* v = std::getenv(name);
        return v != nullptr && v[0] != '\0' && v[0] != '0';
      };
      const bool step21_rdma_off =
          env_disabled("HY4_NO_STEP21") || env_disabled("HY4_NO_STEP21_RDMA") ||
          ::access("/tmp/hy4-no-step21", F_OK) == 0 ||
          ::access("/tmp/hy4-no-step21-rdma", F_OK) == 0;
      job_spin_us_.store(step21_rdma_off ? 0 : 2000, std::memory_order_relaxed);
    }
    full_trailer_.store(
        std::getenv("HY4_AR_FULL_TRAILER") != nullptr ||
            ::access("/tmp/hy4-ar-full-trailer", F_OK) == 0,
        std::memory_order_relaxed);
    const bool step43_rdma = Step43RdmaEnabled();
    spin_yield_mask_.store(step43_rdma ? 511U : 63U,
                           std::memory_order_relaxed);
    host_ar_enabled_.store(Step43HostArEnabled(), std::memory_order_relaxed);
    last_step43_ns_.store(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            now.time_since_epoch())
            .count(),
        std::memory_order_relaxed);
  }

  [[nodiscard]] bool CheckQueued(std::string* error) override {
    std::lock_guard lock(mutex_);
    if (!poisoned_ &&
        Flag<std::uint32_t>(kTimedOutOffset).load(std::memory_order_acquire) !=
            0) {
      poisoned_ = true;
      if (first_error_.empty()) {
        first_error_ = "a GPU wait for a queued verbs exchange timed out";
      }
    }
    if (poisoned_) {
      PoisonedError(error);
      return false;
    }
    return true;
  }

private:
  struct Job {
    hipEvent_t ready{nullptr};
    const float* data{nullptr};
    std::size_t bytes{0};
    std::uint64_t scope_id{0};
    std::uint64_t operation_id{0};
    /// A QueuePartial exchange: the GPU stages it and waits for it.
    bool queued{false};
    std::chrono::steady_clock::time_point queued_at{};
  };
  struct Finished {
    const float* peer{nullptr};
    std::size_t bytes{0};
    std::string error;
  };

  [[nodiscard]] std::uint8_t Port() const noexcept {
    return static_cast<std::uint8_t>(config_.rdma_port);
  }

  /// Opens the configured RDMA device, or the host's only one.
  [[nodiscard]] bool OpenDevice(std::string* error) {
    int count = 0;
    ibv_device** devices = ibv_get_device_list(&count);
    ibv_device* chosen = nullptr;
    std::string names;
    for (int i = 0; devices != nullptr && i < count; ++i) {
      const std::string name = ibv_get_device_name(devices[i]);
      names += (names.empty() ? "" : ", ") + name;
      if (name == config_.rdma_device ||
          (config_.rdma_device.empty() && count == 1)) {
        chosen = devices[i];
      }
    }
    if (chosen != nullptr) {
      device_name_ = ibv_get_device_name(chosen);
      context_ = ibv_open_device(chosen);
    }
    if (devices != nullptr) {
      ibv_free_device_list(devices);
    }
    if (names.empty()) {
      SetError(error, "no RDMA device");
    } else if (chosen == nullptr) {
      SetError(error, config_.rdma_device.empty()
                          ? "several RDMA devices (" + names +
                                "): choose one with --tp-rdma-device"
                          : "RDMA device " + config_.rdma_device +
                                " not found (have " + names + ")");
    } else if (context_ == nullptr) {
      SetError(error, "ibv_open_device failed");
    }
    return context_ != nullptr;
  }

  /// Reads GID table entry `index`; false for an unset one.
  [[nodiscard]] bool GidEntry(std::uint32_t index,
                              distributed::RdmaGidEntry* entry) const {
    ibv_gid_entry gid{};
    if (ibv_query_gid_ex(context_, Port(), index, &gid, 0) != 0) {
      return false;
    }
    entry->index = index;
    entry->type = gid.gid_type == IBV_GID_TYPE_ROCE_V2
                      ? distributed::RdmaGidType::kRoceV2
                  : gid.gid_type == IBV_GID_TYPE_ROCE_V1
                      ? distributed::RdmaGidType::kRoceV1
                      : distributed::RdmaGidType::kInfiniBand;
    std::memcpy(entry->gid.data(), gid.gid.raw, entry->gid.size());
    return true;
  }

  /// Chooses the GID: the configured one, else 0 on InfiniBand and the port's
  /// RoCE v2 GID on RoCE. RoCE uses only RoCE v2.
  [[nodiscard]] bool SelectGid(const ibv_port_attr& port, std::string* error) {
    const bool roce = port.link_layer == IBV_LINK_LAYER_ETHERNET;
    std::uint32_t index = config_.gid_index.value_or(0);
    if (roce && !config_.gid_index.has_value()) {
      std::vector<distributed::RdmaGidEntry> entries;
      for (int i = 0; i < port.gid_tbl_len; ++i) {
        distributed::RdmaGidEntry entry;
        if (GidEntry(static_cast<std::uint32_t>(i), &entry)) {
          entries.push_back(entry);
        }
      }
      const auto chosen = distributed::SelectRoceV2Gid(entries, error);
      if (!chosen.has_value()) {
        return false;
      }
      index = *chosen;
    } else if (roce) {
      distributed::RdmaGidEntry entry;
      if (!GidEntry(index, &entry) ||
          entry.type != distributed::RdmaGidType::kRoceV2) {
        SetError(error, "GID " + std::to_string(index) +
                            " is not a RoCE v2 GID of the RDMA port");
        return false;
      }
    }
    if (ibv_query_gid(context_, Port(), static_cast<int>(index),
                      &local_sgid_) != 0) {
      SetError(error, "ibv_query_gid failed");
      return false;
    }
    gid_index_ = static_cast<std::uint8_t>(index);
    return true;
  }

  /// Poisons the communicator under `mutex_`, keeping the first failure so
  /// later calls report why the sequence cannot continue.
  void Poison(std::string* error, std::string message) {
    poisoned_ = true;
    if (first_error_.empty()) {
      first_error_ = message;
    }
    SetError(error, std::move(message));
  }

  /// Reports a call on the poisoned communicator, under `mutex_`.
  void PoisonedError(std::string* error) const {
    SetError(error, first_error_.empty()
                        ? "verbs communicator is poisoned"
                        : "verbs communicator is poisoned: " + first_error_);
  }

  /// Validates an exchange of `bytes` at `data` under `mutex_`, poisoning the
  /// communicator when the sequence cannot continue.
  [[nodiscard]] bool CheckExchange(const float* data, std::size_t bytes,
                                   std::string* error) {
    if (qp_ == nullptr) {
      SetError(error, "verbs communicator is not initialized");
      return false;
    }
    if (control_ == nullptr) {
      SetError(error, "verbs control channel is not initialized");
      return false;
    }
    if (poisoned_) {
      PoisonedError(error);
      return false;
    }
    if (!bound_scope_.has_value()) {
      Poison(error, "verbs collective has no bound operation scope");
      return false;
    }
    if (bytes % sizeof(float) != 0 || (bytes != 0 && data == nullptr)) {
      Poison(error, "all-reduce buffer is invalid");
      return false;
    }
    if (next_operation_ == std::numeric_limits<std::uint64_t>::max()) {
      Poison(error, "verbs collective operation sequence exhausted");
      return false;
    }
    if (bytes > kWindowBytes - data_offset_ - kSumTrailerBytes) {
      Poison(error, "all-reduce payload of " + std::to_string(bytes) +
                        " bytes exceeds the receive window of " +
                        std::to_string(kWindowBytes - data_offset_ -
                                       kSumTrailerBytes));
      return false;
    }
    return true;
  }

  /// The send window of `operation_id`: host memory, or device memory with
  /// device windows. StagingKind() copies a device partial into it.
  [[nodiscard]] std::uint8_t* SendWindow(std::uint64_t operation_id) const {
    return gpu_windows_ ? send_gpu_.Device(operation_id)
                        : static_cast<std::uint8_t*>(send_buffer_) +
                              (operation_id % kWindows) * kWindowBytes;
  }
  /// The device addresses of `operation_id`'s send and receive windows.
  [[nodiscard]] std::uint8_t* SendDeviceWindow(
      std::uint64_t operation_id) const {
    return gpu_windows_ ? send_gpu_.Device(operation_id)
                        : static_cast<std::uint8_t*>(send_device_) +
                              (operation_id % kWindows) * kWindowBytes;
  }
  [[nodiscard]] std::uint8_t* RecvDeviceWindow(
      std::uint64_t operation_id) const {
    return gpu_windows_ ? recv_gpu_.Device(operation_id)
                        : static_cast<std::uint8_t*>(recv_device_) +
                              (operation_id % kWindows) * kWindowBytes;
  }
  [[nodiscard]] hipMemcpyKind StagingKind() const noexcept {
    return gpu_windows_ ? hipMemcpyDeviceToDevice : hipMemcpyDeviceToHost;
  }

  /// Maps and registers the host windows, used without device windows.
  [[nodiscard]] bool SetupHostWindows(std::string* error) {
    if (!MapFixedBuffer(kSendAddress, kBufferBytes, &send_buffer_, error)) {
      return false;
    }
    send_registered_ = true;
    if (!MapFixedBuffer(kRecvAddress, kBufferBytes, &recv_buffer_, error)) {
      return false;
    }
    recv_registered_ = true;
    // The GPU stages queued partials straight into the send windows and adds
    // the peer's partial straight from the receive windows. That read relies
    // on platform coherence: on these APU hosts the GPU sees the NIC's DMA
    // into pinned host memory through the registered mapping with no explicit
    // invalidation (qualified runs agree token-for-token across the ranks).
    // A GPU that caches host mappings would need coherent windows here, as
    // the flags request explicitly.
    if (hipHostGetDevicePointer(&send_device_, send_buffer_, 0) != hipSuccess ||
        send_device_ == nullptr ||
        hipHostGetDevicePointer(&recv_device_, recv_buffer_, 0) != hipSuccess ||
        recv_device_ == nullptr) {
      SetError(error, "exchange windows have no device mapping");
      return false;
    }
    send_mr_ = ibv_reg_mr(pd_, send_buffer_, kBufferBytes, kMemoryAccessFlags);
    recv_mr_ = ibv_reg_mr(pd_, recv_buffer_, kBufferBytes, kMemoryAccessFlags);
    if (send_mr_ == nullptr || recv_mr_ == nullptr) {
      SetError(error, "ibv_reg_mr for verbs buffers failed");
      return false;
    }
    return true;
  }

  template<typename T>
  [[nodiscard]] std::atomic_ref<T> Flag(std::size_t offset) const {
    return std::atomic_ref<T>(
        *reinterpret_cast<T*>(static_cast<std::uint8_t*>(flags_) + offset));
  }

  /// Waits until the GPU has published the partial of queued exchange
  /// `value - 1`: spins briefly, then polls.
  [[nodiscard]] bool WaitReady(std::uint64_t value, std::string* error) {
    const auto start = std::chrono::steady_clock::now();
    const auto spin_deadline = start + kExchangeSpinWindow;
    const auto deadline = start + kExchangeTimeout;
    std::uint32_t spins = 0;
    while (Flag<std::uint64_t>(kReadyOffset).load(std::memory_order_acquire) <
           value) {
      if (stopping_.load(std::memory_order_relaxed)) {
        SetError(error, "verbs communicator stopped");
        return false;
      }
      const auto now = std::chrono::steady_clock::now();
      if (now >= deadline) {
        SetError(error, "verbs exchange timed out waiting for the GPU");
        return false;
      }
      if (now >= spin_deadline) {
        std::this_thread::sleep_for(std::chrono::microseconds(20));
      } else {
        SpinPause(&spins, spin_yield_mask_.load(std::memory_order_relaxed));
      }
    }
    return true;
  }

  /// Writes the header and the partial staged in the send window into the
  /// peer's window for `operation_id`, and waits for the peer's write of the
  /// same exchange. The write's immediate data is the readiness signal, so no
  /// round trip precedes it. The peer is done with that window: it wrote the
  /// previous exchange only after its partial of that exchange was ready,
  /// which follows its add of the exchange three before this one (see
  /// Communicator). Returns the peer's partial on the GPU, or null.
  [[nodiscard]] const float* Transfer(std::uint64_t scope_id,
                                      std::uint64_t operation_id,
                                      std::size_t bytes, std::string* error) {
    const std::size_t window = (operation_id % kWindows) * kWindowBytes;
    if (gpu_windows_) {
      return TransferWindow(scope_id, operation_id, bytes, error);
    }
    const CollectiveHeader outgoing{
        .scope_id = scope_id,
        .operation_id = operation_id,
        .bytes = bytes,
    };
    std::uint8_t* send = SendWindow(operation_id);
    std::memcpy(send, &outgoing, sizeof(outgoing));
    const std::size_t trailer =
        full_trailer_.load(std::memory_order_relaxed) ? kSumTrailerBytes
                                                      : SumTrailerBytes(bytes);
    ibv_sge sge{};
    sge.addr = reinterpret_cast<std::uint64_t>(send);
    sge.length = static_cast<unsigned>(kDataOffset + bytes + trailer);
    sge.lkey = send_mr_->lkey;
    ibv_send_wr wr{};
    wr.wr_id = kWriteTag | operation_id;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.send_flags = IBV_SEND_SIGNALED;
    if (max_inline_data_ != 0U && sge.length <= max_inline_data_) {
      wr.send_flags |= IBV_SEND_INLINE;
    }
    wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
    wr.imm_data = htonl(static_cast<std::uint32_t>(operation_id));
    wr.wr.rdma.remote_addr = remote_recv_address_ + window;
    wr.wr.rdma.rkey = remote_recv_rkey_;
    ibv_send_wr* bad = nullptr;
    if (ibv_post_send(qp_, &wr, &bad) != 0) {
      SetError(error, "ibv_post_send failed");
      return nullptr;
    }
    if (!WaitForExchange(operation_id, ExpectedReceive{}, error)) {
      return nullptr;
    }
    CollectiveHeader incoming{};
    std::memcpy(&incoming,
                static_cast<const std::uint8_t*>(recv_buffer_) + window,
                sizeof(incoming));
    if (incoming.magic != kCollectiveMagic ||
        incoming.version != kCollectiveVersion ||
        incoming.scope_id != outgoing.scope_id ||
        incoming.operation_id != outgoing.operation_id ||
        incoming.bytes != bytes) {
      if (error != nullptr) {
        *error = "verbs collective identity or size mismatch: outgoing=" +
                 std::to_string(outgoing.scope_id) + "/" +
                 std::to_string(outgoing.operation_id) + "/" +
                 std::to_string(outgoing.bytes) +
                 " incoming=" + std::to_string(incoming.scope_id) + "/" +
                 std::to_string(incoming.operation_id) + "/" +
                 std::to_string(incoming.bytes);
      }
      return nullptr;
    }
    return reinterpret_cast<const float*>(RecvDeviceWindow(operation_id) +
                                          kDataOffset);
  }

  /// Transfer with device windows: one SEND_WITH_IMM of the staged partial
  /// into the peer's posted window for `operation_id`. Its immediate names the
  /// scope and exchange and its length the size, so the CPU never touches a
  /// window. Before it, the window of the exchange after this one is handed
  /// back: this partial is ready, which follows this rank's add of the
  /// exchange two before, the last one to read that window.
  [[nodiscard]] const float* TransferWindow(std::uint64_t scope_id,
                                            std::uint64_t operation_id,
                                            std::size_t bytes,
                                            std::string* error) {
    while (next_window_receive_ <= operation_id + 1) {
      if (!PostWindowReceive(next_window_receive_, error)) {
        return nullptr;
      }
      ++next_window_receive_;
    }
    const std::size_t trailer =
        full_trailer_.load(std::memory_order_relaxed) ? kSumTrailerBytes
                                                      : SumTrailerBytes(bytes);
    std::size_t length = 0;
    if (gpu_send_mode_) {
      const std::size_t wire_bytes = bytes + trailer;
      const auto length_scope =
          static_cast<std::uint8_t>(scope_id & 0xffU);
      length = scope_lengths_.PaddedBytes(length_scope, wire_bytes,
                                          kWindowBytes);
    } else {
      length =
          (bytes + trailer + kGpuLengthAlign - 1) / kGpuLengthAlign *
          kGpuLengthAlign;
    }
    ibv_sge sge{};
    sge.addr = reinterpret_cast<std::uint64_t>(SendWindow(operation_id));
    sge.length = static_cast<std::uint32_t>(length);
    sge.lkey = send_gpu_.Lkey(operation_id);
    const std::size_t window = operation_id % kWindows;
    ibv_send_wr wr{};
    wr.wr_id = kWriteTag | operation_id;
    wr.sg_list = length != 0 ? &sge : nullptr;
    wr.num_sge = length != 0 ? 1 : 0;
    wr.send_flags = IBV_SEND_SIGNALED;
    wr.imm_data = htonl(ExchangeImmediate(scope_id, operation_id));
    if (gpu_send_mode_) {
      wr.opcode = IBV_WR_SEND_WITH_IMM;
    } else {
      wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
      wr.wr.rdma.remote_addr = remote_gpu_recv_address_[window];
      wr.wr.rdma.rkey = remote_gpu_recv_rkey_[window];
    }
    ibv_send_wr* bad = nullptr;
    if (ibv_post_send(qp_, &wr, &bad) != 0) {
      SetError(error, "ibv_post_send failed");
      return nullptr;
    }
    const ExpectedReceive expected{
        .immediate = ExchangeImmediate(scope_id, operation_id),
        .length = static_cast<std::uint32_t>(length),
        .window = true,
        .write_window = !gpu_send_mode_};
    if (!WaitForExchange(operation_id, expected, error)) {
      return nullptr;
    }
    return reinterpret_cast<const float*>(RecvDeviceWindow(operation_id));
  }

  /// Starts the thread that runs overlapped exchanges, under `mutex_`.
  [[nodiscard]] bool StartWorker(std::string* error) {
    if (worker_.joinable()) {
      return true;
    }
    if (copy_stream_ == nullptr &&
        hipStreamCreateWithFlags(&copy_stream_, hipStreamNonBlocking) !=
            hipSuccess) {
      copy_stream_ = nullptr;
      SetError(error, "overlapped exchange stream creation failed");
      return false;
    }
    for (hipEvent_t& event : ready_events_) {
      if (event == nullptr &&
          hipEventCreateWithFlags(&event, hipEventDisableTiming) !=
              hipSuccess) {
        event = nullptr;
        SetError(error, "overlapped exchange event creation failed");
        return false;
      }
    }
    try {
      worker_ = std::thread([this] { Work(); });
    } catch (const std::system_error&) {
      SetError(error, "overlapped exchange thread creation failed");
      return false;
    }
    return true;
  }

  /// Runs exchanges in order. A started exchange's staging copy runs on a
  /// stream of its own, which waits for the partial without waiting for the
  /// work queued behind it; a queued exchange's GPU stages it and publishes
  /// it, and learns of its arrival through the arrived flag.
  void Work() {
    const bool device =
        hipSetDevice(static_cast<int>(config_.device_index)) == hipSuccess;
    for (;;) {
      const auto spin_us = job_spin_us_.load(std::memory_order_relaxed);
      if (spin_us > 0) {
        const auto spin_until =
            std::chrono::steady_clock::now() + std::chrono::microseconds(spin_us);
        std::uint32_t spins = 0;
        while (jobs_pending_.load(std::memory_order_acquire) == 0 &&
               !stopping_.load(std::memory_order_relaxed) &&
               std::chrono::steady_clock::now() < spin_until) {
          SpinPause(&spins, spin_yield_mask_.load(std::memory_order_relaxed));
        }
      }
      Job job;
      {
        std::unique_lock jobs(jobs_mutex_);
        jobs_ready_.wait(jobs, [this] {
          return stopping_.load(std::memory_order_relaxed) || !jobs_.empty();
        });
        if (stopping_.load(std::memory_order_relaxed)) {
          return;
        }
        job = jobs_.front();
        jobs_.pop_front();
        jobs_pending_.fetch_sub(1, std::memory_order_release);
      }
      const auto woke = std::chrono::steady_clock::now();
      Finished finished{.bytes = job.bytes};
      std::string poisoned;
      if (poisoned_.load(std::memory_order_acquire)) {
        std::lock_guard lock(mutex_);
        if (poisoned_.load(std::memory_order_relaxed)) {
          PoisonedError(&poisoned);
        }
      }
      if (!poisoned.empty()) {
        finished.error = std::move(poisoned);
      } else if (job.queued) {
        const bool trace =
            trace_left_.fetch_sub(1, std::memory_order_relaxed) > 0;
        if (WaitReady(job.operation_id + 1, &finished.error)) {
          const auto staged = std::chrono::steady_clock::now();
          finished.peer = Transfer(job.scope_id, job.operation_id, job.bytes,
                                   &finished.error);
          if (trace) {
            const auto done = std::chrono::steady_clock::now();
            const auto us = [](auto from, auto to) {
              return std::chrono::duration<double, std::micro>(to - from)
                  .count();
            };
            std::fprintf(stderr,
                         "[ar-trace] op=%llu bytes=%zu wake=%.1f staged=%.1f "
                         "transfer=%.1f us\n",
                         static_cast<unsigned long long>(job.operation_id),
                         job.bytes, us(job.queued_at, woke), us(woke, staged),
                         us(staged, done));
          }
        }
      } else if (!device ||
                 hipStreamWaitEvent(copy_stream_, job.ready, 0) != hipSuccess ||
                 (job.bytes != 0 &&
                  hipMemcpyAsync(SendWindow(job.operation_id) + data_offset_,
                                 job.data, job.bytes, StagingKind(),
                                 copy_stream_) != hipSuccess) ||
                 hipStreamSynchronize(copy_stream_) != hipSuccess) {
        finished.error = "HIP overlapped staging failed";
      } else {
        finished.peer = Transfer(job.scope_id, job.operation_id, job.bytes,
                                 &finished.error);
      }
      const bool failed = finished.peer == nullptr;
      if (!failed && job.queued) {
        // Lock-free hot path: release queued_ before publishing kArrivedOffset
        // so the GPU spinning on hy4_wait_value wakes immediately without
        // blocking behind QueuePartial's mutex_.
        queued_.fetch_sub(1, std::memory_order_release);
        Flag<std::uint64_t>(kArrivedOffset)
            .store(job.operation_id + 1, std::memory_order_release);
        continue;
      }
      if (failed || job.queued) {
        std::lock_guard lock(mutex_);
        if (failed) {
          poisoned_.store(true, std::memory_order_release);
          if (first_error_.empty()) {
            first_error_ = finished.error;
          }
        }
        // Counted out before the GPU learns of the arrival, so a scope that
        // ends once the stream has drained finds nothing in flight.
        if (job.queued) {
          queued_.fetch_sub(1, std::memory_order_release);
        }
      }
      if (job.queued) {
        // A failure releases every wait: the stream runs to its end and the
        // caller learns of the failure from CheckQueued.
        Flag<std::uint64_t>(kArrivedOffset)
            .store(std::numeric_limits<std::uint64_t>::max(),
                   std::memory_order_release);
        continue;
      }
      {
        std::lock_guard jobs(jobs_mutex_);
        finished_.push_back(std::move(finished));
      }
      finished_ready_.notify_all();
    }
  }

  void StopWorker() noexcept {
    {
      std::lock_guard jobs(jobs_mutex_);
      stopping_.store(true, std::memory_order_relaxed);
    }
    jobs_ready_.notify_all();
    if (worker_.joinable()) {
      worker_.join();
    }
    if (flags_ != nullptr) {
      // Nothing will answer a wait still queued on a stream.
      Flag<std::uint64_t>(kArrivedOffset)
          .store(std::numeric_limits<std::uint64_t>::max(),
                 std::memory_order_release);
    }
    for (hipEvent_t& event : ready_events_) {
      if (event != nullptr) {
        (void)hipEventDestroy(event);
        event = nullptr;
      }
    }
    if (copy_stream_ != nullptr) {
      (void)hipStreamDestroy(copy_stream_);
      copy_stream_ = nullptr;
    }
  }

  [[nodiscard]] bool PostReceive(std::string* error) {
    ibv_recv_wr wr{};
    ibv_recv_wr* bad = nullptr;
    if (ibv_post_recv(qp_, &wr, &bad) != 0) {
      SetError(error, "ibv_post_recv failed");
      return false;
    }
    return true;
  }

  /// Posts the device receive window of exchange `operation_id`. Posting it
  /// hands the window to the peer, so the add of the exchange that last used
  /// it must have run.
  [[nodiscard]] bool PostWindowReceive(std::uint64_t operation_id,
                                       std::string* error) {
    ibv_sge sge{};
    sge.addr = reinterpret_cast<std::uint64_t>(recv_gpu_.Device(operation_id));
    sge.length = static_cast<std::uint32_t>(kWindowBytes);
    sge.lkey = recv_gpu_.Lkey(operation_id);
    ibv_recv_wr wr{};
    wr.wr_id = kRecvTag | operation_id;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    ibv_recv_wr* bad = nullptr;
    if (ibv_post_recv(qp_, &wr, &bad) != 0) {
      SetError(error, "ibv_post_recv for an exchange window failed");
      return false;
    }
    return true;
  }

  /// What the peer's message for an exchange must carry with device windows:
  /// its immediate and padded length. An early receive of the next exchange
  /// is held until then, as the scope's next exchange may be another
  /// request's first.
  struct ExpectedReceive {
    std::uint32_t immediate{0};
    std::uint32_t length{0};
    bool window{false};
    /// A device window exchange uses RDMA_WRITE_WITH_IMM. The receive
    /// completion then carries IMM and the send completion is a write.
    bool write_window{false};
  };

  /// Handles one completion for `operation`: this rank's write, or the peer's
  /// write for this exchange or the next one (the peer can be one ahead).
  [[nodiscard]] bool TakeCompletion(const ibv_wc& completion,
                                    std::uint64_t operation,
                                    const ExpectedReceive& expected,
                                    bool* received, std::string* error) {
    if (completion.status != IBV_WC_SUCCESS) {
      SetError(error, "verbs all-reduce completion failed with status " +
                          std::to_string(completion.status));
      return false;
    }
    const ibv_wc_opcode send_opcode =
        expected.window && !expected.write_window ? IBV_WC_SEND
                                                   : IBV_WC_RDMA_WRITE;
    if (completion.opcode == send_opcode) {
      // Sends and writes complete in order, possibly an exchange late (see
      // WaitForExchange).
      if (completion.wr_id != (kWriteTag | sends_done_) ||
          sends_done_ > operation) {
        SetError(error, "verbs send completion is out of order");
        return false;
      }
      ++sends_done_;
      return true;
    }
    if (expected.window) {
      // Receives complete in the order their windows were posted.
      const ibv_wc_opcode receive_opcode =
          expected.write_window ? IBV_WC_RECV_RDMA_WITH_IMM : IBV_WC_RECV;
      if (completion.opcode != receive_opcode ||
          (completion.wc_flags & IBV_WC_WITH_IMM) == 0) {
        SetError(error, "verbs completion has an unexpected opcode");
        return false;
      }
      const std::uint32_t imm = ntohl(completion.imm_data);
      if (completion.wr_id == (kRecvTag | operation)) {
        // A device RDMA write places its payload by remote address; some
        // providers report 0 rather than the write length in byte_len.
        if (imm != expected.immediate ||
            (!expected.write_window &&
             completion.byte_len != expected.length)) {
          SetError(error, "verbs collective identity or size mismatch at " +
                              std::to_string(operation) + ": length " +
                              std::to_string(completion.byte_len) +
                              " expected " + std::to_string(expected.length));
          return false;
        }
        *received = true;
      } else if (completion.wr_id == (kRecvTag | (operation + 1)) &&
                 !early_receive_) {
        early_receive_ = true;
        early_immediate_ = imm;
        early_length_ = completion.byte_len;
      } else {
        SetError(error, "verbs peer message is out of order");
        return false;
      }
      return true;
    }
    if (completion.opcode != IBV_WC_RECV_RDMA_WITH_IMM ||
        (completion.wc_flags & IBV_WC_WITH_IMM) == 0) {
      SetError(error, "verbs completion has an unexpected opcode");
      return false;
    }
    if (!PostReceive(error)) {
      return false;
    }
    const std::uint32_t imm = ntohl(completion.imm_data);
    if (imm == static_cast<std::uint32_t>(operation)) {
      *received = true;
    } else if (imm == static_cast<std::uint32_t>(operation + 1) &&
               !early_receive_) {
      early_receive_ = true;
    } else {
      SetError(error, "verbs peer write is out of order");
      return false;
    }
    return true;
  }

  /// Waits until the peer's write or send for this exchange has arrived and
  /// this rank's earlier ones have completed. This one's completion waits
  /// for the peer's acknowledgement or placement report, which comes after
  /// its partial; its window is reused three exchanges later, and a failure
  /// fails the next exchange. Spins briefly, then sleeps on the completion
  /// channel; a closed bootstrap socket reports a dead peer at once instead
  /// of after the transport's retries.
  [[nodiscard]] bool WaitForExchange(std::uint64_t operation,
                                     const ExpectedReceive& expected,
                                     std::string* error) {
    bool received = std::exchange(early_receive_, false);
    if (received && expected.window &&
        (early_immediate_ != expected.immediate ||
         (!expected.write_window && early_length_ != expected.length))) {
      SetError(error, "verbs collective identity or size mismatch at " +
                          std::to_string(operation) + ": length " +
                          std::to_string(early_length_) + " expected " +
                          std::to_string(expected.length));
      return false;
    }
    const auto start = std::chrono::steady_clock::now();
    const auto spin_deadline = start + kExchangeSpinWindow;
    const auto deadline = start + kExchangeTimeout;
    std::uint32_t spins = 0;
    std::array<ibv_wc, 4> completions{};
    const auto drain = [&]() -> int {
      const int n = ibv_poll_cq(cq_, static_cast<int>(completions.size()),
                                completions.data());
      if (n < 0) {
        SetError(error, "ibv_poll_cq failed");
        return -1;
      }
      for (int i = 0; i < n; ++i) {
        if (!TakeCompletion(completions[i], operation, expected, &received,
                            error)) {
          return -1;
        }
      }
      return n;
    };
    while (!(received && sends_done_ >= operation)) {
      const int n = drain();
      if (n < 0) {
        return false;
      }
      if (n > 0) {
        continue;
      }
      if (std::chrono::steady_clock::now() < spin_deadline) {
        SpinPause(&spins, spin_yield_mask_.load(std::memory_order_relaxed));
        continue;
      }
      if (completion_channel_ == nullptr) {
        if (std::chrono::steady_clock::now() >= deadline) {
          SetError(error, "verbs all-reduce timed out");
          return false;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
        continue;
      }
      // Arm, then drain once more: a completion that arrived before arming
      // raises no event.
      if (ibv_req_notify_cq(cq_, 0) != 0) {
        SetError(error, "ibv_req_notify_cq failed");
        return false;
      }
      const int late = drain();
      if (late < 0) {
        return false;
      }
      if (late > 0) {
        continue;
      }
      const auto remaining = deadline - std::chrono::steady_clock::now();
      if (remaining.count() <= 0) {
        SetError(error, "verbs all-reduce timed out");
        return false;
      }
      std::array<pollfd, 2> fds{
          pollfd{.fd = completion_channel_->fd, .events = POLLIN, .revents = 0},
          pollfd{.fd = control_->fd(), .events = POLLIN, .revents = 0}};
      const int result = ::poll(
          fds.data(), fds.size(),
          static_cast<int>(std::max<std::int64_t>(
              1,
              std::chrono::duration_cast<std::chrono::milliseconds>(remaining)
                  .count())));
      if (result < 0 && errno != EINTR) {
        SetError(error, "verbs completion poll failed");
        return false;
      }
      if (fds[1].revents != 0) {
        // The bootstrap socket carries nothing after setup; readable means
        // the peer closed or reset it.
        SetError(error, "verbs peer closed the bootstrap connection");
        return false;
      }
      if (fds[0].revents != 0) {
        ibv_cq* event_cq = nullptr;
        void* event_context = nullptr;
        if (ibv_get_cq_event(completion_channel_, &event_cq, &event_context) !=
                0 ||
            event_cq != cq_) {
          SetError(error, "verbs completion event failed");
          return false;
        }
        ibv_ack_cq_events(cq_, 1);
      }
    }
    return true;
  }

  void Cleanup() noexcept {
    // The worker uses the queue pair and buffers until it stops.
    StopWorker();
    control_.reset();
    if (qp_ != nullptr) {
      ibv_destroy_qp(qp_);
      qp_ = nullptr;
    }
    if (send_mr_ != nullptr) {
      (void)ibv_dereg_mr(send_mr_);
      send_mr_ = nullptr;
    }
    if (recv_mr_ != nullptr) {
      (void)ibv_dereg_mr(recv_mr_);
      recv_mr_ = nullptr;
    }
    send_gpu_.Release();
    recv_gpu_.Release();
    if (send_registered_) {
      UnmapFixedBuffer(send_buffer_, kBufferBytes);
      send_registered_ = false;
    }
    send_buffer_ = nullptr;
    if (recv_registered_) {
      UnmapFixedBuffer(recv_buffer_, kBufferBytes);
      recv_registered_ = false;
    }
    recv_buffer_ = nullptr;
    if (arrivals_ != nullptr) {
      (void)hipFree(arrivals_);
      arrivals_ = nullptr;
    }
    if (flags_ != nullptr) {
      (void)hipHostFree(flags_);
      flags_ = nullptr;
    }
    if (completion_channel_ != nullptr) {
      (void)ibv_destroy_comp_channel(completion_channel_);
      completion_channel_ = nullptr;
    }
    if (cq_ != nullptr) {
      ibv_destroy_cq(cq_);
      cq_ = nullptr;
    }
    if (pd_ != nullptr) {
      ibv_dealloc_pd(pd_);
      pd_ = nullptr;
    }
    if (context_ != nullptr) {
      ibv_close_device(context_);
      context_ = nullptr;
    }
  }

  IbrverbsConfig config_;
  ibv_context* context_{nullptr};
  ibv_pd* pd_{nullptr};
  ibv_cq* cq_{nullptr};
  ibv_comp_channel* completion_channel_{nullptr};
  ibv_qp* qp_{nullptr};
  std::uint32_t max_inline_data_{0};
  ibv_mr* send_mr_{nullptr};
  ibv_mr* recv_mr_{nullptr};
  void* send_buffer_{nullptr};
  void* recv_buffer_{nullptr};
  void* send_device_{nullptr};
  void* recv_device_{nullptr};
  // Queued exchanges' flags (kReadyOffset...) in host memory the GPU maps,
  // and the stage kernel's block counter.
  void* flags_{nullptr};
  void* flags_device_{nullptr};
  void* arrivals_{nullptr};
  std::uint64_t wait_ticks_{0};
  bool send_registered_{false};
  bool recv_registered_{false};
  // Device windows, used when both ranks registered them; why not otherwise.
  GpuWindows send_gpu_;
  GpuWindows recv_gpu_;
  bool gpu_windows_{false};
  bool gpu_send_mode_{false};
  step41::ScopeLengths scope_lengths_{};
  std::string gpu_unavailable_;
  std::size_t data_offset_{kDataOffset};
  // The next exchange whose device receive window is not yet posted.
  std::uint64_t next_window_receive_{0};
  ibv_gid local_sgid_{};
  std::string device_name_;
  std::uint8_t link_layer_{IBV_LINK_LAYER_INFINIBAND};
  std::uint8_t gid_index_{0};
  ibv_mtu mtu_{IBV_MTU_256};
  std::uint64_t remote_recv_address_{0};
  std::uint32_t remote_recv_rkey_{0};
  std::uint64_t remote_gpu_recv_address_[kWindows]{};
  std::uint32_t remote_gpu_recv_rkey_[kWindows]{};
  std::unique_ptr<Socket> control_;
  std::optional<std::uint64_t> bound_scope_;
  // Monotonic for the communicator lifetime; scope_id supplies request
  // identity.
  std::uint64_t next_operation_{0};
  // The peer's write for the next exchange, seen while this rank was still
  // waiting for its own write of the current one.
  bool early_receive_{false};
  // With device windows: the early receive's immediate and length, checked
  // once its exchange is current.
  std::uint32_t early_immediate_{0};
  std::uint32_t early_length_{0};
  // With device windows: sends whose completion has been seen, in order.
  std::uint64_t sends_done_{0};
  std::atomic<bool> poisoned_{false};
  // The first failure that poisoned the communicator.
  std::string first_error_;
  // Started exchanges not yet finished, and queued exchanges not yet
  // complete.
  std::size_t started_{0};
  std::atomic<std::size_t> queued_{0};
  std::atomic<bool> unretired_queued_adds_{false};
  mutable std::mutex mutex_;
  // The overlapped exchanges: the worker takes jobs in order and hands back
  // their results in the same order. Lock order: mutex_ before jobs_mutex_.
  std::thread worker_;
  hipStream_t copy_stream_{nullptr};
  std::array<hipEvent_t, kStartedExchanges> ready_events_{};
  std::deque<Job> jobs_;
  std::deque<Finished> finished_;
  std::atomic<bool> stopping_{false};
  std::mutex jobs_mutex_;
  std::condition_variable jobs_ready_;
  std::condition_variable finished_ready_;
  // Queued jobs not yet taken by the worker; read while it polls without the
  // job mutex.
  std::atomic<std::size_t> jobs_pending_{0};
  std::atomic<std::int64_t> job_spin_us_{0};
  std::atomic<std::int64_t> trace_left_{0};
  std::atomic<bool> full_trailer_{false};
  std::atomic<std::uint32_t> spin_yield_mask_{63U};
  std::atomic<bool> host_ar_enabled_{false};
  std::atomic<std::int64_t> last_step43_ns_{0};
  std::chrono::steady_clock::time_point trace_read_{};
};

}  // namespace

std::shared_ptr<Communicator> CreateIbrverbsCommunicator(
    const IbrverbsConfig& config, std::string* error_msg) {
  auto communicator = std::make_shared<Ibrverbs>(config);
  if (!communicator->Initialize(error_msg)) {
    return nullptr;
  }
  return communicator;
}

}  // namespace gufo::models::qwen38_flash_next::rocm
