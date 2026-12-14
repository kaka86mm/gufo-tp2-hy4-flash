#include "src/models/hy4_flash/distributed/ipc_comm.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>

#if defined(ENGINE_ENABLE_HIP) && !defined(HY4_IPC_TEST_HOST_ONLY)
#include <hip/hip_runtime.h>
#endif

#if !defined(_WIN32)
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>
#endif

namespace gufo::models::hy4_flash::distributed {

namespace {

/// Triple buffering: one exchange reuses a slot every `kSlots` exchanges, which
/// matches the Communicator contract (the add that reads a peer partial runs
/// before the second exchange after it starts) and the verbs adapter's three
/// windows. Three slots mean the exchange at operation `k` never shares a slot
/// with the one at `k - 2`, so the depth-2 pipeline the engine and the vision
/// encoder run (stage `k`, wait for and add `k - 2`) cannot race.
constexpr std::size_t kSlots = 3;
constexpr std::uint64_t kMagic = 0x4755464F49504331ULL;
constexpr std::uint32_t kVersion = 1;
constexpr std::size_t kCacheLine = 64;
/// Flags block: one cache line per slot per flag (ready, arrived, timed out).
constexpr std::size_t kReadyOffset = 0;
constexpr std::size_t kArrivedOffset = 1024;
constexpr std::size_t kTimedOutOffset = 2048;
constexpr std::size_t kFlagBlockBytes = 4096;
/// Matches verbs.cpp::kWindowBytes: ArChunkFloats() reads 2304 * 3072 * 4 =
/// 27 MiB per exchange and the SP2 pass packs up to that payload plus its
/// checksum trailer into one window.
constexpr std::uint64_t kDefaultMaxBytes = 48ULL << 20;
#if defined(HY4_IPC_TEST_HOST_ONLY)
/// The two-process protocol test runs on hosts with a small /dev/shm and no
/// GPU, so its default payload is deliberately small.
constexpr std::uint64_t kHostOnlyDefaultMaxBytes = 2ULL << 20;
#endif
constexpr std::uint64_t kMaxConfiguredBytes = 256ULL << 20;
/// macOS caps a POSIX shared-memory name at PSHMNAMLEN (31) bytes including
/// the leading slash; keep the sanitized name well below that everywhere.
constexpr std::size_t kMaxChannelLength = 24;
/// The GPU's WaitValue gives up after this long (matches the verbs adapter).
constexpr std::uint64_t kQueuedWaitSeconds = 30;
/// The shared header lives on its own page so the payload starts page-aligned.
constexpr std::size_t kHeaderBytes = 4096;

/// `hy4_stage_partial` (and its f16 / byte-padded forms) writes one wrapping
/// sum of every 8 KiB block's 32-bit words to the 4 bytes immediately after
/// the payload, so a staging slot carries the partial plus that trailer.
constexpr std::size_t kSumBlockBytes = 8192;

std::size_t SumTrailerBytes(std::size_t payload_bytes) noexcept {
  if (payload_bytes == 0) {
    return 0;
  }
  return ((payload_bytes + kSumBlockBytes - 1) / kSumBlockBytes) *
         sizeof(std::uint32_t);
}

/// One slot's byte span: the largest payload the communicator accepts plus the
/// checksum trailer the stage kernels write after it, page-aligned so both
/// ranks lay the region out identically.
std::size_t SlotStrideBytes(std::uint64_t max_bytes) noexcept {
  constexpr std::uint64_t kPage = 4096;
  const std::uint64_t total =
      max_bytes + SumTrailerBytes(static_cast<std::size_t>(max_bytes));
  return static_cast<std::size_t>(((total + kPage - 1) / kPage) * kPage);
}

#if defined(ENGINE_ENABLE_HIP) && !defined(HY4_IPC_TEST_HOST_ONLY)
constexpr int kHostToDevice = hipMemcpyHostToDevice;
constexpr int kDeviceToHost = hipMemcpyDeviceToHost;
constexpr int kDeviceToDevice = hipMemcpyDeviceToDevice;
using SyncEvent = hipEvent_t;
#else
constexpr int kHostToDevice = 0;
constexpr int kDeviceToHost = 1;
constexpr int kDeviceToDevice = 2;
using SyncEvent = void*;
#endif

using Clock = std::chrono::steady_clock;

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

std::string ErrnoText(std::string_view call, int code) {
  return std::string(call) + " failed: " + std::strerror(code);
}

/// FNV-1a over the caller's channel key: deterministic on both ranks and short
/// enough for a POSIX shared-memory name.
std::uint64_t ChannelHash(std::string_view key) {
  std::uint64_t hash = 1469598103934665603ULL;
  for (const char ch : key) {
    hash ^= static_cast<std::uint64_t>(static_cast<unsigned char>(ch));
    hash *= 1099511628211ULL;
  }
  return hash;
}

/// A POSIX shared-memory name for `key`: "/gh_<safe prefix>_<hash>", at most
/// kMaxChannelLength characters including the leading slash.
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
  if (name.size() > kMaxChannelLength) {
    name.resize(kMaxChannelLength);
  }
  return name;
}

std::uint64_t ResolveMaxBytes() {
  std::uint64_t max_bytes = kDefaultMaxBytes;
#if defined(HY4_IPC_TEST_HOST_ONLY)
  max_bytes = kHostOnlyDefaultMaxBytes;
#endif
  if (const char* value = std::getenv("HY4_IPC_MAX_BYTES")) {
    const long long parsed = std::atoll(value);
    if (parsed > 0) {
      max_bytes = std::min(static_cast<std::uint64_t>(parsed),
                           kMaxConfiguredBytes);
    }
  }
  // Page-align so `ftruncate` and the payload offsets stay page multiples.
  constexpr std::uint64_t kPage = 4096;
  return std::max<std::uint64_t>(((max_bytes + kPage - 1) / kPage) * kPage,
                                 kPage);
}

#if !defined(ENGINE_ENABLE_HIP) || defined(HY4_IPC_TEST_HOST_ONLY)
/// Cache-line aligned, zeroed host memory for the staging buffers and the
/// exchange flags (the HIP build uses hipHostMalloc and hipMalloc instead).
void* AllocateZeroed(std::size_t bytes, std::size_t alignment) {
  void* block = nullptr;
  if (posix_memalign(&block, alignment, bytes) != 0) {
    return nullptr;
  }
  std::memset(block, 0, bytes);
  return block;
}
#endif

}  // namespace

#if !defined(_WIN32)

namespace {

/// The exchange slots both ranks map. Every group sits on its own cache line:
/// a spin on one rank's mailbox must not pull the other rank's lines.
struct alignas(kCacheLine) SharedChannel {
  std::atomic<std::uint64_t> magic;
  std::atomic<std::uint32_t> version;
  std::atomic<std::uint32_t> slots;
  std::atomic<std::uint64_t> max_bytes;

  /// 0 not joined, 2 joining (claimed, writing the fields below), 1 ready.
  alignas(kCacheLine) std::atomic<std::uint32_t> rank_ready[2];
  alignas(kCacheLine) std::atomic<std::uint32_t> rank_pid[2];
  alignas(kCacheLine) std::atomic<std::int32_t> rank_device[2];
  /// 0 pending, 1 peer access available, 2 not available.
  alignas(kCacheLine) std::atomic<std::uint32_t> p2p_capable[2];
  /// 0 pending, 1 exported, 2 failed.
  alignas(kCacheLine) std::atomic<std::uint32_t> p2p_export[2];
  /// 0 pending, 1 opened the peer's buffers, 2 failed.
  alignas(kCacheLine) std::atomic<std::uint32_t> p2p_open[2];
  /// 0 pending, 1 HIP IPC peer access, 2 host-pinned SHM staging.
  alignas(kCacheLine) std::atomic<std::uint32_t> use_p2p;
  alignas(kCacheLine) std::atomic<std::uint32_t> closed;

  alignas(kCacheLine) std::atomic<std::uint64_t> slot_seq[2][kSlots];
  alignas(kCacheLine) std::atomic<std::uint64_t> slot_scope[2][kSlots];
  alignas(kCacheLine) std::atomic<std::uint64_t> slot_bytes[2][kSlots];
  alignas(kCacheLine) std::atomic<std::uint64_t> slot_consumed[2][kSlots];

#if defined(ENGINE_ENABLE_HIP) && !defined(HY4_IPC_TEST_HOST_ONLY)
  alignas(kCacheLine) hipIpcMemHandle_t ipc_send_handle[2][kSlots];
#endif
};

static_assert(std::is_trivially_destructible_v<SharedChannel>,
              "the shared channel is mapped, not constructed");
static_assert(sizeof(SharedChannel) <= kHeaderBytes,
              "the shared header fits its page");

/// True when `pid` names a process that no longer exists, i.e. the creator of a
/// segment left behind by a run that was killed.
bool ProcessGone(std::uint32_t pid) noexcept {
  if (pid == 0) {
    return false;
  }
  if (::kill(static_cast<pid_t>(pid), 0) == 0) {
    return false;
  }
  return errno == ESRCH;
}

enum class Transport {
  /// HipIpcMemHandle peer access: the peer's partial is read from its memory.
  kP2p,
  /// Host-pinned POSIX shared-memory staging.
  kShm,
};

enum class Staging {
  /// The transport buffer already holds the local partial (queued exchange).
  kNone,
  /// Stage the caller's buffer into the transport buffer.
  kFromData,
  /// Stage this rank's device send buffer into the transport buffer.
  kFromDevice,
};

}  // namespace

class IpcCommunicator final : public qwen38_flash_next::rocm::Communicator {
 public:
  explicit IpcCommunicator(IpcConfig config) : config_(std::move(config)) {}

  IpcCommunicator(const IpcCommunicator&) = delete;
  IpcCommunicator& operator=(const IpcCommunicator&) = delete;

  ~IpcCommunicator() override;

  [[nodiscard]] bool Initialize(std::string* error);

  [[nodiscard]] std::uint32_t rank() const noexcept override {
    return config_.rank;
  }
  [[nodiscard]] std::uint32_t world_size() const noexcept override {
    return config_.world_size;
  }
  [[nodiscard]] int device_index() const noexcept override {
    return config_.device_index;
  }
  [[nodiscard]] std::size_t MaxPartialBytes() const noexcept override {
    return static_cast<std::size_t>(max_bytes_);
  }
  [[nodiscard]] std::string Describe() const override { return describe_; }

  [[nodiscard]] bool BeginOperation(std::uint64_t scope_id,
                                    std::string* error) override;
  [[nodiscard]] bool EndOperation(std::uint64_t scope_id,
                                  std::string* error) override;
  [[nodiscard]] const float* ExchangePartial(const float* data,
                                             std::size_t bytes,
                                             hipStream_t stream,
                                             std::string* error) override;
  [[nodiscard]] bool StartPartial(const float* data, std::size_t bytes,
                                  hipStream_t stream,
                                  std::string* error) override;
  [[nodiscard]] const float* FinishPartial(std::size_t bytes,
                                           std::string* error) override;
  [[nodiscard]] bool QueuePartial(std::size_t bytes, QueuedPartial* partial,
                                  std::string* error) override;
  [[nodiscard]] bool CheckQueued(std::string* error) override;

 private:
  struct Job {
    SyncEvent ready{nullptr};
    const float* data{nullptr};
    std::size_t bytes{0};
    std::size_t slot{0};
    std::uint64_t scope_id{0};
    std::uint64_t operation_id{0};
    /// The stream carrying `data` has already been waited on by the worker.
    bool ordered{false};
    /// A queued exchange: the GPU stages the partial and waits for the peer's.
    bool queued{false};
  };
  struct Finished {
    const float* peer{nullptr};
    std::size_t bytes{0};
    std::string error;
  };

  // -- setup ---------------------------------------------------------------
  [[nodiscard]] bool OpenChannel(std::string* error);
  [[nodiscard]] bool OpenShmCreate(std::string* error);
  [[nodiscard]] bool OpenShmFollow(std::string* error);
  /// True when the named object no longer holds the inode this rank opened: the
  /// creator unlinked it (a crashed run) and is publishing a fresh segment.
  [[nodiscard]] bool SegmentReplaced(std::uint64_t inode) const;
  void ResetChannel() noexcept;
  void InitHeader();
  [[nodiscard]] bool SetupTransport(std::string* error);
  [[nodiscard]] bool SetupPeerAccess(std::string* error, bool use_p2p);
  [[nodiscard]] bool AllocateBuffers(std::string* error);
  void ReleaseBuffers() noexcept;
  void ReleaseChannel() noexcept;
  [[nodiscard]] std::string BuildDescribe() const;

  // -- transport -----------------------------------------------------------
  [[nodiscard]] std::uint8_t* ShmPayload(std::size_t owner,
                                         std::size_t slot) const noexcept {
    return payload_ + (owner * kSlots + slot) * slot_stride_bytes_;
  }
  [[nodiscard]] float* SendBuffer(std::size_t slot) const noexcept {
    return send_slot_[slot];
  }
  /// The peer's partial: always the local receive slot. In P2P mode the worker
  /// copies the peer's exported buffer into it with a PCIe DMA, so the GPU
  /// reads local GDDR6 only and never the peer's buffer that the peer's next
  /// exchange may already be overwriting.
  [[nodiscard]] const float* PeerBuffer(std::size_t slot) const noexcept {
    return recv_slot_[slot];
  }
  [[nodiscard]] bool CopyAsync(void* destination, const void* source,
                               std::size_t bytes, int kind,
                               std::string* error);
  [[nodiscard]] bool StageSend(std::size_t slot, const float* data,
                               std::size_t bytes, hipStream_t stream,
                               bool ordered, std::string* error);
  [[nodiscard]] bool StageQueued(std::size_t slot, std::size_t bytes,
                                 std::string* error);
  [[nodiscard]] bool AwaitSlotFree(std::size_t slot, std::uint64_t operation,
                                   const Clock::time_point& deadline,
                                   std::string* error);
  void Publish(std::uint64_t scope_id, std::uint64_t operation,
               std::size_t slot, std::size_t bytes);
  [[nodiscard]] const float* AwaitPeer(std::uint64_t scope_id,
                                       std::uint64_t operation,
                                       std::size_t slot, std::size_t bytes,
                                       const Clock::time_point& deadline,
                                       bool include_trailer,
                                       std::string* error);
  /// The whole exchange of one partial: slot reuse wait, staging, publish,
  /// peer wait, validation, load and acknowledgement.
  [[nodiscard]] const float* ExchangeOne(Staging staging, const float* data,
                                         std::size_t bytes, std::size_t slot,
                                         std::uint64_t scope_id,
                                         std::uint64_t operation,
                                         hipStream_t stream, bool ordered,
                                         bool include_trailer,
                                         std::string* error);
  [[nodiscard]] bool WaitQueuedIdle(std::string* error);

  // -- worker --------------------------------------------------------------
  void StartWorkerIfNeeded();
  void StopWorker() noexcept;
  void Work();
  [[nodiscard]] bool WaitGpuReady(std::size_t slot, std::uint64_t value,
                                  std::string* error);

  // -- helpers -------------------------------------------------------------
  [[nodiscard]] std::uint32_t Peer() const noexcept {
    return 1 - config_.rank;
  }
  [[nodiscard]] bool PeerClosed() const noexcept {
    return header_ != nullptr &&
           header_->closed.load(std::memory_order_acquire) != 0;
  }
  template<typename Condition>
  [[nodiscard]] bool Spin(Condition condition,
                          const Clock::time_point& deadline,
                          std::string_view what, std::string* error) {
    std::uint32_t spins = 0;
    while (true) {
      if (condition()) {
        return true;
      }
      if (PeerClosed()) {
        SetError(error, std::string(what) + ": the peer communicator closed");
        return false;
      }
      if (stopping_.load(std::memory_order_relaxed)) {
        SetError(error, std::string(what) + ": the communicator stopped");
        return false;
      }
      if (Clock::now() >= deadline) {
        SetError(error, std::string(what) + " timed out");
        return false;
      }
      if (++spins < 2048) {
        std::this_thread::yield();
      } else {
        std::this_thread::sleep_for(std::chrono::microseconds(200));
      }
    }
  }
  /// Validates an exchange, poisoning when the sequence cannot continue.
  [[nodiscard]] bool CheckExchange(const float* data, std::size_t bytes,
                                   std::string* error);
  void Poison(std::string* error, std::string message);
  void PoisonedError(std::string* error) const;
  template<typename T>
  [[nodiscard]] std::atomic_ref<T> Flag(std::size_t offset) const {
    return std::atomic_ref<T>(
        *reinterpret_cast<T*>(static_cast<std::uint8_t*>(flags_) + offset));
  }
  /// The flag value a queued exchange publishes and waits for.
  [[nodiscard]] static std::uint64_t FlagValue(std::uint64_t operation) {
    return operation;
  }

  IpcConfig config_;
  std::uint64_t max_bytes_{0};
  std::size_t slot_stride_bytes_{0};
  std::size_t region_bytes_{0};
  std::string channel_;
  std::string describe_;
  Transport transport_{Transport::kShm};

  int shm_fd_{-1};
  void* map_{nullptr};
  std::size_t map_bytes_{0};
  SharedChannel* header_{nullptr};
  std::uint8_t* payload_{nullptr};

  // Local staging and receive buffers: the GPU's view in a HIP build, plain
  // aligned host memory in the two-process protocol test. Both are one slot
  // stride long, so the partial and the checksum trailer it carries fit.
  float* send_slot_[kSlots] = {nullptr, nullptr, nullptr};
  float* recv_slot_[kSlots] = {nullptr, nullptr, nullptr};
  /// The peer's partial pointers opened over HIP IPC (P2P only).
  float* peer_slot_[kSlots] = {nullptr, nullptr, nullptr};
  void* flags_{nullptr};
  void* flags_device_{nullptr};
  void* arrivals_{nullptr};
#if defined(ENGINE_ENABLE_HIP) && !defined(HY4_IPC_TEST_HOST_ONLY)
  hipStream_t copy_stream_{nullptr};
  SyncEvent ready_events_[kSlots] = {nullptr, nullptr, nullptr};
#endif
  std::uint64_t wait_ticks_{0};

  std::uint64_t next_operation_{1};
  bool bound_scope_valid_{false};
  std::uint64_t bound_scope_{0};
  std::size_t started_{0};
  std::atomic<std::size_t> queued_{0};
  std::atomic<bool> poisoned_{false};
  std::string first_error_;

  std::mutex mutex_;
  std::thread worker_;
  std::mutex jobs_mutex_;
  std::condition_variable jobs_ready_;
  std::condition_variable finished_ready_;
  std::deque<Job> jobs_;
  std::deque<Finished> finished_;
  std::atomic<bool> stopping_{false};
};

IpcCommunicator::~IpcCommunicator() {
  StopWorker();
  if (header_ != nullptr) {
    header_->closed.store(1, std::memory_order_release);
  }
  ReleaseBuffers();
  ReleaseChannel();
}

// ---------------------------------------------------------------------------
// Setup
// ---------------------------------------------------------------------------

bool IpcCommunicator::Initialize(std::string* error) {
  if (config_.world_size != 2) {
    SetError(error, "the HIP IPC communicator needs world_size 2");
    return false;
  }
  if (config_.rank >= config_.world_size) {
    SetError(error, "the HIP IPC communicator needs rank < world_size");
    return false;
  }
  if (config_.timeout_ms == 0) {
    SetError(error, "the HIP IPC communicator needs a non-zero timeout");
    return false;
  }
  if (config_.channel_name.empty()) {
    SetError(error, "the HIP IPC communicator needs a channel name");
    return false;
  }
  if (config_.device_index < 0) {
    SetError(error, "the HIP IPC communicator needs a device index >= 0");
    return false;
  }
  if (!OpenChannel(error)) {
    return false;
  }
  if (!SetupTransport(error)) {
    return false;
  }
  describe_ = BuildDescribe();
  return true;
}

bool IpcCommunicator::OpenChannel(std::string* error) {
  channel_ = SanitizeChannelName(config_.channel_name);
  max_bytes_ = ResolveMaxBytes();
  slot_stride_bytes_ = SlotStrideBytes(max_bytes_);
  region_bytes_ = kHeaderBytes + 2 * kSlots * slot_stride_bytes_;
  if (config_.rank == 0) {
    return OpenShmCreate(error);
  }
  return OpenShmFollow(error);
}

bool IpcCommunicator::OpenShmCreate(std::string* error) {
  const auto deadline =
      Clock::now() + std::chrono::milliseconds(config_.timeout_ms);
  // A segment left behind by a crashed rank would carry a stale header, so
  // the creator always starts from a fresh object.
  for (int attempt = 0; attempt < 64 && shm_fd_ < 0; ++attempt) {
    (void)shm_unlink(channel_.c_str());
    shm_fd_ = shm_open(channel_.c_str(), O_CREAT | O_EXCL | O_RDWR, 0666);
    if (shm_fd_ >= 0) {
      break;
    }
    if (errno != EEXIST || Clock::now() >= deadline) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  if (shm_fd_ < 0) {
    SetError(error, ErrnoText("shm_open " + channel_, errno));
    return false;
  }
  if (ftruncate(shm_fd_, static_cast<off_t>(region_bytes_)) != 0) {
    SetError(error, ErrnoText("ftruncate " + channel_, errno));
    return false;
  }
  void* mapped = mmap(nullptr, region_bytes_, PROT_READ | PROT_WRITE,
                      MAP_SHARED, shm_fd_, 0);
  if (mapped == MAP_FAILED) {
    SetError(error, ErrnoText("mmap " + channel_, errno));
    return false;
  }
  map_ = mapped;
  map_bytes_ = region_bytes_;
  header_ = static_cast<SharedChannel*>(map_);
  payload_ = static_cast<std::uint8_t*>(map_) + kHeaderBytes;
  InitHeader();
  header_->rank_pid[0].store(static_cast<std::uint32_t>(getpid()),
                             std::memory_order_relaxed);
  header_->rank_device[0].store(config_.device_index,
                                std::memory_order_relaxed);
  header_->rank_ready[0].store(1, std::memory_order_release);
  // Rank 1 claims the follower slot with 0 -> 2 before it writes its pid and
  // device and only then publishes 1, so `!= 0` would let this rank read an
  // unfinished pair of fields.
  return Spin(
      [this] {
        return header_->rank_ready[1].load(std::memory_order_acquire) == 1U;
      },
      deadline, "ipc channel handshake", error);
}

void IpcCommunicator::ResetChannel() noexcept {
  if (map_ != nullptr) {
    (void)munmap(map_, map_bytes_);
    map_ = nullptr;
    header_ = nullptr;
    payload_ = nullptr;
    map_bytes_ = 0;
  }
  if (shm_fd_ >= 0) {
    (void)close(shm_fd_);
    shm_fd_ = -1;
  }
}

bool IpcCommunicator::SegmentReplaced(std::uint64_t inode) const {
  const int probe = shm_open(channel_.c_str(), O_RDWR, 0666);
  if (probe < 0) {
    // Unlinked: whatever owned this segment is gone or has moved on.
    return true;
  }
  struct stat info {};
  const bool replaced = fstat(probe, &info) == 0 && inode != 0 &&
                        static_cast<std::uint64_t>(info.st_ino) != inode;
  (void)close(probe);
  return replaced;
}

bool IpcCommunicator::OpenShmFollow(std::string* error) {
  const auto deadline =
      Clock::now() + std::chrono::milliseconds(config_.timeout_ms);
  constexpr auto kOpenRetry = std::chrono::milliseconds(1);
  constexpr auto kStaleRetry = std::chrono::milliseconds(2);
  constexpr auto kProbeInterval = std::chrono::milliseconds(5);
  // The creator owns the segment: follow it, never create one. A run that was
  // killed leaves its segment behind with a perfectly valid header, so joining
  // the first object that carries the magic would produce a split brain: this
  // rank would wait on a rank 0 that is gone while the live rank 0 allocates a
  // second segment under the same name. Every step below therefore treats
  // three states as "not mine to join" and retries against the creator's fresh
  // segment: the segment closed itself, the name no longer holds the inode this
  // rank opened (the creator unlinked and recreated it), or the creator process
  // no longer exists.
  while (true) {
    if (shm_fd_ < 0) {
      shm_fd_ = shm_open(channel_.c_str(), O_RDWR, 0666);
      if (shm_fd_ < 0) {
        if (errno != ENOENT) {
          SetError(error, ErrnoText("shm_open " + channel_, errno));
          return false;
        }
        if (Clock::now() >= deadline) {
          SetError(error, "ipc channel " + channel_ +
                              " was not created by rank 0 in time");
          return false;
        }
        std::this_thread::sleep_for(kOpenRetry);
        continue;
      }
    }
    // A POSIX shared-memory segment is rounded up to the host's page size
    // (16 KiB on Apple silicon), so the creator's ftruncate shows up as "at
    // least" the mapped length.
    struct stat opened {};
    bool restart = false;
    while (true) {
      if (fstat(shm_fd_, &opened) != 0) {
        SetError(error, ErrnoText("fstat " + channel_, errno));
        ResetChannel();
        return false;
      }
      if (static_cast<std::uint64_t>(opened.st_size) >= region_bytes_) {
        break;
      }
      if (SegmentReplaced(static_cast<std::uint64_t>(opened.st_ino))) {
        restart = true;
        break;
      }
      if (Clock::now() >= deadline) {
        SetError(error, "ipc channel " + channel_ + " has " +
                            std::to_string(opened.st_size) +
                            " bytes, expected at least " +
                            std::to_string(region_bytes_));
        ResetChannel();
        return false;
      }
      std::this_thread::sleep_for(kProbeInterval);
    }
    if (restart) {
      ResetChannel();
      std::this_thread::sleep_for(kStaleRetry);
      continue;
    }
    const std::uint64_t inode = static_cast<std::uint64_t>(opened.st_ino);
    void* mapped = mmap(nullptr, region_bytes_, PROT_READ | PROT_WRITE,
                        MAP_SHARED, shm_fd_, 0);
    if (mapped == MAP_FAILED) {
      SetError(error, ErrnoText("mmap " + channel_, errno));
      ResetChannel();
      return false;
    }
    map_ = mapped;
    map_bytes_ = region_bytes_;
    header_ = static_cast<SharedChannel*>(map_);
    payload_ = static_cast<std::uint8_t*>(map_) + kHeaderBytes;
    // Wait for the creator to publish the header. A mapped segment whose magic
    // never appears (or whose contradiction of `closed` does) is not the
    // creator's live one.
    std::uint32_t spins = 0;
    while (header_->magic.load(std::memory_order_acquire) != kMagic) {
      if (header_->closed.load(std::memory_order_acquire) != 0 ||
          ((spins & 63u) == 0 && SegmentReplaced(inode))) {
        restart = true;
        break;
      }
      if (Clock::now() >= deadline) {
        SetError(error, "ipc channel header timed out");
        ResetChannel();
        return false;
      }
      ++spins;
      if (spins < 2048) {
        std::this_thread::yield();
      } else {
        std::this_thread::sleep_for(std::chrono::microseconds(200));
      }
    }
    // Wait for the creator to finish publishing its own fields.
    while (!restart &&
           header_->rank_ready[0].load(std::memory_order_acquire) != 1U) {
      if (header_->closed.load(std::memory_order_acquire) != 0 ||
          ((spins & 63u) == 0 && SegmentReplaced(inode))) {
        restart = true;
        break;
      }
      if (Clock::now() >= deadline) {
        SetError(error, "ipc channel handshake timed out");
        ResetChannel();
        return false;
      }
      ++spins;
      if (spins < 2048) {
        std::this_thread::yield();
      } else {
        std::this_thread::sleep_for(std::chrono::microseconds(200));
      }
    }
    if (restart) {
      ResetChannel();
      std::this_thread::sleep_for(kStaleRetry);
      continue;
    }
    // The header is complete: decide whether it belongs to a live creator.
    const auto retry_stale = [&](std::string_view why) -> bool {
      ResetChannel();
      if (Clock::now() >= deadline) {
        SetError(error, "ipc channel " + channel_ + " timed out waiting for "
                            "fresh rank 0 (" + std::string(why) + ")");
        return false;
      }
      std::this_thread::sleep_for(kStaleRetry);
      return true;
    };
    if (header_->closed.load(std::memory_order_acquire) != 0) {
      if (!retry_stale("segment closed")) return false;
      continue;
    }
    if (ProcessGone(header_->rank_pid[0].load(std::memory_order_acquire))) {
      // A previous run was killed and left this segment behind.
      if (!retry_stale("stale creator pid")) return false;
      continue;
    }
    if (SegmentReplaced(inode)) {
      if (!retry_stale("segment replaced")) return false;
      continue;
    }
    if (header_->version.load(std::memory_order_acquire) != kVersion ||
        header_->slots.load(std::memory_order_acquire) != kSlots ||
        header_->max_bytes.load(std::memory_order_acquire) != max_bytes_) {
      // The creator is alive: this is a real configuration mismatch, not a
      // stale segment (a dead creator is caught above).
      SetError(error, "ipc channel " + channel_ +
                          " was created with a different version or payload "
                          "limit; set HY4_IPC_MAX_BYTES on both ranks");
      ResetChannel();
      return false;
    }
    // Claim the follower slot before touching its fields: 0 -> 2 says "this
    // rank owns slot 1 and is still writing it", so a second rank 1 (or one
    // that raced a segment the same creator recreated) cannot join too.
    std::uint32_t expected = 0;
    if (!header_->rank_ready[1].compare_exchange_strong(
            expected, 2U, std::memory_order_acq_rel)) {
      if (!retry_stale("follower slot already claimed")) return false;
      continue;
    }
    header_->rank_pid[1].store(static_cast<std::uint32_t>(getpid()),
                               std::memory_order_relaxed);
    header_->rank_device[1].store(config_.device_index,
                                  std::memory_order_relaxed);
    header_->rank_ready[1].store(1U, std::memory_order_release);
    return true;
  }
}

void IpcCommunicator::InitHeader() {
  auto* h = header_;
  for (std::size_t owner = 0; owner < 2; ++owner) {
    h->rank_ready[owner].store(0, std::memory_order_relaxed);
    h->rank_pid[owner].store(0, std::memory_order_relaxed);
    h->rank_device[owner].store(0, std::memory_order_relaxed);
    h->p2p_capable[owner].store(0, std::memory_order_relaxed);
    h->p2p_export[owner].store(0, std::memory_order_relaxed);
    h->p2p_open[owner].store(0, std::memory_order_relaxed);
    for (std::size_t slot = 0; slot < kSlots; ++slot) {
      h->slot_seq[owner][slot].store(0, std::memory_order_relaxed);
      h->slot_scope[owner][slot].store(0, std::memory_order_relaxed);
      h->slot_bytes[owner][slot].store(0, std::memory_order_relaxed);
      h->slot_consumed[owner][slot].store(0, std::memory_order_relaxed);
    }
  }
  h->use_p2p.store(0, std::memory_order_relaxed);
  h->closed.store(0, std::memory_order_relaxed);
  h->slots.store(static_cast<std::uint32_t>(kSlots), std::memory_order_relaxed);
  h->max_bytes.store(max_bytes_, std::memory_order_relaxed);
  h->version.store(kVersion, std::memory_order_relaxed);
  // Publishing the magic last tells the follower that the header is complete.
  h->magic.store(kMagic, std::memory_order_release);
}

bool IpcCommunicator::AllocateBuffers(std::string* error) {
#if defined(ENGINE_ENABLE_HIP) && !defined(HY4_IPC_TEST_HOST_ONLY)
  if (hipHostMalloc(&flags_, kFlagBlockBytes,
                    hipHostMallocMapped | hipHostMallocCoherent) !=
          hipSuccess ||
      flags_ == nullptr ||
      hipHostGetDevicePointer(&flags_device_, flags_, 0) != hipSuccess ||
      flags_device_ == nullptr) {
    (void)hipGetLastError();
    SetError(error, "the IPC exchange flag block could not be mapped");
    return false;
  }
  std::memset(flags_, 0, kFlagBlockBytes);
  if (hipMalloc(&arrivals_, kSlots * sizeof(std::uint32_t)) != hipSuccess ||
      arrivals_ == nullptr ||
      hipMemset(arrivals_, 0, kSlots * sizeof(std::uint32_t)) != hipSuccess) {
    (void)hipGetLastError();
    SetError(error, "the IPC staging block counter allocation failed");
    return false;
  }
  if (hipStreamCreateWithFlags(&copy_stream_, hipStreamNonBlocking) !=
      hipSuccess) {
    copy_stream_ = nullptr;
    (void)hipGetLastError();
    SetError(error, "the IPC staging stream could not be created");
    return false;
  }
  for (std::size_t slot = 0; slot < kSlots; ++slot) {
    if (hipEventCreateWithFlags(&ready_events_[slot], hipEventDisableTiming) !=
        hipSuccess) {
      ready_events_[slot] = nullptr;
      (void)hipGetLastError();
      SetError(error, "the IPC staging event creation failed");
      return false;
    }
    const std::size_t bytes = slot_stride_bytes_;
    if (hipMalloc(reinterpret_cast<void**>(&send_slot_[slot]), bytes) !=
            hipSuccess ||
        send_slot_[slot] == nullptr) {
      send_slot_[slot] = nullptr;
      (void)hipGetLastError();
      SetError(error, "the IPC send staging buffer allocation failed");
      return false;
    }
    // The receive slot is always local: even in P2P mode the peer's partial is
    // DMA'ed into it, so the GPU never reads the peer's buffer that the peer's
    // next exchange may already be overwriting.
    if (hipMalloc(reinterpret_cast<void**>(&recv_slot_[slot]), bytes) !=
            hipSuccess ||
        recv_slot_[slot] == nullptr) {
      recv_slot_[slot] = nullptr;
      (void)hipGetLastError();
      SetError(error, "the IPC receive staging buffer allocation failed");
      return false;
    }
  }
  int clock_khz = 0;
  if (hipDeviceGetAttribute(&clock_khz, hipDeviceAttributeWallClockRate,
                            config_.device_index) != hipSuccess ||
      clock_khz <= 0) {
    (void)hipGetLastError();
    // Not every runtime reports the wall clock; the value is only the GPU's
    // own give-up bound, so fall back to the documented default.
    wait_ticks_ = kQueuedWaitSeconds * 1000000000ULL;
  } else {
    wait_ticks_ =
        static_cast<std::uint64_t>(clock_khz) * 1000 * kQueuedWaitSeconds;
  }
  return true;
#else
  flags_ = AllocateZeroed(kFlagBlockBytes, kCacheLine);
  arrivals_ = AllocateZeroed(kSlots * sizeof(std::uint32_t), kCacheLine);
  if (flags_ == nullptr || arrivals_ == nullptr) {
    SetError(error, "the IPC exchange flag block allocation failed");
    return false;
  }
  flags_device_ = flags_;
  const std::size_t bytes = slot_stride_bytes_;
  for (std::size_t slot = 0; slot < kSlots; ++slot) {
    send_slot_[slot] = static_cast<float*>(AllocateZeroed(bytes, kCacheLine));
    recv_slot_[slot] = static_cast<float*>(AllocateZeroed(bytes, kCacheLine));
    if (send_slot_[slot] == nullptr || recv_slot_[slot] == nullptr) {
      SetError(error, "the IPC host staging buffer allocation failed");
      return false;
    }
  }
  wait_ticks_ = kQueuedWaitSeconds * 1000000000ULL;
  return true;
#endif
}

void IpcCommunicator::ReleaseBuffers() noexcept {
#if defined(ENGINE_ENABLE_HIP) && !defined(HY4_IPC_TEST_HOST_ONLY)
  // Close the peer's mappings first: a HIP IPC handle keeps the exporter's
  // allocation alive until the last handle is closed, so this order lets the
  // two ranks tear down in either order.
  for (std::size_t slot = 0; slot < kSlots; ++slot) {
    if (peer_slot_[slot] != nullptr) {
      (void)hipIpcCloseMemHandle(peer_slot_[slot]);
      peer_slot_[slot] = nullptr;
    }
    if (ready_events_[slot] != nullptr) {
      (void)hipEventDestroy(ready_events_[slot]);
      ready_events_[slot] = nullptr;
    }
  }
  for (std::size_t slot = 0; slot < kSlots; ++slot) {
    if (send_slot_[slot] != nullptr) {
      (void)hipFree(send_slot_[slot]);
      send_slot_[slot] = nullptr;
    }
    if (recv_slot_[slot] != nullptr) {
      (void)hipFree(recv_slot_[slot]);
      recv_slot_[slot] = nullptr;
    }
  }
  if (copy_stream_ != nullptr) {
    (void)hipStreamDestroy(copy_stream_);
    copy_stream_ = nullptr;
  }
  if (arrivals_ != nullptr) {
    (void)hipFree(arrivals_);
    arrivals_ = nullptr;
  }
  if (flags_ != nullptr) {
    (void)hipHostFree(flags_);
    flags_ = nullptr;
    flags_device_ = nullptr;
  }
#else
  for (std::size_t slot = 0; slot < kSlots; ++slot) {
    std::free(send_slot_[slot]);
    send_slot_[slot] = nullptr;
    std::free(recv_slot_[slot]);
    recv_slot_[slot] = nullptr;
  }
  std::free(flags_);
  flags_ = nullptr;
  flags_device_ = nullptr;
  std::free(arrivals_);
  arrivals_ = nullptr;
#endif
}

void IpcCommunicator::ReleaseChannel() noexcept {
  if (map_ != nullptr) {
    (void)munmap(map_, map_bytes_);
    map_ = nullptr;
    header_ = nullptr;
    payload_ = nullptr;
    map_bytes_ = 0;
  }
  if (shm_fd_ >= 0) {
    (void)close(shm_fd_);
    shm_fd_ = -1;
  }
  if (!channel_.empty()) {
    // The creator owns the segment; the follower's unlink is an idempotent
    // cleanup of a segment its peer may already have removed, so no stale name
    // ever survives a run.
    (void)shm_unlink(channel_.c_str());
  }
}

bool IpcCommunicator::SetupTransport(std::string* error) {
  const auto deadline =
      Clock::now() + std::chrono::milliseconds(config_.timeout_ms);
#if defined(ENGINE_ENABLE_HIP) && !defined(HY4_IPC_TEST_HOST_ONLY)
  if (hipSetDevice(config_.device_index) != hipSuccess) {
    (void)hipGetLastError();
    SetError(error, "hipSetDevice for the IPC communicator failed");
    return false;
  }
#endif
  transport_ = Transport::kShm;
  // Both ranks learn each other's device before deciding anything: the
  // decision has to be identical on both sides or one rank would wait for
  // handles the other never exports.
  if (!Spin(
          [this] {
            return header_->rank_ready[Peer()].load(
                       std::memory_order_acquire) == 1U;
          },
          deadline, "ipc rank barrier", error)) {
    return false;
  }
  const int peer_device =
      header_->rank_device[Peer()].load(std::memory_order_acquire);

  bool capable = false;
#if defined(ENGINE_ENABLE_HIP) && !defined(HY4_IPC_TEST_HOST_ONLY)
  if (!config_.force_shm_staging && config_.device_index != peer_device) {
    int can_access = 0;
    if (hipDeviceCanAccessPeer(&can_access, config_.device_index,
                               peer_device) != hipSuccess) {
      (void)hipGetLastError();
      can_access = 0;
    }
    capable = can_access != 0;
  }
#else
  (void)peer_device;
#endif
  header_->p2p_capable[config_.rank].store(capable ? 1U : 2U,
                                           std::memory_order_release);
  if (!Spin(
          [this] {
            return header_->p2p_capable[Peer()].load(
                       std::memory_order_acquire) != 0;
          },
          deadline, "ipc peer access exchange", error)) {
    return false;
  }
  const bool peer_capable =
      header_->p2p_capable[Peer()].load(std::memory_order_acquire) == 1;
  const bool use_p2p = capable && peer_capable;

  if (!AllocateBuffers(error)) {
    return false;
  }
  if (!SetupPeerAccess(error, use_p2p)) {
    return false;
  }

  if (config_.rank == 0) {
    header_->use_p2p.store(transport_ == Transport::kP2p ? 1U : 2U,
                           std::memory_order_release);
  }
  if (!Spin(
          [this] {
            return header_->use_p2p.load(std::memory_order_acquire) != 0;
          },
          deadline, "ipc transport mode", error)) {
    return false;
  }
  const bool peer_p2p =
      header_->use_p2p.load(std::memory_order_acquire) == 1;
  if (peer_p2p != (transport_ == Transport::kP2p)) {
    SetError(error,
             "the ipc transport modes disagree: rank 0 chose " +
                 std::string(peer_p2p ? "HIP IPC peer access"
                                      : "shared-memory staging"));
    return false;
  }
  return true;
}

bool IpcCommunicator::SetupPeerAccess(std::string* error, bool use_p2p) {
  const auto deadline =
      Clock::now() + std::chrono::milliseconds(config_.timeout_ms);
#if defined(ENGINE_ENABLE_HIP) && !defined(HY4_IPC_TEST_HOST_ONLY)
  if (!use_p2p) {
    header_->p2p_export[config_.rank].store(2, std::memory_order_release);
    header_->p2p_open[config_.rank].store(2, std::memory_order_release);
    return true;
  }
  const int peer_device =
      header_->rank_device[Peer()].load(std::memory_order_acquire);
  const int enabled = hipDeviceEnablePeerAccess(peer_device, 0);
  bool exported =
      enabled == hipSuccess || enabled == hipErrorPeerAccessAlreadyEnabled;
  if (!exported) {
    (void)hipGetLastError();
  }
  for (std::size_t slot = 0; slot < kSlots && exported; ++slot) {
    if (hipIpcGetMemHandle(&header_->ipc_send_handle[config_.rank][slot],
                           send_slot_[slot]) != hipSuccess) {
      (void)hipGetLastError();
      exported = false;
    }
  }
  // The peer waits on `p2p_export`, so a failed export still has to answer.
  header_->p2p_export[config_.rank].store(exported ? 1U : 2U,
                                          std::memory_order_release);
  if (!Spin(
          [this] {
            return header_->p2p_export[Peer()].load(
                       std::memory_order_acquire) != 0;
          },
          deadline, "ipc HIP IPC handle exchange", error)) {
    return false;
  }
  bool opened =
      exported &&
      header_->p2p_export[Peer()].load(std::memory_order_acquire) == 1;
  for (std::size_t slot = 0; slot < kSlots && opened; ++slot) {
    hipIpcMemHandle_t handle{};
    std::memcpy(&handle, &header_->ipc_send_handle[Peer()][slot],
                sizeof(handle));
    void* mapped = nullptr;
    if (hipIpcOpenMemHandle(&mapped, handle, hipIpcMemLazyEnablePeerAccess) !=
            hipSuccess ||
        mapped == nullptr) {
      (void)hipGetLastError();
      mapped = nullptr;
      opened = false;
      break;
    }
    peer_slot_[slot] = static_cast<float*>(mapped);
  }
  if (!opened) {
    // A rank that mapped only part of the peer closed it again, so the peer's
    // teardown sees no lingering handle.
    for (std::size_t slot = 0; slot < kSlots; ++slot) {
      if (peer_slot_[slot] != nullptr) {
        (void)hipIpcCloseMemHandle(peer_slot_[slot]);
        peer_slot_[slot] = nullptr;
      }
    }
  }
  header_->p2p_open[config_.rank].store(opened ? 1U : 2U,
                                        std::memory_order_release);
  // Both ranks have now answered: only a unanimous success uses peer access.
  if (!Spin(
          [this] {
            return header_->p2p_open[Peer()].load(
                       std::memory_order_acquire) != 0;
          },
          deadline, "ipc HIP IPC handle open", error)) {
    return false;
  }
  if (opened &&
      header_->p2p_open[Peer()].load(std::memory_order_acquire) == 1) {
    transport_ = Transport::kP2p;
    // The local receive slots stay allocated: P2P mode DMA's the peer's
    // exported buffer into them, so the GPU reads local GDDR6 and the copy
    // that releases the peer's window is complete when the exchange returns.
  } else if (opened) {
    for (std::size_t slot = 0; slot < kSlots; ++slot) {
      if (peer_slot_[slot] != nullptr) {
        (void)hipIpcCloseMemHandle(peer_slot_[slot]);
        peer_slot_[slot] = nullptr;
      }
    }
  }
  return true;
#else
  (void)use_p2p;
  (void)error;
  (void)deadline;
  header_->p2p_export[config_.rank].store(2, std::memory_order_release);
  header_->p2p_open[config_.rank].store(2, std::memory_order_release);
  return true;
#endif
}

std::string IpcCommunicator::BuildDescribe() const {
  const bool p2p = transport_ == Transport::kP2p;
  std::string text = p2p ? "ipc_p2p" : "ipc_shm";
  text += " dev=" + std::to_string(config_.device_index);
  if (header_ != nullptr) {
    text += " peer_dev=" + std::to_string(header_->rank_device[Peer()].load(
                                   std::memory_order_relaxed));
    text += " peer_pid=" + std::to_string(header_->rank_pid[Peer()].load(
                                   std::memory_order_relaxed));
  }
  text += " channel=" + config_.channel_name;
  // The resolved POSIX name, so a harness can check that teardown removed it.
  text += " shm=" + channel_;
  text += " max_bytes=" + std::to_string(max_bytes_);
  return text;
}

// ---------------------------------------------------------------------------
// Transport
// ---------------------------------------------------------------------------

bool IpcCommunicator::CopyAsync(void* destination, const void* source,
                                std::size_t bytes, int kind,
                                std::string* error) {
  if (bytes == 0) {
    return true;
  }
#if defined(ENGINE_ENABLE_HIP) && !defined(HY4_IPC_TEST_HOST_ONLY)
  if (hipMemcpyAsync(destination, source, bytes,
                     static_cast<hipMemcpyKind>(kind), copy_stream_) !=
          hipSuccess ||
      hipStreamSynchronize(copy_stream_) != hipSuccess) {
    (void)hipGetLastError();
    SetError(error, "the IPC staging copy failed");
    return false;
  }
#else
  (void)kind;
  (void)error;
  std::memcpy(destination, source, bytes);
#endif
  return true;
}

bool IpcCommunicator::StageSend(std::size_t slot, const float* data,
                                std::size_t bytes, hipStream_t stream,
                                bool ordered, std::string* error) {
  if (bytes == 0) {
    return true;
  }
#if defined(ENGINE_ENABLE_HIP) && !defined(HY4_IPC_TEST_HOST_ONLY)
  if (!ordered && hipStreamSynchronize(stream) != hipSuccess) {
    (void)hipGetLastError();
    SetError(error, "the stream carrying the IPC partial did not drain");
    return false;
  }
  // The partial is only visible to the peer after this copy has completed, so
  // the publish that follows cannot race the staging.
  if (transport_ == Transport::kP2p) {
    return CopyAsync(send_slot_[slot], data, bytes, kDeviceToDevice, error);
  }
  return CopyAsync(ShmPayload(config_.rank, slot), data, bytes, kDeviceToHost,
                   error);
#else
  (void)stream;
  (void)ordered;
  if (transport_ == Transport::kP2p) {
    return CopyAsync(send_slot_[slot], data, bytes, kDeviceToDevice, error);
  }
  return CopyAsync(ShmPayload(config_.rank, slot), data, bytes, 0, error);
#endif
}

bool IpcCommunicator::StageQueued(std::size_t slot, std::size_t bytes,
                                  std::string* error) {
  if (bytes == 0 || transport_ == Transport::kP2p) {
    // The GPU staged straight into the exported send buffer.
    return true;
  }
  // The GPU published `ready` with a release fence after writing the staging
  // buffer, so this copy observes those writes without touching the caller's
  // stream (which is spinning on WaitValue and would deadlock). The stage
  // kernel wrote the block sums right after the payload, and the peer's
  // `/tmp/hy4-ar-gate` check needs them, so the trailer crosses as well.
  const std::size_t copy_bytes =
      std::min(slot_stride_bytes_, bytes + SumTrailerBytes(bytes));
  return CopyAsync(ShmPayload(config_.rank, slot), send_slot_[slot], copy_bytes,
                   kDeviceToHost, error);
}

bool IpcCommunicator::AwaitSlotFree(std::size_t slot, std::uint64_t operation,
                                    const Clock::time_point& deadline,
                                    std::string* error) {
  if (operation <= kSlots) {
    return true;
  }
  const std::uint64_t previous = operation - kSlots;
  const std::uint32_t me = config_.rank;
  return Spin(
      [this, me, slot, previous] {
        return header_->slot_consumed[me][slot].load(
                   std::memory_order_acquire) >= previous;
      },
      deadline, "ipc slot reuse", error);
}

void IpcCommunicator::Publish(std::uint64_t scope_id,
                              std::uint64_t operation, std::size_t slot,
                              std::size_t bytes) {
  header_->slot_scope[config_.rank][slot].store(scope_id,
                                                std::memory_order_relaxed);
  header_->slot_bytes[config_.rank][slot].store(bytes,
                                                std::memory_order_relaxed);
  // Release: the peer must not read a scope or size that is newer than the
  // sequence that announced it.
  header_->slot_seq[config_.rank][slot].store(operation,
                                              std::memory_order_release);
}

bool IpcCommunicator::WaitQueuedIdle(std::string* error) {
  std::unique_lock jobs(jobs_mutex_);
  const bool idle = finished_ready_.wait_for(
      jobs, std::chrono::milliseconds(config_.timeout_ms), [this] {
        return queued_.load(std::memory_order_acquire) == 0 ||
               stopping_.load(std::memory_order_relaxed);
      });
  if (!idle) {
    SetError(error, "queued ipc exchanges did not drain in time");
    return false;
  }
  return true;
}

const float* IpcCommunicator::AwaitPeer(std::uint64_t scope_id,
                                        std::uint64_t operation,
                                        std::size_t slot, std::size_t bytes,
                                        const Clock::time_point& deadline,
                                        bool include_trailer,
                                        std::string* error) {
  const std::uint32_t peer = Peer();
  if (!Spin(
          [this, peer, slot, operation] {
            return header_->slot_seq[peer][slot].load(
                       std::memory_order_acquire) >= operation;
          },
          deadline, "ipc peer exchange", error)) {
    return nullptr;
  }
  const std::uint64_t peer_scope =
      header_->slot_scope[peer][slot].load(std::memory_order_acquire);
  const std::uint64_t peer_bytes =
      header_->slot_bytes[peer][slot].load(std::memory_order_acquire);
  if (peer_scope != scope_id) {
    SetError(error, "ipc peer exchange scope mismatch: local=" +
                        std::to_string(scope_id) +
                        " peer=" + std::to_string(peer_scope));
    return nullptr;
  }
  if (peer_bytes != bytes) {
    SetError(error, "ipc peer exchange size mismatch: local=" +
                        std::to_string(bytes) +
                        " peer=" + std::to_string(peer_bytes));
    return nullptr;
  }
  if (bytes != 0) {
    // A queued exchange's staging buffer carries the stage kernel's block sums
    // right after the payload, so the receiver's gate can check them; a
    // StartPartial/ExchangePartial caller's buffer has no trailer and must not
    // be read past its end.
    const std::size_t copy_bytes =
        include_trailer
            ? std::min(slot_stride_bytes_, bytes + SumTrailerBytes(bytes))
            : bytes;
    // The peer's partial is complete (it published `slot_seq` after staging
    // it) and is copied into this rank's own receive slot: in P2P mode with a
    // direct PCIe D2D DMA from the peer's exported GDDR6 window, otherwise out
    // of the host-pinned shared staging region. The copy returns only once it
    // has completed, which is what lets the acknowledgement below go out
    // immediately: the peer's window is consumed, so its next exchange may
    // reuse it.
    const bool copied =
        transport_ == Transport::kP2p
            ? CopyAsync(recv_slot_[slot], peer_slot_[slot], copy_bytes,
                        kDeviceToDevice, error)
            : CopyAsync(recv_slot_[slot], ShmPayload(peer, slot), copy_bytes,
                        kHostToDevice, error);
    if (!copied) {
      SetError(error, "the IPC staging copy of the peer partial failed");
      return nullptr;
    }
  }
  // The slot is now free for the peer's next exchange of this slot index.
  header_->slot_consumed[peer][slot].store(operation,
                                           std::memory_order_release);
  return PeerBuffer(slot);
}

const float* IpcCommunicator::ExchangeOne(Staging staging, const float* data,
                                          std::size_t bytes,
                                          std::size_t slot,
                                          std::uint64_t scope_id,
                                          std::uint64_t operation,
                                          hipStream_t stream, bool ordered,
                                          bool include_trailer,
                                          std::string* error) {
  const auto deadline =
      Clock::now() + std::chrono::milliseconds(config_.timeout_ms);
  if (!AwaitSlotFree(slot, operation, deadline, error)) {
    return nullptr;
  }
  switch (staging) {
    case Staging::kFromData:
      if (!StageSend(slot, data, bytes, stream, ordered, error)) {
        return nullptr;
      }
      break;
    case Staging::kFromDevice:
      if (!StageQueued(slot, bytes, error)) {
        return nullptr;
      }
      break;
    case Staging::kNone:
      break;
  }
  Publish(scope_id, operation, slot, bytes);
  return AwaitPeer(scope_id, operation, slot, bytes, deadline, include_trailer,
                   error);
}

// ---------------------------------------------------------------------------
// Queue helpers
// ---------------------------------------------------------------------------

bool IpcCommunicator::WaitGpuReady(std::size_t slot, std::uint64_t value,
                                   std::string* error) {
  const auto deadline =
      Clock::now() + std::chrono::milliseconds(config_.timeout_ms);
  const std::size_t offset = kReadyOffset + slot * kCacheLine;
  std::uint32_t spins = 0;
  while (true) {
    if (Flag<std::uint64_t>(offset).load(std::memory_order_acquire) >= value) {
      return true;
    }
    if (stopping_.load(std::memory_order_relaxed)) {
      SetError(error,
               "the IPC communicator stopped before the GPU staged a partial");
      return false;
    }
    if (Clock::now() >= deadline) {
      SetError(error,
               "the IPC communicator timed out waiting for the GPU to stage a "
               "partial");
      return false;
    }
    if (++spins < 2048) {
      std::this_thread::yield();
    } else {
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  }
}

void IpcCommunicator::StartWorkerIfNeeded() {
  if (worker_.joinable()) {
    return;
  }
  stopping_.store(false, std::memory_order_relaxed);
  worker_ = std::thread([this] { Work(); });
}

void IpcCommunicator::StopWorker() noexcept {
  {
    std::lock_guard lock(jobs_mutex_);
    stopping_.store(true, std::memory_order_relaxed);
  }
  jobs_ready_.notify_all();
  if (worker_.joinable()) {
    worker_.join();
  }
  finished_ready_.notify_all();
  if (flags_ != nullptr) {
    // Nothing will answer a wait still queued on a stream.
    for (std::size_t slot = 0; slot < kSlots; ++slot) {
      Flag<std::uint64_t>(kArrivedOffset + slot * kCacheLine)
          .store(std::numeric_limits<std::uint64_t>::max(),
                 std::memory_order_release);
    }
  }
}

void IpcCommunicator::Work() {
#if defined(ENGINE_ENABLE_HIP) && !defined(HY4_IPC_TEST_HOST_ONLY)
  // HIP device selection is thread-local: bind this worker thread to the rank's
  // GPU so Rank 1's async staging copies and event waits run on device 1.
  if (hipSetDevice(config_.device_index) != hipSuccess) {
    (void)hipGetLastError();
  }
#endif
  while (true) {
    Job job;
    {
      std::unique_lock lock(jobs_mutex_);
      jobs_ready_.wait(lock, [this] {
        return stopping_.load(std::memory_order_relaxed) || !jobs_.empty();
      });
      if (stopping_.load(std::memory_order_relaxed) && jobs_.empty()) {
        return;
      }
      job = jobs_.front();
      jobs_.pop_front();
    }
    Finished finished{};
    finished.bytes = job.bytes;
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
      if (WaitGpuReady(job.slot, FlagValue(job.operation_id),
                       &finished.error)) {
        // The GPU staged this exchange's payload and its block sums into the
        // slot and published `ready`; copying the slot (trailer included) and
        // acknowledging it is safe now, because the GPU stream of operation
        // `k + kSlots` cannot overwrite the slot before this rank observed the
        // stream's `WaitValue` for it.
        finished.peer = ExchangeOne(Staging::kFromDevice, nullptr, job.bytes,
                                    job.slot, job.scope_id, job.operation_id,
                                    nullptr, true, true, &finished.error);
      }
    } else {
#if defined(ENGINE_ENABLE_HIP) && !defined(HY4_IPC_TEST_HOST_ONLY)
      if (job.ready != nullptr &&
          (hipStreamWaitEvent(copy_stream_, job.ready, 0) != hipSuccess ||
           hipStreamSynchronize(copy_stream_) != hipSuccess)) {
        (void)hipGetLastError();
        finished.error = "the IPC staging event wait failed";
      }
#endif
      if (finished.error.empty()) {
        // StartPartial/ExchangePartial stage the caller's buffer, which holds
        // no checksum trailer: never read past its end.
        finished.peer = ExchangeOne(Staging::kFromData, job.data, job.bytes,
                                    job.slot, job.scope_id, job.operation_id,
                                    nullptr, true, false, &finished.error);
      }
    }
    const bool failed = finished.peer == nullptr;
    if (job.queued) {
      if (failed) {
        {
          std::lock_guard lock(mutex_);
          if (!poisoned_.load(std::memory_order_relaxed)) {
            poisoned_.store(true, std::memory_order_release);
            if (first_error_.empty()) {
              first_error_ = finished.error;
            }
          }
        }
        // Release every wait: the stream runs to its end and the caller learns
        // of the failure from CheckQueued.
        for (std::size_t s = 0; s < kSlots; ++s) {
          Flag<std::uint64_t>(kArrivedOffset + s * kCacheLine)
              .store(std::numeric_limits<std::uint64_t>::max(),
                     std::memory_order_release);
        }
      } else {
        Flag<std::uint64_t>(kArrivedOffset + job.slot * kCacheLine)
            .store(FlagValue(job.operation_id), std::memory_order_release);
      }
      if (queued_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::lock_guard jobs(jobs_mutex_);
        finished_ready_.notify_all();
      }
      continue;
    }
    if (failed) {
      std::lock_guard lock(mutex_);
      if (!poisoned_.load(std::memory_order_relaxed)) {
        poisoned_.store(true, std::memory_order_release);
        if (first_error_.empty()) {
          first_error_ = finished.error;
        }
      }
    }
    {
      std::lock_guard jobs(jobs_mutex_);
      finished_.push_back(std::move(finished));
    }
    finished_ready_.notify_all();
  }
}

// ---------------------------------------------------------------------------
// Communicator contract
// ---------------------------------------------------------------------------

bool IpcCommunicator::BeginOperation(std::uint64_t scope_id,
                                     std::string* error) {
  std::lock_guard lock(mutex_);
  if (header_ == nullptr) {
    SetError(error, "the IPC communicator is not initialized");
    return false;
  }
  if (poisoned_.load(std::memory_order_acquire)) {
    PoisonedError(error);
    return false;
  }
  if (bound_scope_valid_) {
    SetError(error, "ipc operation scope already bound to " +
                        std::to_string(bound_scope_));
    return false;
  }
  if (started_ != 0 || queued_.load(std::memory_order_acquire) != 0) {
    SetError(error, "ipc operation scope began with exchanges in flight");
    return false;
  }
  bound_scope_ = scope_id;
  bound_scope_valid_ = true;
  return true;
}

bool IpcCommunicator::EndOperation(std::uint64_t scope_id,
                                   std::string* error) {
  // Wait for any already-completed GPU queued exchanges whose worker thread
  // is finishing its final counter decrement before checking in-flight counts.
  if (queued_.load(std::memory_order_acquire) != 0) {
    if (!WaitQueuedIdle(error)) {
      std::lock_guard lock(mutex_);
      Poison(error, error != nullptr ? *error
                                     : "ipc operation scope ended with queued "
                                       "exchanges still in flight");
      return false;
    }
  }
  std::lock_guard lock(mutex_);
  if (poisoned_.load(std::memory_order_acquire)) {
    PoisonedError(error);
    return false;
  }
  if (!bound_scope_valid_) {
    SetError(error, "ipc operation scope is not bound");
    return false;
  }
  if (bound_scope_ != scope_id) {
    Poison(error, "ipc operation scope end mismatch: bound=" +
                      std::to_string(bound_scope_) +
                      " requested=" + std::to_string(scope_id));
    return false;
  }
  if (started_ != 0 || queued_.load(std::memory_order_acquire) != 0) {
    Poison(error, "ipc operation scope ended with exchanges in flight");
    return false;
  }
  bound_scope_valid_ = false;
  bound_scope_ = 0;
  return true;
}

bool IpcCommunicator::CheckExchange(const float* data, std::size_t bytes,
                                    std::string* error) {
  if (header_ == nullptr) {
    SetError(error, "the IPC communicator is not initialized");
    return false;
  }
  if (poisoned_.load(std::memory_order_acquire)) {
    PoisonedError(error);
    return false;
  }
  if (!bound_scope_valid_) {
    Poison(error, "ipc collective has no bound operation scope");
    return false;
  }
  if (bytes % sizeof(float) != 0 || (bytes != 0 && data == nullptr)) {
    Poison(error, "ipc exchange buffer is invalid");
    return false;
  }
  if (bytes > MaxPartialBytes()) {
    Poison(error, "ipc exchange of " + std::to_string(bytes) +
                      " bytes exceeds the " +
                      std::to_string(MaxPartialBytes()) + " byte limit");
    return false;
  }
  if (next_operation_ == std::numeric_limits<std::uint64_t>::max()) {
    Poison(error, "ipc collective operation sequence exhausted");
    return false;
  }
  return true;
}

const float* IpcCommunicator::ExchangePartial(const float* data,
                                              std::size_t bytes,
                                              hipStream_t stream,
                                              std::string* error) {
  std::lock_guard lock(mutex_);
  if (!CheckExchange(data, bytes, error)) {
    return nullptr;
  }
  if (started_ != 0 || queued_.load(std::memory_order_acquire) != 0) {
    Poison(error, "ipc exchange started with overlapped ones in flight");
    return nullptr;
  }
  const std::uint64_t operation = next_operation_;
  const float* peer =
      ExchangeOne(Staging::kFromData, data, bytes,
                  static_cast<std::size_t>(operation % kSlots), bound_scope_,
                  operation, stream, false, false, error);
  if (peer == nullptr) {
    // ExchangeOne reports its own reason; poison so the rest of the scope
    // cannot continue as if the exchange had happened.
    if (error != nullptr && !error->empty()) {
      std::string message = *error;
      Poison(error, std::move(message));
    } else {
      Poison(error, "the ipc exchange failed");
    }
    return nullptr;
  }
  ++next_operation_;
  return peer;
}

bool IpcCommunicator::StartPartial(const float* data, std::size_t bytes,
                                   hipStream_t stream, std::string* error) {
  std::lock_guard lock(mutex_);
  if (!CheckExchange(data, bytes, error)) {
    return false;
  }
  if (started_ >= kSlots) {
    Poison(error, "too many overlapped ipc exchanges in flight");
    return false;
  }
  if (queued_.load(std::memory_order_acquire) != 0) {
    Poison(error, "ipc overlapped exchange started with queued ones in flight");
    return false;
  }
  StartWorkerIfNeeded();
  if (!worker_.joinable()) {
    Poison(error, "the ipc exchange worker could not be started");
    return false;
  }
  const std::uint64_t operation = next_operation_;
  Job job;
  job.data = data;
  job.bytes = bytes;
  job.slot = static_cast<std::size_t>(operation % kSlots);
  job.scope_id = bound_scope_;
  job.operation_id = operation;
  job.ordered = true;
#if defined(ENGINE_ENABLE_HIP) && !defined(HY4_IPC_TEST_HOST_ONLY)
  // At most kSlots are in flight, so the exchange that last used this event
  // has finished and the worker no longer waits on it.
  if (hipEventRecord(ready_events_[job.slot], stream) != hipSuccess) {
    (void)hipGetLastError();
    Poison(error, "the ipc overlapped exchange event record failed");
    return false;
  }
  job.ready = ready_events_[job.slot];
#else
  (void)stream;
#endif
  {
    std::lock_guard jobs(jobs_mutex_);
    jobs_.push_back(job);
  }
  ++next_operation_;
  ++started_;
  jobs_ready_.notify_one();
  return true;
}

const float* IpcCommunicator::FinishPartial(std::size_t bytes,
                                            std::string* error) {
  {
    std::lock_guard lock(mutex_);
    if (started_ == 0) {
      Poison(error, "no overlapped ipc exchange is in flight");
      return nullptr;
    }
  }
  Finished finished;
  {
    std::unique_lock jobs(jobs_mutex_);
    if (!finished_ready_.wait_for(
            jobs, std::chrono::milliseconds(config_.timeout_ms), [this] {
              return !finished_.empty() ||
                     stopping_.load(std::memory_order_relaxed);
            })) {
      std::lock_guard lock(mutex_);
      Poison(error, "the overlapped ipc exchange timed out");
      return nullptr;
    }
    if (finished_.empty()) {
      std::lock_guard lock(mutex_);
      Poison(error, "the ipc exchange worker stopped");
      return nullptr;
    }
    finished = std::move(finished_.front());
    finished_.pop_front();
  }
  std::lock_guard lock(mutex_);
  --started_;
  if (finished.peer != nullptr && finished.bytes != bytes) {
    Poison(error, "overlapped ipc exchange size mismatch");
    return nullptr;
  }
  if (finished.peer == nullptr) {
    Poison(error, finished.error.empty() ? "the overlapped ipc exchange failed"
                                        : finished.error);
    return nullptr;
  }
  return finished.peer;
}

bool IpcCommunicator::QueuePartial(std::size_t bytes, QueuedPartial* partial,
                                   std::string* error) {
  std::lock_guard lock(mutex_);
  if (partial == nullptr) {
    Poison(error, "the queued ipc exchange has no partial to fill");
    return false;
  }
  if (!CheckExchange(SendBuffer(static_cast<std::size_t>(next_operation_ %
                                                         kSlots)),
                     bytes, error)) {
    return false;
  }
  if (started_ != 0) {
    Poison(error, "ipc exchange queued with overlapped ones in flight");
    return false;
  }
  // Do not cap queued_ at kSlots: a full 64-layer decode queues up to 128
  // sequential QueuePartial exchanges on one stream before CheckQueued(). The
  // GPU stream executes each StagePartial -> WaitValue -> Add in order, and
  // the worker thread processes `jobs_` in the same FIFO order.
  StartWorkerIfNeeded();
  if (!worker_.joinable()) {
    Poison(error, "the ipc exchange worker could not be started");
    return false;
  }
  const std::uint64_t operation = next_operation_;
  const std::size_t slot = static_cast<std::size_t>(operation % kSlots);
  auto* flags = static_cast<std::uint8_t*>(flags_device_);
  *partial = QueuedPartial{
      .send = reinterpret_cast<float*>(SendBuffer(slot)),
      .peer = reinterpret_cast<const float*>(PeerBuffer(slot)),
      .ready = reinterpret_cast<std::uint64_t*>(flags + kReadyOffset +
                                                slot * kCacheLine),
      .arrived = reinterpret_cast<const std::uint64_t*>(
          flags + kArrivedOffset + slot * kCacheLine),
      .value = FlagValue(operation),
      .arrivals = reinterpret_cast<std::uint32_t*>(
          static_cast<std::uint8_t*>(arrivals_) + slot * sizeof(std::uint32_t)),
      .timed_out = reinterpret_cast<std::uint32_t*>(flags + kTimedOutOffset +
                                                    slot * kCacheLine),
      .wait_ticks = wait_ticks_,
  };
  Job job;
  job.bytes = bytes;
  job.slot = slot;
  job.scope_id = bound_scope_;
  job.operation_id = operation;
  job.queued = true;
  {
    std::lock_guard jobs(jobs_mutex_);
    jobs_.push_back(job);
  }
  ++next_operation_;
  queued_.fetch_add(1, std::memory_order_release);
  jobs_ready_.notify_one();
  return true;
}

bool IpcCommunicator::CheckQueued(std::string* error) {
  // CheckQueued runs after the GPU stream has drained; wait for the worker
  // thread to retire the final queued job and settle its bookkeeping.
  if (queued_.load(std::memory_order_acquire) != 0) {
    if (!WaitQueuedIdle(error)) {
      std::lock_guard lock(mutex_);
      Poison(error, error != nullptr ? *error
                                     : "queued ipc exchanges timed out");
      return false;
    }
  }
  std::lock_guard lock(mutex_);
  if (poisoned_.load(std::memory_order_acquire)) {
    PoisonedError(error);
    return false;
  }
  for (std::size_t slot = 0; slot < kSlots; ++slot) {
    if (Flag<std::uint32_t>(kTimedOutOffset + slot * kCacheLine)
            .load(std::memory_order_acquire) != 0) {
      poisoned_.store(true, std::memory_order_release);
      if (first_error_.empty()) {
        first_error_ = "a GPU wait for a queued ipc exchange timed out";
      }
      PoisonedError(error);
      return false;
    }
  }
  return true;
}

void IpcCommunicator::Poison(std::string* error, std::string message) {
  poisoned_.store(true, std::memory_order_release);
  if (first_error_.empty()) {
    first_error_ = message;
  }
  SetError(error, std::move(message));
}

void IpcCommunicator::PoisonedError(std::string* error) const {
  SetError(error, first_error_.empty()
                      ? "the ipc communicator is poisoned"
                      : "the ipc communicator is poisoned: " + first_error_);
}

std::shared_ptr<qwen38_flash_next::rocm::Communicator> CreateIpcCommunicator(
    const IpcConfig& config, std::string* error) {
  if (error != nullptr) {
    error->clear();
  }
  auto communicator = std::make_shared<IpcCommunicator>(config);
  if (!communicator->Initialize(error)) {
    return nullptr;
  }
  return communicator;
}

#else  // defined(_WIN32)

std::shared_ptr<qwen38_flash_next::rocm::Communicator> CreateIpcCommunicator(
    const IpcConfig& config, std::string* error) {
  (void)config;
  SetError(error, "the HIP IPC communicator requires a POSIX host");
  return nullptr;
}

#endif  // defined(_WIN32)

}  // namespace gufo::models::hy4_flash::distributed
