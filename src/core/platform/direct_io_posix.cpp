#include <fcntl.h>
#include <unistd.h>

#if defined(__linux__)
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#endif

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <utility>
#include <vector>

#include "src/core/platform/direct_io.hpp"

namespace gufo::platform {
namespace {

bool EnvDisables(const char* name) noexcept {
  const char* value = std::getenv(name);
  return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
}

#if defined(__linux__)
constexpr std::size_t kMaxDirectChunk = 8ULL << 20;
constexpr std::size_t kMaxDirectStep = 1ULL << 29;

struct RingImpl {
  int ring = -1;
  void* sq_map = nullptr;
  std::size_t sq_map_size = 0;
  void* cq_map = nullptr;
  std::size_t cq_map_size = 0;
  void* sqes_map = nullptr;
  std::size_t sqes_map_size = 0;
  io_uring_sqe* sqes = nullptr;
  std::uint32_t* sq_head = nullptr;
  std::uint32_t* sq_tail = nullptr;
  std::uint32_t* sq_mask = nullptr;
  std::uint32_t* sq_array = nullptr;
  std::uint32_t* cq_head = nullptr;
  std::uint32_t* cq_tail = nullptr;
  std::uint32_t* cq_mask = nullptr;
  io_uring_cqe* cqes = nullptr;
  std::uint8_t* reg_base = nullptr;
  std::size_t reg_bytes = 0;
  bool buffers_registered = false;

  void Reset() noexcept {
    if (ring < 0)
      return;
    if (buffers_registered) {
      (void)::syscall(SYS_io_uring_register, ring, IORING_UNREGISTER_BUFFERS,
                      nullptr, 0);
      buffers_registered = false;
    }
    if (sqes_map != nullptr) {
      ::munmap(sqes_map, sqes_map_size);
      sqes_map = nullptr;
    }
    if (cq_map != nullptr) {
      ::munmap(cq_map, cq_map_size);
      cq_map = nullptr;
    }
    if (sq_map != nullptr) {
      ::munmap(sq_map, sq_map_size);
      sq_map = nullptr;
    }
    ::close(ring);
    ring = -1;
    sqes = nullptr;
    sq_head = nullptr;
    sq_tail = nullptr;
    sq_mask = nullptr;
    sq_array = nullptr;
    cq_head = nullptr;
    cq_tail = nullptr;
    cq_mask = nullptr;
    cqes = nullptr;
    reg_base = nullptr;
    reg_bytes = 0;
  }
};

bool SubmitAndWaitOne(RingImpl& r, std::uint8_t opcode, int fd,
                      std::uint64_t offset, void* addr, std::uint32_t len,
                      std::uint16_t buf_index, int* out_res) noexcept {
  const std::uint32_t tail = __atomic_load_n(r.sq_tail, __ATOMIC_RELAXED);
  const std::uint32_t index =
      tail & __atomic_load_n(r.sq_mask, __ATOMIC_RELAXED);
  io_uring_sqe* sqe = &r.sqes[index];
  std::memset(sqe, 0, sizeof(*sqe));
  sqe->opcode = opcode;
  sqe->fd = fd;
  sqe->off = offset;
  sqe->addr = reinterpret_cast<std::uint64_t>(addr);
  sqe->len = len;
  sqe->buf_index = buf_index;
  r.sq_array[index] = index;
  __atomic_store_n(r.sq_tail, tail + 1, __ATOMIC_RELEASE);

  std::uint32_t to_submit = 1;
  for (;;) {
    const long rc = ::syscall(SYS_io_uring_enter, r.ring, to_submit, 1,
                              IORING_ENTER_GETEVENTS, nullptr, 0);
    if (rc < 0) {
      if (errno != EINTR) {
        const int saved_errno = errno;
        const std::uint32_t sq_head =
            __atomic_load_n(r.sq_head, __ATOMIC_ACQUIRE);
        if (sq_head == tail) {
          __atomic_store_n(r.sq_tail, tail, __ATOMIC_RELEASE);
        } else {
          // The kernel consumed the SQE, so an operation may still be in
          // flight. Closing the ring cancels/drains it and forces subsequent
          // calls onto the synchronous fallback path.
          r.Reset();
        }
        errno = saved_errno;
        return false;
      }
      const std::uint32_t sq_head =
          __atomic_load_n(r.sq_head, __ATOMIC_ACQUIRE);
      const std::uint32_t pending =
          __atomic_load_n(r.sq_tail, __ATOMIC_ACQUIRE) - sq_head;
      to_submit = pending == 0 ? 0 : 1;
      continue;
    }
    const std::uint32_t head =
        __atomic_load_n(r.cq_head, __ATOMIC_ACQUIRE);
    if (__atomic_load_n(r.cq_tail, __ATOMIC_ACQUIRE) != head)
      break;
    to_submit = 0;
  }
  const std::uint32_t head = __atomic_load_n(r.cq_head, __ATOMIC_ACQUIRE);
  const io_uring_cqe* cqe =
      &r.cqes[head & __atomic_load_n(r.cq_mask, __ATOMIC_RELAXED)];
  *out_res = cqe->res;
  __atomic_store_n(r.cq_head, head + 1, __ATOMIC_RELEASE);
  return true;
}
#else
struct RingImpl {
  void Reset() noexcept {}
};
#endif

}  // namespace

bool Step35DirectIoEnabled() noexcept {
  if (EnvDisables("HY4_NO_STEP35") || EnvDisables("HY4_NO_STEP35_DIRECT_IO"))
    return false;
  if (::access("/tmp/hy4-no-step35", F_OK) == 0 ||
      ::access("/tmp/hy4-no-step35-direct-io", F_OK) == 0)
    return false;
  return true;
}

struct DirectIoRing::State {
  RingImpl impl;
};

AlignedDirectBuffer::AlignedDirectBuffer(std::size_t bytes) {
  if (bytes == 0)
    return;
  if (bytes > std::numeric_limits<std::size_t>::max() - (kDirectIoAlign - 1))
    throw std::bad_alloc();
  const std::size_t alloc_bytes = AlignUpDirect(bytes);
  void* ptr = nullptr;
  if (::posix_memalign(&ptr, kDirectIoAlign, alloc_bytes) != 0)
    throw std::bad_alloc();
  std::memset(ptr, 0, alloc_bytes);
  data_ = static_cast<std::byte*>(ptr);
  size_ = bytes;
}

AlignedDirectBuffer::~AlignedDirectBuffer() {
  std::free(data_);
}

AlignedDirectBuffer::AlignedDirectBuffer(AlignedDirectBuffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0)) {}

AlignedDirectBuffer& AlignedDirectBuffer::operator=(
    AlignedDirectBuffer&& other) noexcept {
  if (this != &other) {
    std::free(data_);
    data_ = std::exchange(other.data_, nullptr);
    size_ = std::exchange(other.size_, 0);
  }
  return *this;
}

DirectIoRing::DirectIoRing(void* registered_base, std::size_t registered_bytes,
                           std::uint32_t entries) noexcept {
#if defined(__linux__)
  State* state = new (std::nothrow) State{};
  if (state == nullptr)
    return;
  RingImpl& r = state->impl;
  const std::uint32_t entry_count =
      std::clamp<std::uint32_t>(entries, 2u, 256u);
  io_uring_params params{};
  const int ring = static_cast<int>(
      ::syscall(SYS_io_uring_setup, entry_count, &params));
  if (ring < 0) {
    delete state;
    return;
  }
  r.ring = ring;

  std::size_t sq_ring_size = static_cast<std::size_t>(params.sq_off.array) +
                             static_cast<std::size_t>(params.sq_entries) *
                                 sizeof(std::uint32_t);
  std::size_t cq_ring_size = static_cast<std::size_t>(params.cq_off.cqes) +
                             static_cast<std::size_t>(params.cq_entries) *
                                 sizeof(io_uring_cqe);
  bool single_map = false;
#ifdef IORING_FEAT_SINGLE_MMAP
  single_map = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
#endif
  if (single_map && cq_ring_size > sq_ring_size)
    sq_ring_size = cq_ring_size;

  void* sq_map = ::mmap(nullptr, sq_ring_size, PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_POPULATE, ring, IORING_OFF_SQ_RING);
  if (sq_map == MAP_FAILED) {
    r.Reset();
    delete state;
    return;
  }
  r.sq_map = sq_map;
  r.sq_map_size = sq_ring_size;

  void* cq_map = sq_map;
  if (!single_map) {
    cq_map = ::mmap(nullptr, cq_ring_size, PROT_READ | PROT_WRITE,
                    MAP_SHARED | MAP_POPULATE, ring, IORING_OFF_CQ_RING);
    if (cq_map == MAP_FAILED) {
      r.Reset();
      delete state;
      return;
    }
    r.cq_map = cq_map;
    r.cq_map_size = cq_ring_size;
  }

  auto* sq_bytes = static_cast<std::uint8_t*>(sq_map);
  auto* cq_bytes = static_cast<std::uint8_t*>(cq_map);
  r.sq_head = reinterpret_cast<std::uint32_t*>(sq_bytes + params.sq_off.head);
  r.sq_tail = reinterpret_cast<std::uint32_t*>(sq_bytes + params.sq_off.tail);
  r.sq_mask =
      reinterpret_cast<std::uint32_t*>(sq_bytes + params.sq_off.ring_mask);
  r.sq_array =
      reinterpret_cast<std::uint32_t*>(sq_bytes + params.sq_off.array);
  r.cq_head = reinterpret_cast<std::uint32_t*>(cq_bytes + params.cq_off.head);
  r.cq_tail = reinterpret_cast<std::uint32_t*>(cq_bytes + params.cq_off.tail);
  r.cq_mask =
      reinterpret_cast<std::uint32_t*>(cq_bytes + params.cq_off.ring_mask);
  r.cqes = reinterpret_cast<io_uring_cqe*>(cq_bytes + params.cq_off.cqes);

  const std::size_t sqes_size =
      static_cast<std::size_t>(params.sq_entries) * sizeof(io_uring_sqe);
  void* sqes_map = ::mmap(nullptr, sqes_size, PROT_READ | PROT_WRITE,
                          MAP_SHARED | MAP_POPULATE, ring, IORING_OFF_SQES);
  if (sqes_map == MAP_FAILED) {
    r.Reset();
    delete state;
    return;
  }
  r.sqes_map = sqes_map;
  r.sqes_map_size = sqes_size;
  r.sqes = static_cast<io_uring_sqe*>(sqes_map);

  if (registered_base != nullptr && registered_bytes > 0) {
    try {
      std::vector<iovec> iovs;
      iovs.reserve((registered_bytes + kMaxDirectChunk - 1) /
                   kMaxDirectChunk);
      for (std::size_t offset = 0; offset < registered_bytes;) {
        const std::size_t length =
            std::min(kMaxDirectChunk, registered_bytes - offset);
        iovs.push_back({static_cast<std::uint8_t*>(registered_base) + offset,
                        length});
        offset += length;
      }
      if (::syscall(SYS_io_uring_register, ring, IORING_REGISTER_BUFFERS,
                    iovs.data(), static_cast<unsigned>(iovs.size())) == 0) {
        r.reg_base = static_cast<std::uint8_t*>(registered_base);
        r.reg_bytes = registered_bytes;
        r.buffers_registered = true;
      }
    } catch (const std::bad_alloc&) {
      // Keep the ring; IORING_OP_READ/WRITE remains available unregistered.
    }
  }
  state_ = state;
#else
  (void)registered_base;
  (void)registered_bytes;
  (void)entries;
#endif
}

DirectIoRing::~DirectIoRing() {
  if (state_ != nullptr) {
    state_->impl.Reset();
    delete state_;
    state_ = nullptr;
  }
}

DirectIoRing::DirectIoRing(DirectIoRing&& other) noexcept
    : state_(std::exchange(other.state_, nullptr)) {}

DirectIoRing& DirectIoRing::operator=(DirectIoRing&& other) noexcept {
  if (this != &other) {
    if (state_ != nullptr) {
      state_->impl.Reset();
      delete state_;
    }
    state_ = std::exchange(other.state_, nullptr);
  }
  return *this;
}

bool DirectIoRing::UsingUring() const noexcept {
#if defined(__linux__)
  return state_ != nullptr && state_->impl.ring >= 0;
#else
  return false;
#endif
}

bool DirectIoRing::BuffersRegistered() const noexcept {
#if defined(__linux__)
  return state_ != nullptr && state_->impl.ring >= 0 &&
         state_->impl.buffers_registered;
#else
  return false;
#endif
}

std::size_t DirectIoRing::ReadFull(PlatformFile file, std::uint64_t file_offset,
                                   void* dst, std::size_t io_bytes,
                                   std::error_code& ec) noexcept {
  ec.clear();
  if (io_bytes == 0)
    return 0;
  auto* out = static_cast<std::uint8_t*>(dst);
  bool stripped_direct = false;
#if defined(__linux__)
  if (state_ != nullptr && state_->impl.ring >= 0 && Step35DirectIoEnabled()) {
    RingImpl& r = state_->impl;
    const auto out_addr = reinterpret_cast<std::uintptr_t>(out);
    const auto reg_addr = reinterpret_cast<std::uintptr_t>(r.reg_base);
    const bool use_fixed =
        r.buffers_registered && r.reg_base != nullptr && out_addr >= reg_addr &&
        out_addr - reg_addr <= r.reg_bytes &&
        io_bytes <= r.reg_bytes - (out_addr - reg_addr);
    std::size_t total = 0;
    while (total < io_bytes) {
      const std::size_t remaining = io_bytes - total;
      std::size_t step = 0;
      std::uint16_t buf_index = 0;
      if (use_fixed) {
        const std::size_t rel = (out_addr + total) - reg_addr;
        const std::size_t index = rel / kMaxDirectChunk;
        buf_index = static_cast<std::uint16_t>(index);
        const std::size_t chunk_remaining =
            (index + 1) * kMaxDirectChunk - rel;
        step = std::min(std::min(remaining, chunk_remaining), kMaxDirectStep);
      } else {
        step = std::min(remaining, kMaxDirectStep);
      }
      const std::uint8_t opcode =
          use_fixed ? IORING_OP_READ_FIXED : IORING_OP_READ;
      int result = 0;
      for (;;) {
        if (!SubmitAndWaitOne(r, opcode, static_cast<int>(file),
                              file_offset + total, out + total,
                              static_cast<std::uint32_t>(step),
                              use_fixed ? buf_index : 0, &result)) {
          ec = std::error_code(errno, std::generic_category());
          return total;
        }
        if (result != -EINTR)
          break;
      }
      if (result < 0) {
        if (result == -EINVAL && total == 0 && !stripped_direct) {
#if defined(__linux__) && defined(O_DIRECT)
          const int fl = ::fcntl(static_cast<int>(file), F_GETFL);
          if (fl >= 0 && (fl & O_DIRECT) != 0 &&
              ::fcntl(static_cast<int>(file), F_SETFL, fl & ~O_DIRECT) == 0) {
            stripped_direct = true;
            continue;
          }
#endif
        }
        ec = std::error_code(-result, std::generic_category());
        return total;
      }
      if (result == 0)
        return total;
      total += static_cast<std::size_t>(result);
      if (static_cast<std::size_t>(result) < step &&
          ((file_offset + total) % kDirectIoAlign) != 0)
        return total;
    }
    return total;
  }
#endif
  std::size_t total = 0;
  while (total < io_bytes) {
    const std::size_t remaining = io_bytes - total;
    const std::size_t request =
        std::min(remaining, static_cast<std::size_t>(0x7ffff000));
    std::error_code read_ec;
    std::size_t n = 0;
    do {
      n = ReadAt(file, file_offset + total, out + total, request, read_ec);
    } while (n == 0 && read_ec == std::errc::interrupted);
    if (n == 0) {
      if (read_ec == std::errc::invalid_argument && total == 0 &&
          !stripped_direct) {
#if defined(__linux__) && defined(O_DIRECT)
        const int fl = ::fcntl(static_cast<int>(file), F_GETFL);
        if (fl >= 0 && (fl & O_DIRECT) != 0 &&
            ::fcntl(static_cast<int>(file), F_SETFL, fl & ~O_DIRECT) == 0) {
          stripped_direct = true;
          continue;
        }
#endif
      }
      if (read_ec)
        ec = read_ec;
      return total;
    }
    total += n;
    if (n < request &&
        ((file_offset + total) % kDirectIoAlign) != 0)
      return total;
  }
  return total;
}

bool DirectIoRing::WriteFull(PlatformFile file, std::uint64_t file_offset,
                             const void* src, std::size_t io_bytes,
                             std::error_code& ec) noexcept {
  ec.clear();
  if (io_bytes == 0)
    return true;
  const auto* in = static_cast<const std::uint8_t*>(src);
  bool stripped_direct = false;
#if defined(__linux__)
  if (state_ != nullptr && state_->impl.ring >= 0 && Step35DirectIoEnabled()) {
    RingImpl& r = state_->impl;
    const auto in_addr = reinterpret_cast<std::uintptr_t>(in);
    const auto reg_addr = reinterpret_cast<std::uintptr_t>(r.reg_base);
    const bool use_fixed =
        r.buffers_registered && r.reg_base != nullptr && in_addr >= reg_addr &&
        in_addr - reg_addr <= r.reg_bytes &&
        io_bytes <= r.reg_bytes - (in_addr - reg_addr);
    std::size_t total = 0;
    while (total < io_bytes) {
      const std::size_t remaining = io_bytes - total;
      std::size_t step = 0;
      std::uint16_t buf_index = 0;
      if (use_fixed) {
        const std::size_t rel = (in_addr + total) - reg_addr;
        const std::size_t index = rel / kMaxDirectChunk;
        buf_index = static_cast<std::uint16_t>(index);
        const std::size_t chunk_remaining =
            (index + 1) * kMaxDirectChunk - rel;
        step = std::min(std::min(remaining, chunk_remaining), kMaxDirectStep);
      } else {
        step = std::min(remaining, kMaxDirectStep);
      }
      const std::uint8_t opcode =
          use_fixed ? IORING_OP_WRITE_FIXED : IORING_OP_WRITE;
      int result = 0;
      for (;;) {
        if (!SubmitAndWaitOne(r, opcode, static_cast<int>(file),
                              file_offset + total,
                              const_cast<std::uint8_t*>(in + total),
                              static_cast<std::uint32_t>(step),
                              use_fixed ? buf_index : 0, &result)) {
          ec = std::error_code(errno, std::generic_category());
          return false;
        }
        if (result != -EINTR)
          break;
      }
      if (result < 0) {
        if (result == -EINVAL && total == 0 && !stripped_direct) {
#if defined(__linux__) && defined(O_DIRECT)
          const int fl = ::fcntl(static_cast<int>(file), F_GETFL);
          if (fl >= 0 && (fl & O_DIRECT) != 0 &&
              ::fcntl(static_cast<int>(file), F_SETFL, fl & ~O_DIRECT) == 0) {
            stripped_direct = true;
            continue;
          }
#endif
        }
        ec = std::error_code(-result, std::generic_category());
        return false;
      }
      if (result == 0) {
        ec = std::make_error_code(std::errc::io_error);
        return false;
      }
      total += static_cast<std::size_t>(result);
    }
    return true;
  }
#endif
  std::size_t total = 0;
  while (total < io_bytes) {
    std::error_code write_ec;
    std::size_t n = 0;
    do {
      n = WriteAt(file, file_offset + total, in + total, io_bytes - total,
                  write_ec);
    } while (n == 0 && write_ec == std::errc::interrupted);
    if (n == 0) {
      if (write_ec == std::errc::invalid_argument && total == 0 &&
          !stripped_direct) {
#if defined(__linux__) && defined(O_DIRECT)
        const int fl = ::fcntl(static_cast<int>(file), F_GETFL);
        if (fl >= 0 && (fl & O_DIRECT) != 0 &&
            ::fcntl(static_cast<int>(file), F_SETFL, fl & ~O_DIRECT) == 0) {
          stripped_direct = true;
          continue;
        }
#endif
      }
      ec = write_ec ? write_ec
                    : std::make_error_code(std::errc::io_error);
      return false;
    }
    total += n;
  }
  return true;
}

}  // namespace gufo::platform
