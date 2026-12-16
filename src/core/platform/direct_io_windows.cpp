#include <malloc.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <new>
#include <system_error>
#include <utility>

#include "src/core/platform/direct_io.hpp"

namespace gufo::platform {
namespace {

bool EnvDisables(const char* name) noexcept {
  const char* value = std::getenv(name);
  return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
}

}  // namespace

bool Step35DirectIoEnabled() noexcept {
  if (EnvDisables("HY4_NO_STEP35") || EnvDisables("HY4_NO_STEP35_DIRECT_IO"))
    return false;
  std::error_code ec;
  if (std::filesystem::exists("/tmp/hy4-no-step35", ec))
    return false;
  ec.clear();
  if (std::filesystem::exists("/tmp/hy4-no-step35-direct-io", ec))
    return false;
  return true;
}

struct DirectIoRing::State {};

AlignedDirectBuffer::AlignedDirectBuffer(std::size_t bytes) {
  if (bytes == 0)
    return;
  if (bytes > std::numeric_limits<std::size_t>::max() - (kDirectIoAlign - 1))
    throw std::bad_alloc();
  const std::size_t alloc_bytes = AlignUpDirect(bytes);
  void* ptr = _aligned_malloc(alloc_bytes, kDirectIoAlign);
  if (ptr == nullptr)
    throw std::bad_alloc();
  std::memset(ptr, 0, alloc_bytes);
  data_ = static_cast<std::byte*>(ptr);
  size_ = bytes;
}

AlignedDirectBuffer::~AlignedDirectBuffer() {
  _aligned_free(data_);
}

AlignedDirectBuffer::AlignedDirectBuffer(AlignedDirectBuffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0)) {}

AlignedDirectBuffer& AlignedDirectBuffer::operator=(
    AlignedDirectBuffer&& other) noexcept {
  if (this != &other) {
    _aligned_free(data_);
    data_ = std::exchange(other.data_, nullptr);
    size_ = std::exchange(other.size_, 0);
  }
  return *this;
}

DirectIoRing::DirectIoRing(void* registered_base, std::size_t registered_bytes,
                           std::uint32_t entries) noexcept {
  (void)registered_base;
  (void)registered_bytes;
  (void)entries;
}

DirectIoRing::~DirectIoRing() {
  delete state_;
  state_ = nullptr;
}

DirectIoRing::DirectIoRing(DirectIoRing&& other) noexcept
    : state_(std::exchange(other.state_, nullptr)) {}

DirectIoRing& DirectIoRing::operator=(DirectIoRing&& other) noexcept {
  if (this != &other) {
    delete state_;
    state_ = std::exchange(other.state_, nullptr);
  }
  return *this;
}

bool DirectIoRing::UsingUring() const noexcept {
  return false;
}

bool DirectIoRing::BuffersRegistered() const noexcept {
  return false;
}

std::size_t DirectIoRing::ReadFull(PlatformFile file, std::uint64_t file_offset,
                                   void* dst, std::size_t io_bytes,
                                   std::error_code& ec) noexcept {
  ec.clear();
  if (io_bytes == 0)
    return 0;
  auto* out = static_cast<std::uint8_t*>(dst);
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
      if (read_ec)
        ec = read_ec;
      return total;
    }
    total += n;
    if (n < request && ((file_offset + total) % kDirectIoAlign) != 0)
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
  std::size_t total = 0;
  while (total < io_bytes) {
    std::error_code write_ec;
    std::size_t n = 0;
    do {
      n = WriteAt(file, file_offset + total, in + total, io_bytes - total,
                  write_ec);
    } while (n == 0 && write_ec == std::errc::interrupted);
    if (n == 0) {
      ec = write_ec ? write_ec
                    : std::make_error_code(std::errc::io_error);
      return false;
    }
    total += n;
  }
  return true;
}

}  // namespace gufo::platform
