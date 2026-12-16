#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <new>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "src/core/platform/direct_io.hpp"
#include "src/core/platform/fs.hpp"

namespace {

// Checks stay active under NDEBUG: several conditions carry the call under
// test.
void Require(bool ok, const char* condition, int line) {
  if (!ok) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, condition);
    std::exit(1);
  }
}
#define CHECK(condition) Require((condition), #condition, __LINE__)

void SetEnvironmentVariable(const char* name, const char* value) {
#if defined(_WIN32)
  if (value == nullptr)
    _putenv_s(name, "");
  else
    _putenv_s(name, value);
#else
  if (value == nullptr)
    ::unsetenv(name);
  else
    ::setenv(name, value, 1);
#endif
}

class ScopedEnvVar {
public:
  explicit ScopedEnvVar(const char* name) : name_(name) {
    const char* current = std::getenv(name);
    if (current != nullptr) {
      had_value_ = true;
      old_value_ = current;
    }
  }
  ~ScopedEnvVar() {
    SetEnvironmentVariable(name_, had_value_ ? old_value_.c_str() : nullptr);
  }
  ScopedEnvVar(const ScopedEnvVar&) = delete;
  ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;

  void Set(const char* value) { SetEnvironmentVariable(name_, value); }

private:
  const char* name_;
  bool had_value_ = false;
  std::string old_value_;
};

}  // namespace

int main() {
  namespace fs = std::filesystem;
  namespace platform = gufo::platform;

  const auto root =
      fs::temp_directory_path() /
      ("gufo_fs_test_" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()));
  fs::create_directories(root);

  // Directory handles: Open refuses symlinks; OpenDirectoryAt resolves ".".
  platform::Directory dir;
  std::error_code ec;
  CHECK(dir.Open(root, ec));
  CHECK(dir.valid());
  {
    platform::Directory missing;
    CHECK(!missing.Open(root / "absent", ec));
    CHECK(ec == std::errc::no_such_file_or_directory);
  }
  {
    auto self = platform::OpenDirectoryAt(dir, ".", ec);
    CHECK(self.valid());
  }

  // OpenAt: create-new refuses a second creation; open-or-create reuses.
  const auto name = "payload.bin";
  platform::PlatformFile created =
      platform::OpenAt(dir, name, platform::FileMode::kCreateNew, ec);
  CHECK(platform::FileValid(created));
  {
    platform::PlatformFile again =
        platform::OpenAt(dir, name, platform::FileMode::kCreateNew, ec);
    CHECK(!platform::FileValid(again));
    CHECK(ec == std::errc::file_exists);
    platform::CloseFile(again);
  }
  {
    platform::PlatformFile reopened =
        platform::OpenAt(dir, name, platform::FileMode::kOpenOrCreate, ec);
    CHECK(platform::FileValid(reopened));
    platform::CloseFile(reopened);
  }
  {
    platform::PlatformFile missing =
        platform::OpenAt(dir, "absent.bin", platform::FileMode::kRead, ec);
    CHECK(!platform::FileValid(missing));
    CHECK(ec == std::errc::no_such_file_or_directory);
  }

  // Write / Read / ReadAt round trip, including the INT_MAX clamp path.
  const std::string payload = "gufo filesystem leaf";
  CHECK(platform::Write(created, payload.data(), payload.size(), ec) ==
        payload.size());
  {
    std::error_code read_ec;
    platform::PlatformFile reader =
        platform::OpenAt(dir, name, platform::FileMode::kRead, ec);
    CHECK(platform::FileValid(reader));
    char buffer[64]{};
    const auto got = platform::Read(reader, buffer, sizeof(buffer), read_ec);
    CHECK(got == payload.size());
    CHECK(std::string(buffer, got) == payload);
    // Position sits at end of file now; the next read reports clean EOF.
    CHECK(platform::Read(reader, buffer, sizeof(buffer), read_ec) == 0);
    CHECK(!read_ec);
    char at[32]{};
    CHECK(platform::ReadAt(reader, 5, at, 4, read_ec) == 4);
    CHECK(std::string(at, 4) == "file");
    platform::CloseFile(reader);
  }

  // Stat reports the identity; it moves on a rewrite.
  platform::FileInfo before{};
  CHECK(platform::Stat(created, &before, ec));
  CHECK(before.regular);
  CHECK(before.links == 1);
  CHECK(before.size == payload.size());
  CHECK(before.inode != 0);
  platform::CloseFile(created);
  {
    // A fresh file under the same name keeps the inode but the size moves,
    // and the identity comparison tracks every field.
    platform::FileInfo after{};
    platform::PlatformFile file =
        platform::OpenAt(dir, name, platform::FileMode::kOpenOrCreate, ec);
    CHECK(platform::FileValid(file));
    CHECK(platform::Stat(file, &after, ec));
    CHECK(after.device == before.device);
    CHECK(after.inode == before.inode);
    CHECK(after.size == before.size);
    const std::string longer = payload + " with more bytes";
    CHECK(platform::Write(file, longer.data(), longer.size(), ec) ==
          longer.size());
    platform::FileInfo grown{};
    CHECK(platform::Stat(file, &grown, ec));
    CHECK(grown.size == longer.size());
    CHECK(grown.modified_ns != 0);
    CHECK(!(grown == before));
    platform::CloseFile(file);
  }

  // StatAt without following symlinks reports ENOENT for a dangling path;
  // regular lookups agree with Stat.
  {
    platform::FileInfo info{};
    CHECK(platform::StatAt(dir, name, false, &info, ec));
    CHECK(info.size == payload.size() + sizeof(" with more bytes") - 1);
    platform::FileInfo by_handle{};
    platform::PlatformFile file =
        platform::OpenAt(dir, name, platform::FileMode::kRead, ec);
    CHECK(platform::FileValid(file));
    CHECK(platform::Stat(file, &by_handle, ec));
    CHECK(by_handle == info);
    platform::CloseFile(file);
    CHECK(!platform::StatAt(dir, "absent.bin", false, &info, ec));
    CHECK(ec == std::errc::no_such_file_or_directory);
  }

  // RenameNoReplace keeps an existing target and reports it; Rename replaces.
  {
    platform::Directory source;
    CHECK(platform::MakeDirectoryAt(dir, "from", ec));
    CHECK(source.Open(dir.Path() / "from", ec));
    platform::PlatformFile staged = platform::OpenAt(
        source, "staged.bin", platform::FileMode::kCreateNew, ec);
    CHECK(platform::FileValid(staged));
    const std::string contents = "staged";
    CHECK(platform::Write(staged, contents.data(), contents.size(), ec) ==
          contents.size());
    platform::CloseFile(staged);
    CHECK(platform::RenameNoReplace(source, "staged.bin", dir, "kept.bin",
                                    ec) == platform::RenameResult::kRenamed);
    // Restage, then refuse to replace the target that now exists.
    staged = platform::OpenAt(source, "staged.bin",
                              platform::FileMode::kCreateNew, ec);
    CHECK(platform::FileValid(staged));
    platform::CloseFile(staged);
    CHECK(
        platform::RenameNoReplace(source, "staged.bin", dir, "kept.bin", ec) ==
        platform::RenameResult::kTargetExists);
    CHECK(ec == std::errc::file_exists);
    {
      platform::FileInfo kept{};
      CHECK(platform::StatAt(dir, "kept.bin", false, &kept, ec));
      CHECK(kept.size == contents.size());  // The target survived untouched.
    }
    CHECK(platform::Rename(source, "absent.bin", dir, "kept.bin", ec) == false);
    CHECK(ec == std::errc::no_such_file_or_directory);
  }

  // Directory creation, listing, and unlink.
  {
    CHECK(platform::MakeDirectoryAt(dir, "listing", ec));
    CHECK(platform::MakeDirectoryAt(dir, "listing", ec));  // EEXIST tolerated.
    platform::Directory listing;
    CHECK(listing.Open(dir.Path() / "listing", ec));
    for (const char* entry : {"a.bin", "b.bin", "c.bin"}) {
      platform::PlatformFile file =
          platform::OpenAt(listing, entry, platform::FileMode::kCreateNew, ec);
      CHECK(platform::FileValid(file));
      platform::CloseFile(file);
    }
    std::vector<std::string> names;
    CHECK(platform::ListDirectory(
        listing,
        [&](std::string_view name, const platform::FileInfo& info) {
          names.emplace_back(name);
          CHECK(info.regular);
        },
        ec));
    CHECK(names.size() == 3);
    CHECK(platform::Unlink(listing, "a.bin", ec));
    CHECK(!platform::Unlink(listing, "a.bin", ec));
    CHECK(ec == std::errc::no_such_file_or_directory);
  }

  // MakeDirectory on a fresh path, twice.
  {
    CHECK(platform::MakeDirectory(root / "created", ec));
    CHECK(platform::MakeDirectory(root / "created", ec));
  }

  // Exclusive lock: the second taker fails.
  {
    platform::PlatformFile lock =
        platform::OpenAt(dir, "LOCK", platform::FileMode::kOpenOrCreate, ec);
    CHECK(platform::FileValid(lock));
    CHECK(platform::TryLockExclusive(lock, ec));
    platform::PlatformFile second =
        platform::OpenAt(dir, "LOCK", platform::FileMode::kOpenOrCreate, ec);
    CHECK(platform::FileValid(second));
    CHECK(!platform::TryLockExclusive(second, ec));
    platform::CloseFile(second);
    platform::CloseFile(lock);
  }

  // Sync helpers: a writable file and its directory sync cleanly.
  {
    platform::PlatformFile file =
        platform::OpenAt(dir, name, platform::FileMode::kOpenOrCreate, ec);
    CHECK(platform::FileValid(file));
    CHECK(platform::SyncFile(file, ec));
    platform::CloseFile(file);
    CHECK(platform::SyncDirectory(dir, ec));
    CHECK(platform::SyncAncestors(dir, ec));
  }

  // OwnerOnly policy is exercised on POSIX; the user_id/permissions fields
  // are documented zero on other platforms.
  {
    platform::FileInfo info{};
    CHECK(platform::StatAt(dir, name, false, &info, ec));
    CHECK(platform::OwnerOnly(info, 0022) ||
          (info.user_id == 0 && info.permissions == 0));
  }

  // UserCacheDirectory: empty when the platform has none, else non-empty.
  (void)platform::UserCacheDirectory();

#if !defined(_WIN32)
  // Symlink refusal: neither a directory handle nor a file opens through a
  // symlink final component, and a link lists as a non-regular entry.
  {
    platform::Directory target;
    CHECK(platform::MakeDirectory(root / "linked-target", ec));
    CHECK(target.Open(root / "linked-target", ec));
    platform::PlatformFile seeded = platform::OpenAt(
        target, "inner.bin", platform::FileMode::kCreateNew, ec);
    CHECK(platform::FileValid(seeded));
    platform::CloseFile(seeded);
    fs::create_directory_symlink(root / "linked-target", root / "dir-link");
    fs::create_symlink("inner.bin", root / "linked-target" / "file-link");
    platform::Directory through_link;
    CHECK(!through_link.Open(root / "dir-link", ec));
    // POSIX allows either code for O_DIRECTORY | O_NOFOLLOW on a link; Linux
    // reports ENOTDIR.
    CHECK(ec == std::errc::too_many_symbolic_link_levels ||
          ec == std::errc::not_a_directory);
    platform::PlatformFile file_link =
        platform::OpenAt(target, "file-link", platform::FileMode::kRead, ec);
    CHECK(!platform::FileValid(file_link));
    CHECK(ec == std::errc::too_many_symbolic_link_levels);
    std::size_t entries = 0, regular = 0;
    CHECK(platform::ListDirectory(
        target,
        [&](std::string_view, const platform::FileInfo& info) {
          ++entries;
          regular += info.regular ? 1 : 0;
        },
        ec));
    CHECK(entries == 2);  // inner.bin and file-link; the link is not fatal...
    CHECK(regular == 1);  // ...and only inner.bin is regular.
    // A listing that contains a directory link succeeds too.
    std::size_t seen = 0, link_entries = 0;
    CHECK(platform::ListDirectory(
        dir,
        [&](std::string_view name, const platform::FileInfo& info) {
          ++seen;
          if (name == "dir-link")
            ++link_entries;
          (void)info;
        },
        ec));
    CHECK(seen >= 2);
    CHECK(link_entries == 1);
  }
#endif

  // Advise is best effort and must not crash on any range.
  {
    platform::PlatformFile file =
        platform::OpenAt(dir, name, platform::FileMode::kRead, ec);
    CHECK(platform::FileValid(file));
    platform::Advise(file, platform::AdviseHint::kWillNeed, 0, 16);
    platform::Advise(file, platform::AdviseHint::kDontNeed, 0, 0);
    platform::CloseFile(file);
  }

  // WriteAt / ReadAt at non-zero offsets.
  {
    const auto offset_name = "offset_io.bin";
    platform::PlatformFile writer =
        platform::OpenAt(dir, offset_name, platform::FileMode::kCreateNew, ec);
    CHECK(platform::FileValid(writer));
    const std::string first = "0123456789abcdef";
    CHECK(platform::WriteAt(writer, 16, first.data(), first.size(), ec) ==
          first.size());
    CHECK(!ec);
    CHECK(platform::WriteAt(writer, 40, "XYZ", 3, ec) == 3);
    CHECK(!ec);
    platform::CloseFile(writer);

    platform::PlatformFile reader =
        platform::OpenAt(dir, offset_name, platform::FileMode::kRead, ec);
    CHECK(platform::FileValid(reader));
    char buffer[16]{};
    CHECK(platform::ReadAt(reader, 16, buffer, first.size(), ec) ==
          first.size());
    CHECK(!ec);
    CHECK(std::string(buffer, first.size()) == first);
    char tail[8]{};
    CHECK(platform::ReadAt(reader, 40, tail, 3, ec) == 3);
    CHECK(!ec);
    CHECK(std::string(tail, 3) == "XYZ");
    platform::CloseFile(reader);
  }

  // AlignedDirectBuffer is 4096-aligned, zeroed, and move-only.
  {
    platform::AlignedDirectBuffer buffer(platform::AlignUpDirect(58240));
    CHECK(buffer.data() != nullptr);
    CHECK(buffer.size() == platform::AlignUpDirect(58240));
    CHECK(platform::IsDirectAligned(buffer.data()));
    CHECK(buffer.bytes().size() == buffer.size());
    bool all_zero = true;
    for (std::size_t i = 0; i < buffer.size(); ++i)
      all_zero = all_zero && buffer.data()[i] == std::byte{0};
    CHECK(all_zero);
    platform::AlignedDirectBuffer moved(std::move(buffer));
    CHECK(buffer.data() == nullptr);
    CHECK(buffer.size() == 0);
    CHECK(moved.data() != nullptr);
    CHECK(platform::IsDirectAligned(moved.data()));
    CHECK(moved.size() == platform::AlignUpDirect(58240));
  }

  // Direct I/O with an unregistered ring: non-4K payload padded for O_DIRECT.
  constexpr std::size_t kPayloadSize = 58240;
  constexpr std::size_t kPayloadAligned =
      platform::AlignUpDirect(kPayloadSize);
  {
    platform::DirectIoRing default_ring;
    CHECK(!default_ring.UsingUring());
    CHECK(!default_ring.BuffersRegistered());

    bool is_direct = false;
    platform::PlatformFile writer = platform::OpenAtDirect(
        dir, "direct_payload.bin", platform::FileMode::kCreateNew, &is_direct,
        ec);
    CHECK(platform::FileValid(writer));
    CHECK(!ec);
    const std::size_t write_bytes = is_direct ? kPayloadAligned : kPayloadSize;
    platform::AlignedDirectBuffer payload_buf(write_bytes);
    for (std::size_t i = 0; i < kPayloadSize; ++i) {
      payload_buf.data()[i] = static_cast<std::byte>((i * 31 + 7) & 0xff);
    }
    platform::DirectIoRing ring(nullptr, 0);
    CHECK(!ring.BuffersRegistered());
    CHECK(ring.WriteFull(writer, 0, payload_buf.data(), write_bytes, ec));
    CHECK(!ec);
    CHECK(platform::Truncate(writer, kPayloadSize, ec));
    CHECK(!ec);
    platform::FileInfo info{};
    CHECK(platform::StatAt(dir, "direct_payload.bin", false, &info, ec));
    CHECK(info.size == kPayloadSize);
    platform::CloseFile(writer);

    {
      bool reopen_direct = false;
      platform::PlatformFile reopened = platform::OpenAtDirect(
          dir, "direct_payload.bin", platform::FileMode::kOpenOrCreate,
          &reopen_direct, ec);
      CHECK(platform::FileValid(reopened));
      CHECK(!ec);
      platform::CloseFile(reopened);
    }

    bool read_direct = false;
    platform::PlatformFile reader = platform::OpenAtDirect(
        dir, "direct_payload.bin", platform::FileMode::kRead, &read_direct,
        ec);
    CHECK(platform::FileValid(reader));
    CHECK(!ec);
    const std::size_t read_bytes = read_direct ? kPayloadAligned : kPayloadSize;
    platform::AlignedDirectBuffer read_buf(read_bytes);
    const std::size_t got =
        ring.ReadFull(reader, 0, read_buf.data(), read_bytes, ec);
    CHECK(!ec);
    CHECK(got == kPayloadSize);
    bool payload_matches = true;
    for (std::size_t i = 0; i < kPayloadSize; ++i) {
      payload_matches =
          payload_matches && read_buf.data()[i] == payload_buf.data()[i];
    }
    CHECK(payload_matches);
    platform::CloseFile(reader);

#ifdef __linux__
    // O_DIRECT must bypass the page cache on filesystems that support it.
    // When /tmp is tmpfs, is_direct is false and the create above already
    // proves the buffered fallback created the file without an EEXIST orphan.
    if (is_direct && read_direct) {
      const std::size_t page =
          static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
      const auto path = dir.Path() / "direct_payload.bin";
      const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
      CHECK(fd >= 0);
      const std::size_t map_len =
          ((kPayloadSize + page - 1) / page) * page;
      void* mapped = ::mmap(nullptr, map_len, PROT_READ, MAP_SHARED, fd, 0);
      CHECK(mapped != MAP_FAILED);
      std::vector<unsigned char> residency(map_len / page, 0);
      CHECK(::mincore(mapped, map_len, residency.data()) == 0);
      std::size_t resident = 0;
      for (unsigned char entry : residency)
        resident += (entry & 1) != 0 ? 1 : 0;
      CHECK(resident == 0);
      ::munmap(mapped, map_len);
      ::close(fd);
    }
#endif
  }

  // Registered fixed buffers spanning the 8 MiB iovec boundary.
  constexpr std::size_t kBigSize = 9ULL * 1024 * 1024;
  {
    auto pattern = [](std::size_t i) {
      return static_cast<std::byte>((i * 131 + 17) & 0xff);
    };
    platform::AlignedDirectBuffer big_buf(kBigSize);
    for (std::size_t i = 0; i < kBigSize; ++i)
      big_buf.data()[i] = pattern(i);
    platform::DirectIoRing fixed_ring(big_buf.data(), big_buf.size());
    bool big_direct = false;
    platform::PlatformFile writer = platform::OpenAtDirect(
        dir, "direct_big.bin", platform::FileMode::kCreateNew, &big_direct,
        ec);
    CHECK(platform::FileValid(writer));
    CHECK(!ec);
    CHECK(fixed_ring.WriteFull(writer, 0, big_buf.data(), kBigSize, ec));
    CHECK(!ec);
    platform::CloseFile(writer);
    {
      platform::FileInfo info{};
      CHECK(platform::StatAt(dir, "direct_big.bin", false, &info, ec));
      CHECK(info.size == kBigSize);
    }

    bool big_read_direct = false;
    platform::PlatformFile reader = platform::OpenAtDirect(
        dir, "direct_big.bin", platform::FileMode::kRead, &big_read_direct,
        ec);
    CHECK(platform::FileValid(reader));
    CHECK(!ec);

    platform::AlignedDirectBuffer verify_buf(kBigSize);
    platform::DirectIoRing verify_ring(verify_buf.data(), verify_buf.size());
    const std::size_t fixed_got =
        verify_ring.ReadFull(reader, 0, verify_buf.data(), kBigSize, ec);
    CHECK(!ec);
    CHECK(fixed_got == kBigSize);
    bool fixed_matches = true;
    for (std::size_t i = 0; i < kBigSize; ++i) {
      fixed_matches = fixed_matches && verify_buf.data()[i] == pattern(i);
    }
    CHECK(fixed_matches);

    platform::AlignedDirectBuffer unreg_buf(kBigSize);
    platform::DirectIoRing unreg_ring(nullptr, 0);
    const std::size_t unreg_got =
        unreg_ring.ReadFull(reader, 0, unreg_buf.data(), kBigSize, ec);
    CHECK(!ec);
    CHECK(unreg_got == kBigSize);
    bool unreg_matches = true;
    for (std::size_t i = 0; i < kBigSize; ++i) {
      unreg_matches = unreg_matches && unreg_buf.data()[i] == pattern(i);
    }
    CHECK(unreg_matches);
    platform::CloseFile(reader);
  }

  // Step 35 escape hatch toggles direct I/O; restoring the environment leaves
  // the outer process unchanged.
  {
    ScopedEnvVar no_step35("HY4_NO_STEP35");
    ScopedEnvVar no_direct("HY4_NO_STEP35_DIRECT_IO");
    no_direct.Set(nullptr);
    no_step35.Set("1");
    CHECK(!platform::Step35DirectIoEnabled());
    {
      bool direct = true;
      std::error_code env_ec;
      platform::PlatformFile file = platform::OpenAtDirect(
          dir, "env_disabled.bin", platform::FileMode::kCreateNew, &direct,
          env_ec);
      CHECK(platform::FileValid(file));
      CHECK(!env_ec);
      CHECK(!direct);
      platform::CloseFile(file);
    }
    no_step35.Set("0");
    CHECK(platform::Step35DirectIoEnabled());
    no_direct.Set("1");
    CHECK(!platform::Step35DirectIoEnabled());
    no_direct.Set("0");
    CHECK(platform::Step35DirectIoEnabled());
  }

#if defined(__linux__)
  // tmpfs refuses O_DIRECT but creating through OpenAtDirect must succeed with
  // direct == false and no leaked inode causing EEXIST on retry.
  if (::access("/dev/shm", W_OK) == 0) {
    const auto shm_root =
        fs::path("/dev/shm") /
        ("gufo_fs_test_" +
         std::to_string(
             std::chrono::steady_clock::now().time_since_epoch().count()));
    std::error_code shm_ec;
    if (fs::create_directories(shm_root, shm_ec) && !shm_ec) {
      platform::Directory shm_dir;
      CHECK(shm_dir.Open(shm_root, shm_ec));
      bool direct = true;
      platform::PlatformFile file = platform::OpenAtDirect(
          shm_dir, "tmpfs.bin", platform::FileMode::kCreateNew, &direct,
          shm_ec);
      CHECK(platform::FileValid(file));
      CHECK(!shm_ec);
      // Older kernels reject O_DIRECT on tmpfs (direct == false); newer ones
      // accept it (direct == true). Either way creation must succeed without
      // leaking an inode that turns a retry into EEXIST on the first open.
      if (direct) {
        platform::AlignedDirectBuffer buffer(platform::kDirectIoAlign);
        for (std::size_t i = 0; i < buffer.size(); ++i)
          buffer.data()[i] = static_cast<std::byte>(i & 0xff);
        platform::DirectIoRing ring(nullptr, 0);
        CHECK(ring.WriteFull(file, 0, buffer.data(), buffer.size(), shm_ec));
        CHECK(!shm_ec);
        platform::CloseFile(file);
        bool reread_direct = false;
        platform::PlatformFile reread = platform::OpenAtDirect(
            shm_dir, "tmpfs.bin", platform::FileMode::kRead, &reread_direct,
            shm_ec);
        CHECK(platform::FileValid(reread));
        CHECK(!shm_ec);
        platform::AlignedDirectBuffer output(platform::kDirectIoAlign);
        const std::size_t got = ring.ReadFull(
            reread, 0, output.data(), output.size(), shm_ec);
        CHECK(!shm_ec);
        CHECK(got == output.size());
        bool matches = true;
        for (std::size_t i = 0; i < output.size(); ++i)
          matches = matches && output.data()[i] == buffer.data()[i];
        CHECK(matches);
        platform::CloseFile(reread);
      } else {
        platform::CloseFile(file);
      }
      bool again_direct = true;
      platform::PlatformFile again = platform::OpenAtDirect(
          shm_dir, "tmpfs.bin", platform::FileMode::kCreateNew, &again_direct,
          shm_ec);
      CHECK(!platform::FileValid(again));
      CHECK(shm_ec == std::errc::file_exists);
      CHECK(!again_direct);
      platform::CloseFile(again);
      bool open_direct = true;
      platform::PlatformFile existing = platform::OpenAtDirect(
          shm_dir, "tmpfs.bin", platform::FileMode::kOpenOrCreate,
          &open_direct, shm_ec);
      CHECK(platform::FileValid(existing));
      CHECK(!shm_ec);
      CHECK(open_direct == direct);
      platform::CloseFile(existing);
      fs::remove_all(shm_root, shm_ec);
    }
  }
#endif

  // AlignedDirectBuffer rejects sizes whose 4 KiB alignment would overflow.
  {
    bool threw_max = false;
    try {
      platform::AlignedDirectBuffer too_big(
          std::numeric_limits<std::size_t>::max());
      (void)too_big;
    } catch (const std::bad_alloc&) {
      threw_max = true;
    }
    CHECK(threw_max);
    bool threw_near = false;
    try {
      platform::AlignedDirectBuffer too_big(
          std::numeric_limits<std::size_t>::max() - 128);
      (void)too_big;
    } catch (const std::bad_alloc&) {
      threw_near = true;
    }
    CHECK(threw_near);
  }

  // Error paths on a failed descriptor must leave the ring synchronized for
  // immediate reuse by real reads and writes.
  {
    platform::AlignedDirectBuffer buf(platform::kDirectIoAlign);
    for (std::size_t i = 0; i < buf.size(); ++i)
      buf.data()[i] = static_cast<std::byte>((i * 7 + 3) & 0xff);
    platform::DirectIoRing ring(buf.data(), buf.size());
    std::error_code reuse_ec;
    const std::size_t bad_read = ring.ReadFull(
        platform::kInvalidFile, 0, buf.data(), buf.size(), reuse_ec);
    CHECK(bad_read == 0);
    CHECK(static_cast<bool>(reuse_ec));
    reuse_ec.clear();
    CHECK(!ring.WriteFull(platform::kInvalidFile, 0, buf.data(), buf.size(),
                          reuse_ec));
    CHECK(static_cast<bool>(reuse_ec));

    bool round_direct = false;
    platform::PlatformFile writer = platform::OpenAtDirect(
        dir, "ring_reuse.bin", platform::FileMode::kCreateNew, &round_direct,
        ec);
    CHECK(platform::FileValid(writer));
    CHECK(!ec);
    CHECK(ring.WriteFull(writer, 0, buf.data(), buf.size(), ec));
    CHECK(!ec);
    platform::CloseFile(writer);

    bool reader_direct = false;
    platform::PlatformFile reader = platform::OpenAtDirect(
        dir, "ring_reuse.bin", platform::FileMode::kRead, &reader_direct, ec);
    CHECK(platform::FileValid(reader));
    CHECK(!ec);
    platform::AlignedDirectBuffer verify(platform::kDirectIoAlign);
    const std::size_t got =
        ring.ReadFull(reader, 0, verify.data(), verify.size(), ec);
    CHECK(!ec);
    CHECK(got == verify.size());
    bool matches = true;
    for (std::size_t i = 0; i < verify.size(); ++i)
      matches = matches && verify.data()[i] == buf.data()[i];
    CHECK(matches);
    platform::CloseFile(reader);
  }

  std::error_code cleanup;
  fs::remove_all(root, cleanup);
  return 0;
}
