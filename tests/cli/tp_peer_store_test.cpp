// Rank 1's store of its half of rank 0's checkpoints (TpPeerStore): stash and
// load, the disk tier mirroring rank 0's published and removed files across a
// restart, notices before their stash, corrupt entries, and pool pressure.

#include "src/cli/serve/tp_peer_store.hpp"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "src/cache/ledger.hpp"

namespace {

using gufo::cache::ComponentId;
using gufo::cache::PayloadRequest;
using gufo::cache::ResourceCategory;
using gufo::server::TpPeerStore;
using gufo::server::TpPeerStoreOptions;

void Require(bool condition, const std::string& what) {
  if (!condition) {
    std::cerr << "FAIL: " << what << '\n';
    std::exit(1);
  }
}

/// A pool of `blocks` blocks of `block_bytes`, committed up front like the
/// model providers' pinned backing.
class Pool {
public:
  Pool(std::size_t blocks, std::size_t block_bytes)
      : ledger_({1U << 30, 1U << 30, 1U << 20, 1U << 30}),
        data_(std::make_shared<std::vector<std::byte>>(blocks * block_bytes)) {
    for (std::size_t i = 0; i < blocks; ++i) {
      auto reservation =
          ledger_.Reserve(ResourceCategory::kBackingFree, block_bytes);
      const auto bytes =
          std::span(*data_).subspan(i * block_bytes, block_bytes);
      blocks_.push_back({reservation.Convert(), bytes,
                         std::shared_ptr<const void>(data_, bytes.data())});
    }
  }
  [[nodiscard]] TpPeerStore::Allocate Allocator() {
    return [this](const PayloadRequest& request) {
      for (auto& block : blocks_) {
        if (request.bytes > block.bytes.size() ||
            block.pool.Info().category != ResourceCategory::kBackingFree) {
          continue;
        }
        try {
          auto reservation = std::make_shared<gufo::cache::ResourceReservation>(
              block.pool.ReserveBacking(request.category));
          return gufo::cache::ComponentCaptureBuffer{
              block.bytes,
              [reservation, owner = block.owner] {
                return gufo::cache::Payload::Committed(reservation->Convert(),
                                                       owner);
              },
              data_.get(),
              {}};
        } catch (const std::bad_alloc&) {
        }
      }
      throw gufo::cache::ResourceExhausted();
    };
  }
  [[nodiscard]] std::size_t Free() const {
    return static_cast<std::size_t>(
        std::ranges::count_if(blocks_, [](const auto& block) {
          return block.pool.Info().category == ResourceCategory::kBackingFree;
        }));
  }

private:
  struct Block {
    gufo::cache::ResourceCharge pool;
    std::span<std::byte> bytes;
    std::shared_ptr<const void> owner;
  };
  gufo::cache::ResourceLedger ledger_;
  std::shared_ptr<std::vector<std::byte>> data_;
  std::vector<Block> blocks_;
};

constexpr std::size_t kRowBytes = 8;

[[nodiscard]] PayloadRequest Rows(std::size_t rows) {
  return {ComponentId{3}, ResourceCategory::kBackingAssigned, 0, rows,
          rows * kRowBytes};
}

/// Rows whose bytes encode the key and the row, so a load proves its source.
void Stash(TpPeerStore& store, std::uint64_t key, std::size_t rows) {
  store.Stash(key, Rows(rows), rows, [&](std::span<std::byte> bytes) {
    for (std::size_t i = 0; i < bytes.size(); ++i) {
      bytes[i] = static_cast<std::byte>((key * 31 + i) & 0xff);
    }
  });
}

/// Loads rows [first, end) of `key` and checks them; false when it fails.
[[nodiscard]] bool Loads(TpPeerStore& store, std::uint64_t key,
                         std::size_t first, std::size_t end) {
  std::vector<std::byte> scratch;
  bool exact = false;
  try {
    store.Load(
        key, ComponentId{3}, false, first, end,
        [&](std::size_t bytes) {
          scratch.resize(bytes);
          return std::span(scratch);
        },
        [&](std::span<const std::byte> bytes) {
          exact = bytes.size() == (end - first) * kRowBytes;
          for (std::size_t i = 0; exact && i < bytes.size(); ++i) {
            exact = bytes[i] == static_cast<std::byte>(
                                    (key * 31 + first * kRowBytes + i) & 0xff);
          }
        });
  } catch (const std::runtime_error&) {
    return false;
  }
  return exact;
}

[[nodiscard]] std::filesystem::path TemporaryRoot(const std::string& name) {
  auto root = std::filesystem::temp_directory_path() /
              ("tp-peer-store-" + name + "-" + std::to_string(::getpid()));
  std::filesystem::remove_all(root);
  return root;
}

/// One of rank 0's disk files.
[[nodiscard]] gufo::server::TpDiskFile File(std::uint8_t id,
                                            bool is_private = false) {
  gufo::server::TpDiskFile file{is_private, {}};
  file.second[0] = id;
  return file;
}

void Publish(TpPeerStore& store, std::uint8_t file,
             std::vector<std::uint64_t> keys) {
  store.Published(File(file), keys);
}

void Settle(TpPeerStore& store) {
  Require(store.Flush(std::chrono::seconds(10)), "disk writes finish");
}

[[nodiscard]] std::size_t Halves(const std::filesystem::path& root) {
  std::size_t count = 0;
  for (const auto& item :
       std::filesystem::directory_iterator(root / "tp2-peer")) {
    count += item.path().extension() == ".tps";
  }
  return count;
}

void TestRamOnly() {
  Pool pool(4, 256);
  TpPeerStore store(pool.Allocator(), {});
  Stash(store, 11, 8);
  Require(Loads(store, 11, 0, 8) && Loads(store, 11, 2, 5),
          "a stash loads whole and in part");
  Require(pool.Free() == 3, "a stash holds one block");
  Publish(store, 1, {11});
  store.Release(11);
  Require(pool.Free() == 4 && !Loads(store, 11, 0, 8),
          "without a disk tier a release frees the entry");
  bool rejected = false;
  try {
    Stash(store, 12, 4);
    Stash(store, 12, 4);
  } catch (const std::logic_error&) {
    rejected = true;
  }
  Require(rejected, "a key is stored once");
}

void TestMirror() {
  const auto root = TemporaryRoot("mirror");
  const TpPeerStoreOptions options{.disk_directory = root};
  {
    Pool pool(4, 256);
    TpPeerStore store(pool.Allocator(), options);
    Stash(store, 21, 8);
    Stash(store, 22, 4);
    Settle(store);
    Require(store.Snapshot().disk_entries == 0 && Halves(root) == 0,
            "a half no published file names stays in RAM only");
    Publish(store, 1, {21});
    Settle(store);
    Require(store.Snapshot().disk_entries == 1 && pool.Free() == 2,
            "a published half is written and keeps its RAM copy while held");
    store.Release(21);
    Require(pool.Free() == 3 && Loads(store, 21, 1, 7),
            "a release frees the RAM copy; the half loads from disk");
    store.Release(22);
    Require(pool.Free() == 4 && !Loads(store, 22, 0, 4),
            "a released half no file names is gone");
  }
  {
    Pool pool(4, 256);
    TpPeerStore store(pool.Allocator(), options);
    Require(Loads(store, 21, 0, 8) && store.Snapshot().files == 1,
            "a restart recovers the index and its halves");
    store.Removed(File(1));
    Require(!Loads(store, 21, 0, 8) && Halves(root) == 0,
            "a half goes with the last file that names it");
  }
  std::filesystem::remove_all(root);
}

void TestSharedAndLive() {
  const auto root = TemporaryRoot("live");
  const TpPeerStoreOptions options{.disk_directory = root};
  {
    Pool pool(4, 256);
    TpPeerStore store(pool.Allocator(), options);
    Stash(store, 31, 4);
    Stash(store, 32, 4);
    Stash(store, 33, 4);
    Publish(store, 3, {31, 33});
    Publish(store, 4, {32, 33});
    for (const auto key : {31, 32, 33}) {
      store.Release(key);
    }
    Settle(store);
    store.Removed(File(3));
    Require(!Loads(store, 31, 0, 4) && Loads(store, 33, 0, 4),
            "a half two files name outlives one of them");
  }
  // The index tolerates a torn tail.
  {
    std::ofstream index(root / "tp2-peer" / "files.idx",
                        std::ios::binary | std::ios::app);
    index << "P\x01torn";
  }
  {
    Pool pool(4, 256);
    TpPeerStore store(pool.Allocator(), options);
    Require(Loads(store, 32, 0, 4) && Loads(store, 33, 0, 4),
            "a torn index tail keeps the records before it");
    const std::array live{File(9)};
    store.Live(live);
    Require(!Loads(store, 32, 0, 4) && !Loads(store, 33, 0, 4) &&
                Halves(root) == 0 && store.Snapshot().files == 0,
            "rank 0's startup list drops every file it no longer has");
  }
  std::filesystem::remove_all(root);
}

void TestEarlyNotices() {
  {
    // Notices travel apart from stashes and may arrive first.
    Pool pool(4, 256);
    TpPeerStore store(pool.Allocator(), {});
    store.Release(71);
    Stash(store, 71, 4);
    Require(pool.Free() == 4 && !Loads(store, 71, 0, 4),
            "a release that came first frees its stash");
  }
  {
    const auto root = TemporaryRoot("early");
    Pool pool(4, 256);
    TpPeerStore store(pool.Allocator(), {.disk_directory = root});
    Publish(store, 7, {72});
    store.Release(72);
    Stash(store, 72, 4);
    Settle(store);
    Require(pool.Free() == 4 && Loads(store, 72, 0, 4),
            "a publication and a release that came first keep it on disk");
    std::filesystem::remove_all(root);
  }
}

void TestCorruptEntry() {
  const auto root = TemporaryRoot("corrupt");
  Pool pool(4, 256);
  TpPeerStore store(pool.Allocator(), {.disk_directory = root});
  Stash(store, 61, 8);
  Publish(store, 6, {61});
  store.Release(61);
  Settle(store);
  for (const auto& item :
       std::filesystem::directory_iterator(root / "tp2-peer")) {
    if (item.path().extension() != ".tps") {
      continue;
    }
    std::fstream file(item.path(),
                      std::ios::binary | std::ios::in | std::ios::out);
    file.seekp(64 + 3);
    file.put('\x5a');
  }
  Require(!Loads(store, 61, 0, 8), "a corrupt disk entry is refused");
  Require(store.Snapshot().disk_entries == 0 && Halves(root) == 0,
          "a corrupt disk entry is removed");
  std::filesystem::remove_all(root);
}

void TestPressure() {
  {
    // Without a disk tier the least recently used entry is dropped.
    Pool pool(2, 256);
    TpPeerStore store(pool.Allocator(), {});
    Stash(store, 41, 4);
    Stash(store, 42, 4);
    Require(Loads(store, 41, 0, 4), "touch the older entry");
    Stash(store, 43, 4);
    Require(Loads(store, 41, 0, 4) && !Loads(store, 42, 0, 4) &&
                Loads(store, 43, 0, 4),
            "pressure drops the least recently used entry");
    Require(store.Snapshot().dropped == 1, "the drop is counted");
  }
  {
    // With one, a held half spills to disk, loads, and goes on release.
    const auto root = TemporaryRoot("pressure");
    Pool pool(2, 256);
    TpPeerStore store(pool.Allocator(), {.disk_directory = root});
    Stash(store, 51, 4);
    Stash(store, 52, 4);
    Stash(store, 53, 4);
    Require(Loads(store, 51, 0, 4) && Loads(store, 52, 0, 4) &&
                Loads(store, 53, 0, 4) && store.Snapshot().spilled == 1,
            "pressure spills a held half to disk, where it still loads");
    store.Release(51);
    Require(Halves(root) == 0 && !Loads(store, 51, 0, 4),
            "a spilled half no file names goes on release");
    std::filesystem::remove_all(root);
  }
}

void TestShedTargetBytes() {
  const auto root = TemporaryRoot("shed");
  {
    Pool pool(16, 256);
    TpPeerStore store(pool.Allocator(), {.disk_directory = root});
    for (std::uint64_t i = 0; i < 10; ++i) {
      Stash(store, 2000 + i, 32);
    }
    Publish(store, 1, {2000, 2001, 2002, 2003, 2004});
    Settle(store);
    Require(store.Snapshot().ram_bytes == 2560,
            "ten 256-byte entries are held in RAM");
    Require(store.Shed(1024), "Shed(1024) evicts multiple entries");
    Require(store.Snapshot().ram_bytes <= 2560 - 1024,
            "Shed frees at least its target in one call");
    for (std::uint64_t i = 0; i < 10; ++i) {
      Require(Loads(store, 2000 + i, 0, 32),
              "a shed half still loads");
    }
    Require(store.Shed(1ULL << 20), "Shed drains remaining RAM entries");
    Require(store.Snapshot().ram_entries == 0 &&
                store.Snapshot().ram_bytes == 0,
            "shedding drains the RAM tier");
    for (std::uint64_t i = 0; i < 10; ++i) {
      Require(Loads(store, 2000 + i, 0, 32),
              "a drained half still loads from disk");
    }
    Require(!store.Shed(), "Shed returns false when no RAM entries remain");
  }
  std::filesystem::remove_all(root);
}

void TestMetaIndexAndParallelRecover() {
  const auto root = TemporaryRoot("meta");
  const TpPeerStoreOptions options{.disk_directory = root};
  constexpr std::size_t kCount = 48;
  {
    Pool pool(64, 256);
    TpPeerStore store(pool.Allocator(), options);
    std::vector<std::uint64_t> keys;
    for (std::size_t i = 0; i < kCount; ++i) {
      const std::uint64_t k = 1000 + i;
      Stash(store, k, (i % 7) + 1);
      keys.push_back(k);
    }
    Publish(store, 10, keys);
    for (const auto k : keys) {
      store.Release(k);
    }
    Settle(store);
  }
  const auto meta_path = root / "tp2-peer" / "entries.meta";
  Require(std::filesystem::exists(meta_path),
          "clean shutdown writes entries.meta");
  // Fast path: entries.meta hits all entries without reading .tps headers.
  {
    Pool pool(8, 256);
    TpPeerStore store(pool.Allocator(), options);
    Require(store.Snapshot().disk_entries == kCount &&
                Loads(store, 1000, 0, 1) && Loads(store, 1047, 0, 6),
            "entries.meta fast recovery restores all entries");
  }
  // Legacy / missing entries.meta fallback: parallel OpenAt header verification.
  std::filesystem::remove(meta_path);
  {
    Pool pool(8, 256);
    TpPeerStore store(pool.Allocator(), options);
    Require(store.Snapshot().disk_entries == kCount &&
                Loads(store, 1015, 0, 2),
            "parallel OpenAt fallback recovers all entries without entries.meta");
  }
  // Corrupt entries.meta checksum falls back cleanly to .tps header scan.
  {
    std::fstream meta(meta_path,
                      std::ios::binary | std::ios::in | std::ios::out);
    meta.seekp(16);
    meta.put('\xff');
  }
  {
    Pool pool(8, 256);
    TpPeerStore store(pool.Allocator(), options);
    Require(store.Snapshot().disk_entries == kCount &&
                Loads(store, 1031, 0, 4),
            "corrupt entries.meta falls back cleanly to header verification");
  }
  std::filesystem::remove_all(root);
}

/// Saves and restores one environment variable across a test scope.
class ScopedEnv {
public:
  explicit ScopedEnv(const char* name) : name_(name) {
    if (const char* value = std::getenv(name)) {
      had_ = true;
      old_ = value;
    }
  }
  ~ScopedEnv() {
    if (had_) {
      ::setenv(name_.c_str(), old_.c_str(), 1);
    } else {
      ::unsetenv(name_.c_str());
    }
  }
  void Set(const char* value) { ::setenv(name_.c_str(), value, 1); }
  void Unset() { ::unsetenv(name_.c_str()); }

private:
  std::string name_;
  bool had_{false};
  std::string old_;
};

[[nodiscard]] std::string HexKey(std::uint64_t key) {
  std::array<char, 32> text{};
  std::snprintf(text.data(), text.size(), "%016llx",
                static_cast<unsigned long long>(key));
  return text.data();
}

/// Stashes rows of `row_bytes` each, patterned from the key and byte offset.
void StashSized(TpPeerStore& store, std::uint64_t key, std::size_t rows,
                std::size_t row_bytes) {
  const PayloadRequest request{ComponentId{3},
                               ResourceCategory::kBackingAssigned, 0, rows,
                               rows * row_bytes};
  store.Stash(key, request, rows, [&](std::span<std::byte> bytes) {
    for (std::size_t i = 0; i < bytes.size(); ++i) {
      bytes[i] = static_cast<std::byte>((key * 31 + i) & 0xff);
    }
  });
}

/// Loads rows [first, end) of `key` either through the standard page-cache
/// path or through `direct_ring` into `aligned`, checking every byte.
[[nodiscard]] bool LoadsSized(TpPeerStore& store, std::uint64_t key,
                              std::size_t first, std::size_t end,
                              std::size_t row_bytes,
                              gufo::platform::DirectIoRing* direct_ring,
                              gufo::platform::AlignedDirectBuffer* aligned) {
  std::vector<std::byte> small;
  bool exact = false;
  try {
    store.Load(
        key, ComponentId{3}, false, first, end,
        [&](std::size_t bytes) -> std::span<std::byte> {
          if (direct_ring != nullptr && aligned != nullptr) {
            Require(aligned->size() >= bytes,
                    "aligned scratch holds the direct request");
            return aligned->bytes().first(bytes);
          }
          small.resize(bytes);
          return std::span<std::byte>(small);
        },
        [&](std::span<const std::byte> bytes) {
          const std::size_t offset = first * row_bytes;
          exact = bytes.size() == (end - first) * row_bytes;
          for (std::size_t i = 0; exact && i < bytes.size(); ++i) {
            exact = bytes[i] == static_cast<std::byte>(
                                    (key * 31 + offset + i) & 0xff);
          }
        },
        direct_ring);
  } catch (const std::runtime_error&) {
    return false;
  }
  return exact;
}

struct SizedEntry {
  std::uint64_t key;
  std::size_t rows;
  std::size_t row_bytes;
  std::size_t bytes;
};

void TestStep35DirectIoAndCrossModeCompatibility() {
  Require(TpPeerStore::kDiskHeaderBytes == 64, "disk header bytes is 64");
  const std::array<SizedEntry, 4> entries{{
      {100, 1, 576, 576},
      {101, 101, 576, 101 * 576},
      {102, 1, 18500, 18500},
      {103, 1, 64, 64},
  }};
  std::vector<std::uint64_t> keys;
  for (const auto& entry : entries) {
    keys.push_back(entry.key);
  }
  const auto root = TemporaryRoot("step35-direct");
  {
    ScopedEnv env("HY4_NO_STEP35");
    env.Unset();
    Pool pool(8, 64 * 1024);
    TpPeerStore store(pool.Allocator(), {.disk_directory = root});
    for (const auto& entry : entries) {
      StashSized(store, entry.key, entry.rows, entry.row_bytes);
    }
    Publish(store, 1, keys);
    Settle(store);
    Require(store.Snapshot().disk_entries == entries.size() &&
                store.Snapshot().ram_entries == entries.size(),
            "published entries keep their RAM copy and gain a disk copy");
    for (const auto& entry : entries) {
      Require(!store.DiskOnlyBytes(entry.key).has_value(),
              "a RAM-resident entry is not disk-only");
      Require(!store.DiskOnlyBytes(entry.key + 9000).has_value(),
              "a missing key is not disk-only");
    }
    Require(store.Shed(1ULL << 30),
            "shed evicts the published RAM copies to disk");
    Require(store.Snapshot().ram_entries == 0 &&
                store.Snapshot().disk_entries == entries.size(),
            "all entries are disk-only after shedding");
    gufo::platform::AlignedDirectBuffer buffer(1ULL << 20);
    gufo::platform::DirectIoRing ring(buffer.data(), buffer.size(), 4u);
    for (const auto& entry : entries) {
      const auto disk_only = store.DiskOnlyBytes(entry.key);
      Require(disk_only.has_value() && *disk_only == entry.bytes,
              "DiskOnlyBytes reports the payload byte count");
      const auto path =
          root / "tp2-peer" / (HexKey(entry.key) + ".tps");
      Require(std::filesystem::exists(path) &&
                  std::filesystem::file_size(path) ==
                      TpPeerStore::kDiskHeaderBytes + entry.bytes,
              "a direct write truncates the .tps file to its exact size");
      Require(LoadsSized(store, entry.key, 0, entry.rows, entry.row_bytes,
                         nullptr, nullptr),
              "a disk-only entry loads through the standard path");
      Require(LoadsSized(store, entry.key, 0, entry.rows, entry.row_bytes,
                         &ring, &buffer),
              "a disk-only entry loads through the direct ring");
      if (entry.rows > 2) {
        Require(LoadsSized(store, entry.key, 1, entry.rows - 1,
                           entry.row_bytes, &ring, &buffer),
                "a partial load works through the direct ring");
      }
    }
    {
      const auto& entry = entries[1];
      const auto path = root / "tp2-peer" / (HexKey(entry.key) + ".tps");
      Require(std::filesystem::exists(path),
              "unaligned fallback entry exists on disk");
      gufo::platform::AlignedDirectBuffer storage(1ULL << 20);
      const auto unaligned = storage.bytes().subspan(64);
      Require(!gufo::platform::IsDirectAligned(unaligned.data()),
              "the fallback scratch span is deliberately unaligned");
      bool exact = false;
      store.Load(
          entry.key, ComponentId{3}, false, 0, entry.rows,
          [&](std::size_t bytes) {
            Require(unaligned.size() >= bytes,
                    "unaligned scratch holds the buffered request");
            return unaligned.first(bytes);
          },
          [&](std::span<const std::byte> bytes) {
            exact = bytes.size() == entry.bytes;
            for (std::size_t i = 0; exact && i < bytes.size(); ++i) {
              exact = bytes[i] == static_cast<std::byte>(
                                      (entry.key * 31 + i) & 0xff);
            }
          },
          &ring);
      Require(exact,
              "an unaligned direct-ring load falls back to buffered read");
      Require(std::filesystem::exists(path) &&
                  std::filesystem::file_size(path) ==
                      TpPeerStore::kDiskHeaderBytes + entry.bytes,
              "the unaligned fallback keeps the .tps file on disk");
    }
  }
  std::filesystem::remove_all(root);

  const auto cross = TemporaryRoot("step35-cross");
  const auto check_modes = [&](bool write_direct, bool read_direct) {
    ScopedEnv env("HY4_NO_STEP35");
    const auto set_mode = [&](bool direct) {
      if (direct) {
        env.Unset();
      } else {
        env.Set("1");
      }
    };
    const auto check_store = [&](bool use_direct) {
      Pool pool(8, 64 * 1024);
      TpPeerStore store(pool.Allocator(), {.disk_directory = cross});
      gufo::platform::AlignedDirectBuffer buffer(1ULL << 20);
      gufo::platform::DirectIoRing ring(buffer.data(), buffer.size(), 4u);
      for (const auto& entry : entries) {
        Require(LoadsSized(store, entry.key, 0, entry.rows, entry.row_bytes,
                           nullptr, nullptr),
                "cross-mode entry loads through the standard path");
        if (use_direct) {
          Require(LoadsSized(store, entry.key, 0, entry.rows, entry.row_bytes,
                             &ring, &buffer),
                  "cross-mode entry loads through the direct ring");
        }
      }
    };
    set_mode(write_direct);
    {
      Pool pool(8, 64 * 1024);
      TpPeerStore store(pool.Allocator(), {.disk_directory = cross});
      for (const auto& entry : entries) {
        StashSized(store, entry.key, entry.rows, entry.row_bytes);
      }
      Publish(store, 2, keys);
      Settle(store);
      Require(store.Shed(1ULL << 30), "shed writes all cross-mode entries");
      Require(store.Snapshot().ram_entries == 0 &&
                  store.Snapshot().disk_entries == entries.size(),
              "cross-mode store holds only disk entries");
      for (const auto& entry : entries) {
        const auto path =
            cross / "tp2-peer" / (HexKey(entry.key) + ".tps");
        Require(std::filesystem::exists(path) &&
                    std::filesystem::file_size(path) ==
                        TpPeerStore::kDiskHeaderBytes + entry.bytes,
                "cross-mode file has exact logical size");
      }
      check_store(write_direct);
    }
    set_mode(read_direct);
    {
      Pool pool(8, 64 * 1024);
      TpPeerStore store(pool.Allocator(), {.disk_directory = cross});
      Require(store.Snapshot().disk_entries == entries.size() &&
                  store.Snapshot().ram_entries == 0,
              "a reopened store recovers every cross-mode disk entry");
      check_store(read_direct);
    }
    std::filesystem::remove_all(cross);
  };
  check_modes(true, true);
  check_modes(false, true);
  check_modes(true, false);
}

}  // namespace

int main() {
  TestRamOnly();
  TestMirror();
  TestSharedAndLive();
  TestEarlyNotices();
  TestCorruptEntry();
  TestPressure();
  TestShedTargetBytes();
  TestMetaIndexAndParallelRecover();
  TestStep35DirectIoAndCrossModeCompatibility();
  std::cout << "PASS: TP peer store keeps rank 1's checkpoint halves\n";
  return 0;
}
