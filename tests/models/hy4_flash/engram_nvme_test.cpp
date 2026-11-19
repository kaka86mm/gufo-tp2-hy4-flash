#include "src/models/hy4_flash/engram_nvme.hpp"

#include "src/core/gguf_reader.hpp"
#include "src/models/hy4_flash/weights.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace hy4 = gufo::models::hy4_flash;

namespace {

void Require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

std::uint8_t ByteAt(std::uint64_t row, std::uint32_t column) {
  return static_cast<std::uint8_t>((row * 37 + column * 11) & 0x7E);
}

class TempTable {
public:
  static constexpr std::uint64_t kDataOffset = 192;
  static constexpr std::uint64_t kRows = 64;
  static constexpr std::uint32_t kHeadDim = 4;

  TempTable() {
    char name[] = "/tmp/hy4_engram_nvme_XXXXXX";
    fd_ = mkstemp(name);
    if (fd_ < 0) {
      throw std::runtime_error("mkstemp failed");
    }
    path_ = name;
    std::vector<std::uint8_t> image(kDataOffset + kRows * kHeadDim, 0xA5);
    for (std::uint64_t row = 0; row < kRows; ++row) {
      for (std::uint32_t column = 0; column < kHeadDim; ++column) {
        image[kDataOffset + row * kHeadDim + column] = ByteAt(row, column);
      }
    }
    if (ftruncate(fd_, static_cast<off_t>(image.size())) != 0 ||
        pwrite(fd_, image.data(), image.size(), 0) !=
            static_cast<ssize_t>(image.size())) {
      close(fd_);
      unlink(path_.c_str());
      throw std::runtime_error("failed to build temp Engram table");
    }
  }

  ~TempTable() {
    if (fd_ >= 0) {
      close(fd_);
    }
    unlink(path_.c_str());
  }

  TempTable(const TempTable&) = delete;
  TempTable& operator=(const TempTable&) = delete;

  const std::string& path() const { return path_; }

private:
  int fd_{-1};
  std::string path_;
};

hy4::EngramHash MakeHash(std::vector<std::int32_t> ids,
                         std::vector<float> valid) {
  hy4::EngramHash hash;
  hash.ids = std::move(ids);
  hash.valid = std::move(valid);
  return hash;
}

float Expected(std::int32_t id, std::uint32_t column, std::uint64_t first_row,
               std::uint64_t row_count) {
  if (id < 0 || static_cast<std::uint64_t>(id) < first_row ||
      static_cast<std::uint64_t>(id) >= first_row + row_count) {
    return 0.0F;
  }
  return hy4::EngramHasher::Fp8E4M3ToFloat(
      ByteAt(static_cast<std::uint64_t>(id), column));
}

void CheckBatch(const hy4::EngramNvmeStore& store,
                const std::vector<hy4::EngramHash>& hashes,
                const std::vector<float>& got, std::uint64_t first_row,
                std::uint64_t row_count) {
  Require(got.size() == hashes.size() * 4 * TempTable::kHeadDim,
          "gather output size wrong");
  for (std::size_t token = 0; token < hashes.size(); ++token) {
    for (std::uint32_t column = 0; column < 4; ++column) {
      for (std::uint32_t i = 0; i < TempTable::kHeadDim; ++i) {
        const float want = hashes[token].valid[column] == 0.0F
                               ? 0.0F
                               : Expected(hashes[token].ids[column], i,
                                          first_row, row_count);
        const float actual =
            got[(token * 4 + column) * TempTable::kHeadDim + i];
        if (want != actual) {
          throw std::runtime_error("gather value mismatch at token " +
                                   std::to_string(token) + " column " +
                                   std::to_string(column));
        }
      }
    }
  }
}

void TestSmallBatch(const TempTable& table) {
  std::string error;
  auto store = hy4::EngramNvmeStore::Open(
      table.path(), TempTable::kDataOffset, 8, 32, TempTable::kHeadDim, 4,
      &error);
  Require(store != nullptr, ("open failed: " + error).c_str());

  std::vector<hy4::EngramHash> hashes;
  hashes.push_back(MakeHash({8, 9, 10, 100}, {1, 1, 1, 1}));
  hashes.push_back(MakeHash({20, 21, 22, 23}, {1, 0, 1, 1}));
  hashes.push_back(MakeHash({8, 20, 39, 40}, {1, 1, 1, 1}));

  std::vector<float> got;
  hy4::EngramGatherStats stats;
  store->GatherBatch(hashes, &got, &stats);
  Require(stats.requested_rows == 11, "requested row count wrong");
  Require(stats.unique_rows == 7, "unique row count wrong");
  Require(stats.read_ops != 0 && stats.bytes_read >= 7 * 4,
          "read stats wrong");
  CheckBatch(*store, hashes, got, 8, 32);

  std::vector<float> staging(got.size(), -1.0F);
  store->GatherBatch(hashes,
                     std::span<float>(staging.data(), staging.size()),
                     nullptr);
  Require(staging == got, "span gather differs from vector gather");

  store->EvictPageCache();
  std::vector<float> again;
  store->GatherBatch(hashes, &again, nullptr);
  Require(got == again, "page-cache eviction changed results");
}

void TestManyRows(const TempTable& table) {
  std::string error;
  auto store = hy4::EngramNvmeStore::Open(
      table.path(), TempTable::kDataOffset, 0, TempTable::kRows,
      TempTable::kHeadDim, 8, &error);
  Require(store != nullptr, ("open failed: " + error).c_str());

  std::vector<hy4::EngramHash> hashes;
  for (int token = 0; token < 1000; ++token) {
    std::vector<std::int32_t> ids(4);
    std::vector<float> valid(4, 1.0F);
    for (int column = 0; column < 4; ++column) {
      ids[column] = (token * 17 + column * 29 + 3) % 80;
    }
    hashes.push_back(MakeHash(std::move(ids), std::move(valid)));
  }
  std::vector<float> got;
  hy4::EngramGatherStats stats;
  store->GatherBatch(hashes, &got, &stats);
  Require(stats.requested_rows == 1000 * 4, "many requested rows wrong");
  Require(stats.unique_rows > 0 && stats.unique_rows <= 64,
          "many unique rows wrong");
  CheckBatch(*store, hashes, got, 0, TempTable::kRows);
}

void TestOpenFd(const TempTable& table) {
  const int fd = open(table.path().c_str(), O_RDONLY);
  Require(fd >= 0, "direct open failed");
  std::string error;
  auto store = hy4::EngramNvmeStore::OpenFd(
      fd, TempTable::kDataOffset, 8, 32, TempTable::kHeadDim, 2, &error);
  close(fd);
  Require(store != nullptr, ("OpenFd failed: " + error).c_str());
  std::vector<hy4::EngramHash> hashes;
  hashes.push_back(MakeHash({8, 9, 10, 11}, {1, 1, 1, 1}));
  std::vector<float> got;
  store->GatherBatch(hashes, &got, nullptr);
  CheckBatch(*store, hashes, got, 8, 32);
}

std::vector<std::uint8_t> BuildTableGguf(std::uint64_t rows,
                                         std::uint32_t head_dim) {
  std::vector<std::uint8_t> bytes;
  const auto pod = [&]<class T>(T value) {
    const auto begin = bytes.size();
    bytes.resize(begin + sizeof(value));
    std::memcpy(bytes.data() + begin, &value, sizeof(value));
  };
  const auto text = [&](const std::string& value) {
    pod(std::uint64_t{value.size()});
    bytes.insert(bytes.end(), value.begin(), value.end());
  };
  pod(std::uint32_t{0x46554747});
  pod(std::uint32_t{3});
  pod(std::uint64_t{1});
  pod(std::uint64_t{0});
  text("per_layer_token_embd.weight");
  pod(std::uint32_t{2});
  pod(static_cast<std::uint64_t>(head_dim));
  pod(rows);
  pod(std::uint32_t{43});
  pod(std::uint64_t{0});
  bytes.resize((bytes.size() + 31) / 32 * 32);
  for (std::uint64_t row = 0; row < rows; ++row) {
    for (std::uint32_t column = 0; column < head_dim; ++column) {
      bytes.push_back(ByteAt(row, column));
    }
  }
  return bytes;
}

void TestOpenFromTensorFile() {
  char name[] = "/tmp/hy4_engram_gguf_XXXXXX";
  const int fd = mkstemp(name);
  Require(fd >= 0, "mkstemp failed");
  auto image = BuildTableGguf(TempTable::kRows, TempTable::kHeadDim);
  Require(pwrite(fd, image.data(), image.size(), 0) ==
              static_cast<ssize_t>(image.size()),
          "GGUF pwrite failed");
  close(fd);
  const std::string path = name;
  std::string error;
  auto reader = gufo::core::GgufReader::OpenFile(path, &error);
  Require(reader != nullptr, ("GGUF open failed: " + error).c_str());
  const auto* info = reader->FindTensor("per_layer_token_embd.weight");
  Require(info != nullptr, "table tensor not found");
  const auto regions = reader->GetMappedRegions();
  Require(!regions.empty(), "GGUF has no mapped region");
  hy4::TensorRef tensor;
  tensor.type = info->type;
  tensor.cols = info->dimensions[0];
  tensor.rows = info->dimensions[1];
  tensor.shard = 0;
  tensor.file_offset =
      static_cast<const std::uint8_t*>(info->data) -
      static_cast<const std::uint8_t*>(regions[0].data);
  auto store = hy4::EngramNvmeStore::OpenFromTensor(*reader, tensor, 8, 32,
                                                    4, &error);
  Require(store != nullptr, ("OpenFromTensor failed: " + error).c_str());
  std::vector<hy4::EngramHash> hashes;
  hashes.push_back(MakeHash({8, 9, 10, 11}, {1, 1, 1, 1}));
  std::vector<float> got;
  store->GatherBatch(hashes, &got, nullptr);
  CheckBatch(*store, hashes, got, 8, 32);
  unlink(path.c_str());
}

void TestTensorBackendRejection() {
  std::vector<std::uint8_t> image(32, 0);
  const std::uint32_t magic = 0x46554747;
  const std::uint32_t version = 3;
  std::memcpy(image.data(), &magic, sizeof(magic));
  std::memcpy(image.data() + 4, &version, sizeof(version));
  std::string error;
  auto reader = gufo::core::GgufReader::OpenMemory(image.data(), image.size(),
                                                   &error);
  Require(reader != nullptr, ("memory GGUF failed: " + error).c_str());
  hy4::TensorRef tensor;
  tensor.type = gufo::core::GgmlType::kF8_E4M3;
  tensor.cols = 4;
  tensor.rows = 64;
  tensor.shard = 0;
  auto store = hy4::EngramNvmeStore::OpenFromTensor(*reader, tensor, 0, 64, 4,
                                                    &error);
  Require(store == nullptr && !error.empty(),
          "memory-backed table accepted by the NVMe backend");
}

void TestOpenErrors() {
  std::string error;
  auto missing = hy4::EngramNvmeStore::Open(
      "/tmp/hy4_engram_no_such_file", 0, 0, 64, 96, 4, &error);
  Require(missing == nullptr && !error.empty(), "missing file accepted");

  TempTable table;
  error.clear();
  auto outside = hy4::EngramNvmeStore::Open(
      table.path(), TempTable::kDataOffset, 60, 8, TempTable::kHeadDim, 4,
      &error);
  Require(outside == nullptr && !error.empty(), "out-of-range window accepted");
}

}  // namespace

int main() {
  TempTable table;
  TestSmallBatch(table);
  TestManyRows(table);
  TestOpenFd(table);
  TestOpenFromTensorFile();
  TestTensorBackendRejection();
  TestOpenErrors();
  return 0;
}
