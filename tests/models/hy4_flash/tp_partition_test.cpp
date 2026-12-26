#include "src/models/hy4_flash/distributed/tp_partition.hpp"
#include "src/models/hy4_flash/hy4_flags.hpp"

#include "src/models/qwen38_flash_next/kernels/rocm/verbs_step41_detail.hpp"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace hy4 = gufo::models::hy4_flash;
namespace tp = gufo::models::hy4_flash::distributed;
namespace step41 = gufo::models::qwen38_flash_next::rocm::step41;

namespace {

void Require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

hy4::Config TestConfig() {
  hy4::Config c;
  c.expert_ff = 512;
  c.expert_latent = 256;
  c.num_experts = 4;
  c.engram_enabled = true;
  c.engram_head_dim = 96;
  c.engram_offsets = {0};
  c.engram_vocab_sizes = {80};
  return c;
}

void TestRanks() {
  const hy4::Config c = TestConfig();
  auto rank0 = tp::TpPlan::Create(c, 0, 2, nullptr);
  auto rank1 = tp::TpPlan::Create(c, 1, 2, nullptr);
  Require(rank0 && rank1, "TP plan rejected");
  Require(rank0->experts.ff_begin == 0 && rank0->experts.ff_count == 256,
          "rank 0 expert slice wrong");
  Require(rank1->experts.ff_begin == 256 && rank1->experts.ff_count == 256,
          "rank 1 expert slice wrong");
  Require(rank0->engram.row_begin == 0 && rank0->engram.row_count == 40,
          "rank 0 Engram slice wrong");
  Require(rank1->engram.row_begin == 40 && rank1->engram.row_count == 40,
          "rank 1 Engram slice wrong");
  Require(rank1->engram.TableByteOffset() == 40 * 96,
          "Engram table byte offset wrong");
  Require(rank1->engram.TableBytes() == 40 * 96, "Engram table bytes wrong");
  Require(!rank0->engram.OwnsRow(40), "rank 0 claimed a rank-1 row");
  Require(rank1->engram.OwnsRow(40) && rank1->engram.LocalRow(40) == 0,
          "rank 1 row mapping wrong");
  Require(!rank1->engram.OwnsRow(-1), "negative row accepted");
}

void TestRejections() {
  auto c = TestConfig();
  c.expert_ff = 511;
  Require(!tp::TpPlan::Create(c, 0, 2, nullptr).has_value(),
          "uneven expert split accepted");
  c = TestConfig();
  c.engram_vocab_sizes = {81};
  Require(!tp::TpPlan::Create(c, 0, 2, nullptr).has_value(),
          "uneven Engram row split accepted");
  c = TestConfig();
  Require(!tp::TpPlan::Create(c, 2, 2, nullptr).has_value(),
          "out-of-range rank accepted");
}

hy4::TensorRef Tensor(std::uint64_t cols, std::uint64_t rows,
                      std::uint64_t experts, gufo::core::GgmlType type) {
  hy4::TensorRef t;
  t.data = reinterpret_cast<const void*>(0x1000);
  t.type = type;
  t.cols = cols;
  t.rows = rows;
  t.experts = experts;
  t.name = "test";
  return t;
}

void TestRoutedBytes() {
  hy4::ModelWeights w;
  w.config = TestConfig();
  hy4::LayerWeights layer;
  layer.ffn_gate_exps =
      Tensor(w.config.expert_latent, w.config.expert_ff, 4, gufo::core::GgmlType::kQ4_K);
  layer.ffn_up_exps = layer.ffn_gate_exps;
  layer.ffn_down_exps =
      Tensor(w.config.expert_ff, w.config.expert_latent, 4, gufo::core::GgmlType::kQ4_K);
  w.layers.push_back(layer);
  auto plan = tp::TpPlan::Create(w.config, 0, 2, nullptr);
  Require(plan.has_value(), "TP plan rejected");
  auto bytes = tp::PlanRoutedBytes(w, plan->experts, nullptr);
  Require(bytes.has_value(), "routed byte plan rejected");
  // One Q4_K row of 256 elements is 144 bytes. Full: gate+up 144*512*4
  // each, down 288*256*4. Local: gate+up 144*256*4 each, down 144*256*4.
  const std::size_t gate_up_full = 144 * 512 * 4;
  const std::size_t down_full = 288 * 256 * 4;
  const std::size_t gate_up_local = 144 * 256 * 4;
  const std::size_t down_local = 144 * 256 * 4;
  Require(bytes->full_encoded_bytes == 2 * gate_up_full + down_full,
          "full routed bytes wrong");
  Require(bytes->local_encoded_bytes == 2 * gate_up_local + down_local,
          "local routed bytes wrong");
}

void TestResidency() {
  hy4::ModelWeights w;
  w.config = TestConfig();
  hy4::LayerWeights layer;
  layer.ffn_gate_exps =
      Tensor(w.config.expert_latent, w.config.expert_ff, 4, gufo::core::GgmlType::kQ4_K);
  layer.ffn_up_exps = layer.ffn_gate_exps;
  layer.ffn_down_exps =
      Tensor(w.config.expert_ff, w.config.expert_latent, 4, gufo::core::GgmlType::kQ4_K);
  w.layers.push_back(layer);
  w.per_layer_token_embd = Tensor(96, 80, 1, gufo::core::GgmlType::kF8_E4M3);
  auto plan = tp::TpPlan::Create(w.config, 0, 2, nullptr);
  Require(plan.has_value(), "TP plan rejected");
  auto bytes = tp::PlanResidency(w, *plan, nullptr);
  Require(bytes.has_value(), "residency plan rejected");
  Require(bytes->expert_full_bytes == 3 * 144 * 512 * 4,
          "full expert bytes wrong");
  Require(bytes->expert_local_bytes == 3 * 144 * 256 * 4,
          "local expert bytes wrong");
  Require(bytes->engram_full_bytes == 96 * 80 &&
              bytes->engram_local_bytes == 96 * 40,
          "Engram residency wrong");
  Require(bytes->local_bytes == bytes->replicated_bytes +
                                     bytes->expert_local_bytes +
                                     bytes->engram_local_bytes,
          "local residency total wrong");
}

void RequireCpus(const std::vector<int>& actual,
                 const std::vector<int>& expected, const char* message) {
  if (actual != expected) {
    throw std::runtime_error(message);
  }
}

void WriteFile(const std::filesystem::path& path, const std::string& content) {
  std::filesystem::create_directories(path.parent_path());
  std::ofstream file(path, std::ios::binary);
  file << content;
}

void TestParseLinuxCpuList() {
  RequireCpus(step41::ParseLinuxCpuList("7"), {7}, "single CPU parse");
  RequireCpus(step41::ParseLinuxCpuList("0,2,4"), {0, 2, 4},
              "comma list parse");
  RequireCpus(step41::ParseLinuxCpuList("13-15"), {13, 14, 15},
              "range parse");
  RequireCpus(step41::ParseLinuxCpuList("0,13-15,24-25\n"),
              {0, 13, 14, 15, 24, 25}, "mixed list parse");
  RequireCpus(step41::ParseLinuxCpuList(" 0 , 13-15\t\n"),
              {0, 13, 14, 15}, "whitespace parse");
  RequireCpus(step41::ParseLinuxCpuList("3,3,1-2,2"), {1, 2, 3},
              "duplicate parse");
  Require(step41::ParseLinuxCpuList("abc").empty(),
          "alpha parse accepted");
  Require(step41::ParseLinuxCpuList("5-2").empty(),
          "reverse range accepted");
  Require(step41::ParseLinuxCpuList("").empty(), "empty list accepted");
  Require(step41::ParseLinuxCpuList("   \n").empty(),
          "blank list accepted");
  Require(step41::ParseLinuxCpuList("1,,2").empty(),
          "empty token accepted");
  Require(step41::ParseLinuxCpuList("5-").empty(),
          "open range accepted");
  Require(step41::ParseLinuxCpuList("0-5000").empty(),
          "huge range accepted");
}

void TestCollectInterruptCpusFromSysfs() {
  struct TempRoot {
    std::filesystem::path path;
    TempRoot() {
      const auto stamp =
          std::chrono::steady_clock::now().time_since_epoch().count();
      path = std::filesystem::temp_directory_path() /
             ("gufo_step41_irq_" + std::to_string(stamp));
      std::filesystem::create_directories(path);
    }
    ~TempRoot() {
      std::error_code ec;
      std::filesystem::remove_all(path, ec);
    }
  } root;
  const auto dev_target =
      root.path / "devices/pci0000:c0/0000:c9:00.5/usb4_rdma0";
  std::filesystem::create_directories(dev_target);
  const auto ib_device = root.path / "class/infiniband/usb4_rdma0";
  std::filesystem::create_directories(ib_device);
  std::filesystem::create_directory_symlink(dev_target,
                                            ib_device / "device");
  const auto msi_root =
      root.path / "devices/pci0000:c0/0000:c9:00.5/msi_irqs";
  WriteFile(msi_root / "94/effective_affinity_list", "0\n");
  WriteFile(msi_root / "95/effective_affinity_list", "13\n");
  WriteFile(msi_root / "96/effective_affinity_list", "0-31\n");
  WriteFile(msi_root / "97/smp_affinity_list", "14\n");
  WriteFile(root.path / "devices/system/cpu/cpu0/topology/thread_siblings_list",
            "0,16\n");
  WriteFile(
      root.path / "devices/system/cpu/cpu13/topology/thread_siblings_list",
      "13,29\n");
  WriteFile(
      root.path / "devices/system/cpu/cpu14/topology/thread_siblings_list",
      "14,30\n");
  RequireCpus(step41::CollectInterruptCpusFromSysfs(
                  root.path, "usb4_rdma0", root.path / "no_proc"),
              {0, 13, 14, 16, 29, 30}, "sysfs interrupt CPUs wrong");
  Require(step41::CollectInterruptCpusFromSysfs(root.path, "").empty(),
          "empty IB device name accepted");
  Require(step41::CollectInterruptCpusFromSysfs(root.path, "missing").empty(),
          "missing IB device accepted");

  // Real Linux layout: msi_irqs/<irq> entries are regular files and affinity
  // masks live under /proc/irq/<irq>/{effective,smp}_affinity_list.
  const auto sys_real = root.path / "sys_real";
  const auto proc_real = root.path / "proc_real";
  const auto dev_real =
      sys_real / "devices/pci0000:c0/0000:c9:00.5/usb4_rdma0";
  std::filesystem::create_directories(dev_real);
  const auto ib_real = sys_real / "class/infiniband/usb4_rdma0";
  std::filesystem::create_directories(ib_real);
  std::filesystem::create_directory_symlink(dev_real, ib_real / "device");
  const auto msi_real =
      sys_real / "devices/pci0000:c0/0000:c9:00.5/msi_irqs";
  WriteFile(msi_real / "96", "edge\n");
  WriteFile(msi_real / "97", "edge\n");
  WriteFile(msi_real / "98", "edge\n");
  WriteFile(proc_real / "irq/96/effective_affinity_list", "0\n");
  WriteFile(proc_real / "irq/97/effective_affinity_list", "13\n");
  WriteFile(proc_real / "irq/98/smp_affinity_list", "0-31\n");
  WriteFile(sys_real / "devices/system/cpu/cpu0/topology/thread_siblings_list",
            "0,16\n");
  WriteFile(sys_real / "devices/system/cpu/cpu13/topology/thread_siblings_list",
            "13,29\n");
  RequireCpus(step41::CollectInterruptCpusFromSysfs(sys_real, "usb4_rdma0",
                                                    proc_real),
              {0, 13, 16, 29}, "procfs+regular-file msi_irqs CPUs wrong");
}

void TestComputeRemainingCpus() {
  RequireCpus(step41::ComputeRemainingCpus({0, 1, 2, 3, 4}, {0, 1, 3}),
              {2, 4}, "normal CPU exclusion wrong");
  RequireCpus(step41::ComputeRemainingCpus({0, 1}, {0}), {0, 1},
              "single remaining CPU starved");
  RequireCpus(step41::ComputeRemainingCpus({0, 1}, {0, 1}), {0, 1},
              "all CPUs excluded starved");
  RequireCpus(step41::ComputeRemainingCpus({3, 1, 1, 2}, {2}), {1, 3},
              "unsorted duplicate CPU exclusion wrong");
}

void TestScopeLengths() {
  step41::ScopeLengths lengths;
  constexpr std::size_t cap = 48U << 20;
  Require(lengths.PaddedBytes(1, 100, cap) == 32U * 1024U,
          "small payload floor wrong");
  Require(lengths.PaddedBytes(1, 40U * 1024U, cap) == 40U * 1024U,
          "40 KiB payload wrong");
  Require(lengths.PaddedBytes(1, 32U * 1024U, cap) == 40U * 1024U,
          "monotonic length regressed");
  Require(lengths.PaddedBytes(2, 32U * 1024U, cap) == 32U * 1024U,
          "separate scope floor wrong");
  constexpr std::size_t large = 2U * 1024U * 1024U;
  Require(lengths.PaddedBytes(1, large, cap) == large,
          "large payload not exact");
  constexpr std::size_t odd_large = (1024U * 1024U) + 100U;
  Require(lengths.PaddedBytes(3, odd_large, cap) == odd_large,
          "odd large payload not exact");
  Require(lengths.PaddedBytes(1, large, 1024U * 1024U) == 1024U * 1024U,
          "large payload window cap wrong");
  Require(lengths.PaddedBytes(1, 100, 0) == 0, "zero window cap wrong");
  lengths.Reset();
  Require(lengths.PaddedBytes(1, 100, cap) == 32U * 1024U,
          "reset did not clear scopes");
}

void TestStep43HostStageSums() {
  // StageSumMask must match hy4_dense.hip.cpp's SumMask formula.
  for (const std::uint64_t value : {0ULL, 1ULL, 0x123456789abcdef0ULL}) {
    for (const std::uint32_t block : {0U, 1U, 17U, 2047U}) {
      std::uint64_t x = value * 0x9E3779B97F4A7C15ULL + block;
      x ^= x >> 29;
      x *= 0xBF58476D1CE4E5B9ULL;
      const std::uint32_t expected =
          static_cast<std::uint32_t>(x ^ (x >> 32));
      Require(step41::StageSumMask(value, block) == expected,
              "step43 stage sum mask formula");
    }
  }
  const std::uint32_t counts[] = {1, 2, 3, 4, 7, 19, 34, 2048, 2049, 4096};
  constexpr std::size_t kMaxTrailerWords = 16U;
  for (const std::uint32_t count : counts) {
    const std::size_t full_floats =
        (static_cast<std::size_t>(count) / 4U) * 4U;
    const std::size_t bytes = static_cast<std::size_t>(count) * sizeof(float);
    const std::size_t expected_blocks =
        (bytes + step41::kStageSumBlockBytes - 1U) /
        step41::kStageSumBlockBytes;
    for (const bool full_trailer : {false, true}) {
      std::vector<float> data(count);
      for (std::size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<float>(static_cast<int>(i % 37U) - 18) * 0.25f;
      }
      const std::uint64_t value = 0x9e3779b97f4a7c15ULL ^ count;
      std::vector<std::uint32_t> sums(kMaxTrailerWords, 0u);
      const std::size_t blocks = step41::WriteHostStageSums(
          data.data(), count, value, sums.data(), full_trailer,
          kMaxTrailerWords);
      Require(blocks == expected_blocks, "step43 stage block count");
      Require(step41::VerifyHostStageSums(data.data(), count, value,
                                          sums.data()),
              "step43 host stage verify");
      if (full_trailer) {
        for (std::size_t b = blocks; b < kMaxTrailerWords; ++b) {
          Require(sums[b] ==
                      step41::StageSumMask(value,
                                           static_cast<std::uint32_t>(b)),
                  "step43 full trailer mask");
        }
      }
      Require(!step41::VerifyHostStageSums(data.data(), count, value + 1U,
                                           sums.data()),
              "step43 changed value verified");
      if (full_floats > 0U) {
        data[0] += 1.0f;
        Require(!step41::VerifyHostStageSums(data.data(), count, value,
                                             sums.data()),
                "step43 quartet change verified");
        data[0] -= 1.0f;
      }
      if (count % 4U != 0U) {
        const std::size_t tail = full_floats;
        Require(tail < count, "step43 tail index");
        const std::uint32_t before = step41::StageBlockQuartetSum(
            data.data(), count, static_cast<std::uint32_t>(blocks - 1U));
        data[tail] += 3.0f;
        const std::uint32_t after = step41::StageBlockQuartetSum(
            data.data(), count, static_cast<std::uint32_t>(blocks - 1U));
        Require(before == after, "step43 tail changed block sum");
        Require(step41::VerifyHostStageSums(data.data(), count, value,
                                            sums.data()),
                "step43 tail change verified");
        data[tail] -= 3.0f;
      }
      if (blocks > 1U) {
        const std::size_t second = step41::kStageSumBlockBytes / sizeof(float);
        if (full_floats > second) {
          data[second] += 1.0f;
          Require(!step41::VerifyHostStageSums(data.data(), count, value,
                                               sums.data()),
                  "step43 second block change verified");
          data[second] -= 1.0f;
        }
      }
    }
  }
}

void TestStep44ApplyStateCap() {
  constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;
  constexpr std::uint64_t kSession512kFp16 =
      224278792ULL + 8455716864ULL;  // ~8.08 GiB
  constexpr std::uint64_t kSession1mFp16 =
      224278792ULL + 16911433728ULL;  // ~15.96 GiB
  constexpr std::uint64_t kSession1mQ8 = 10307921510ULL;  // ~9.6 GiB

  // 16 x 512K FP16 stays at the 22 GiB base floor.
  Require(hy4::Step44ApplyStateCap(42 * kGiB, kSession512kFp16, true) ==
              26 * kGiB,
          "16x512K FP16 42 GiB cap wrong");
  Require(hy4::Step44ApplyStateCap(34 * kGiB, kSession512kFp16, true) ==
              22 * kGiB,
          "16x512K FP16 34 GiB cap wrong");

  // 16 x 1M FP16 lifts the floor to two full sessions (~31.92 GiB) so
  // FitSessions keeps full_sessions=2 (kShared) instead of refusing at 22 GiB.
  constexpr std::uint64_t kTwoSessionFloor = 2 * kSession1mFp16;
  Require(kTwoSessionFloor > 22 * kGiB, "1M FP16 floor sanity");
  Require(hy4::Step44ApplyStateCap(42 * kGiB, kSession1mFp16, true) ==
              kTwoSessionFloor,
          "16x1M FP16 42 GiB cap wrong");

  // 16 x 1M Q8 still fits the 22 GiB base floor.
  Require(hy4::Step44ApplyStateCap(34 * kGiB, kSession1mQ8, true) ==
              22 * kGiB,
          "16x1M Q8 34 GiB cap wrong");

  // Low-RAM 28 GiB at 1M FP16 stays untouched below the two-session floor.
  Require(hy4::Step44ApplyStateCap(28 * kGiB, kSession1mFp16, true) ==
              28 * kGiB,
          "low-RAM 1M FP16 cap changed");

  // Disabled state cap leaves host_left untouched.
  Require(hy4::Step44ApplyStateCap(42 * kGiB, kSession1mFp16, false) ==
              42 * kGiB,
          "disabled state cap changed host_left");
}

void TestFileExistsCached() {
  const auto stamp =
      std::chrono::steady_clock::now().time_since_epoch().count();
  const auto root = std::filesystem::temp_directory_path() /
                    ("gufo_hy4_flags_" + std::to_string(stamp));
  std::filesystem::create_directories(root);
  struct Cleanup {
    std::filesystem::path path;
    ~Cleanup() {
      std::error_code ec;
      std::filesystem::remove_all(path, ec);
    }
  } cleanup{root};

  const auto existing = (root / "existing").string();
  const auto missing = (root / "missing").string();
  WriteFile(existing, "x");
  Require(hy4::detail::FileExistsCached(existing.c_str(), 0, false),
          "existing temp file not found");
  Require(!hy4::detail::FileExistsCached(missing.c_str(), 0, false),
          "missing temp file reported present");
  Require(!hy4::detail::FileExistsCached(existing.c_str(), 500, true),
          "disabled cache reported present");
  Require(!hy4::detail::FileExistsCached(nullptr, 500, false),
          "null path reported present");
  Require(!hy4::detail::FileExistsCached("", 500, false),
          "empty path reported present");

  // ttl_ms=0 reflects create/unlink immediately.
  const auto zero = (root / "zero").string();
  Require(!hy4::detail::FileExistsCached(zero.c_str(), 0, false),
          "zero-ttl missing file reported present");
  WriteFile(zero, "x");
  Require(hy4::detail::FileExistsCached(zero.c_str(), 0, false),
          "zero-ttl created file not seen");
  std::filesystem::remove(zero);
  Require(!hy4::detail::FileExistsCached(zero.c_str(), 0, false),
          "zero-ttl unlinked file still seen");

  // ttl_ms=5000 serves the cached value immediately after unlink.
  const auto cached = (root / "cached").string();
  WriteFile(cached, "x");
  Require(hy4::detail::FileExistsCached(cached.c_str(), 5000, false),
          "cached file initial check failed");
  std::filesystem::remove(cached);
  Require(hy4::detail::FileExistsCached(cached.c_str(), 5000, false),
          "cached value not served after unlink");
}

}  // namespace

int main() {
  TestRanks();
  TestRejections();
  TestRoutedBytes();
  TestResidency();
  TestParseLinuxCpuList();
  TestCollectInterruptCpusFromSysfs();
  TestComputeRemainingCpus();
  TestScopeLengths();
  TestStep43HostStageSums();
  TestStep44ApplyStateCap();
  TestFileExistsCached();
  return 0;
}
