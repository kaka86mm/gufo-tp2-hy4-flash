#include "src/models/hy4_flash/distributed/tp_partition.hpp"

#include <cstdint>
#include <stdexcept>

namespace hy4 = gufo::models::hy4_flash;
namespace tp = gufo::models::hy4_flash::distributed;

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

}  // namespace

int main() {
  TestRanks();
  TestRejections();
  TestRoutedBytes();
  TestResidency();
  return 0;
}
