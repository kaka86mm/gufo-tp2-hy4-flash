#include "src/models/hy4_flash/distributed/tp_partition.hpp"

#include <limits>
#include <utility>

#include "src/core/quant/ggml_dequant.hpp"

namespace gufo::models::hy4_flash::distributed {
namespace {

void SetError(std::string* error_msg, std::string message) {
  if (error_msg != nullptr) {
    *error_msg = std::move(message);
  }
}

std::size_t SpanBytes(core::GgmlType type, std::size_t elements) {
  switch (type) {
    case core::GgmlType::kF32:
      return elements * 4;
    case core::GgmlType::kF16:
    case core::GgmlType::kBF16:
      return elements * 2;
    case core::GgmlType::kF8_E4M3:
      return elements;
    default:
      return gufo::quant::QuantizedRowBytes(type, elements);
  }
}

bool AddChecked(std::size_t* total, std::size_t a, std::size_t b,
                std::size_t c, std::string* error_msg) {
  if (a != 0 && (b > std::numeric_limits<std::size_t>::max() / a ||
                 (b != 0 && c > std::numeric_limits<std::size_t>::max() /
                                     (a * b)))) {
    SetError(error_msg, "TP routed weight plan overflows");
    return false;
  }
  const std::size_t value = a * b * c;
  if (*total > std::numeric_limits<std::size_t>::max() - value) {
    SetError(error_msg, "TP routed weight plan overflows");
    return false;
  }
  *total += value;
  return true;
}

bool AddRowShare(const TensorRef& t, const ExpertPartition& partition,
                 RoutedWeightPlan* plan, std::string* error_msg) {
  const std::size_t row_bytes = t.RowBytes();
  if (t.empty() || row_bytes == 0 || t.rows != partition.expert_ff) {
    SetError(error_msg, "TP routed tensor " + std::string(t.name) +
                            " does not match the intermediate split");
    return false;
  }
  return AddChecked(&plan->full_encoded_bytes, row_bytes, t.rows, t.experts,
                    error_msg) &&
         AddChecked(&plan->local_encoded_bytes, row_bytes,
                    partition.ff_count, t.experts, error_msg);
}

bool AddColumnShare(const TensorRef& t, const ExpertPartition& partition,
                    RoutedWeightPlan* plan, std::string* error_msg) {
  const std::size_t row_bytes = t.RowBytes();
  const std::size_t share_bytes = SpanBytes(t.type, partition.ff_count);
  if (t.empty() || row_bytes == 0 || t.cols != partition.expert_ff) {
    SetError(error_msg, "TP routed tensor " + std::string(t.name) +
                            " does not match the intermediate split");
    return false;
  }
  if (share_bytes == 0) {
    SetError(error_msg,
             "TP share of " + std::string(t.name) +
                 " does not fall on a quantization-block boundary");
    return false;
  }
  return AddChecked(&plan->full_encoded_bytes, row_bytes, t.rows, t.experts,
                    error_msg) &&
         AddChecked(&plan->local_encoded_bytes, share_bytes, t.rows, t.experts,
                    error_msg);
}

}  // namespace

std::optional<TpPlan> TpPlan::Create(const Config& config,
                                     std::uint32_t rank,
                                     std::uint32_t world_size,
                                     std::string* error_msg) {
  if (error_msg != nullptr) {
    error_msg->clear();
  }
  if (world_size != 1 && world_size != 2) {
    SetError(error_msg, "hy_v4_flash supports TP world sizes one and two");
    return std::nullopt;
  }
  if (rank >= world_size) {
    SetError(error_msg, "TP rank is outside the world size");
    return std::nullopt;
  }
  if (config.expert_ff == 0 || config.expert_ff % world_size != 0) {
    SetError(error_msg,
             "expert intermediate size must split evenly across TP ranks");
    return std::nullopt;
  }
  TpPlan plan;
  plan.experts.rank = rank;
  plan.experts.world_size = world_size;
  plan.experts.expert_ff = config.expert_ff;
  plan.experts.ff_count = config.expert_ff / world_size;
  plan.experts.ff_begin = plan.experts.ff_count * rank;

  plan.engram.rank = rank;
  plan.engram.world_size = world_size;
  plan.engram.head_dim = config.engram_head_dim;
  plan.engram.table_rows = config.EngramTableRows();
  if (config.engram_enabled) {
    if (plan.engram.table_rows == 0 ||
        plan.engram.table_rows % world_size != 0) {
      SetError(error_msg,
               "Engram table rows must split evenly across TP ranks");
      return std::nullopt;
    }
    plan.engram.row_count = plan.engram.table_rows / world_size;
    plan.engram.row_begin = plan.engram.row_count * rank;
  }
  if (!plan.Valid()) {
    SetError(error_msg, "TP partition geometry is invalid");
    return std::nullopt;
  }
  return plan;
}

std::optional<RoutedWeightPlan> PlanRoutedBytes(
    const ModelWeights& weights, const ExpertPartition& partition,
    std::string* error_msg) {
  if (error_msg != nullptr) {
    error_msg->clear();
  }
  if (!partition.Valid() ||
      partition.expert_ff != weights.config.expert_ff) {
    SetError(error_msg,
             "TP routed weight plan geometry does not match the model");
    return std::nullopt;
  }
  RoutedWeightPlan plan;
  for (const LayerWeights& layer : weights.layers) {
    if (layer.dense_ffn) {
      continue;
    }
    if (!AddRowShare(layer.ffn_gate_exps, partition, &plan, error_msg) ||
        !AddRowShare(layer.ffn_up_exps, partition, &plan, error_msg) ||
        !AddColumnShare(layer.ffn_down_exps, partition, &plan, error_msg)) {
      return std::nullopt;
    }
  }
  return plan;
}


std::optional<ResidencyPlan> PlanResidency(const ModelWeights& weights,
                                           const TpPlan& plan,
                                           std::string* error_msg) {
  if (error_msg != nullptr) {
    error_msg->clear();
  }
  if (!plan.Valid() || plan.experts.expert_ff != weights.config.expert_ff) {
    SetError(error_msg, "TP residency plan geometry does not match the model");
    return std::nullopt;
  }
  ResidencyPlan out;
  const std::uint64_t ff_count = plan.experts.ff_count;
  const auto add_replicated = [&](const TensorRef& t) {
    if (t.empty()) {
      return;
    }
    out.full_bytes += t.SizeBytes();
    out.replicated_bytes += t.SizeBytes();
  };
  for (const LayerWeights& layer : weights.layers) {
    if (!layer.dense_ffn) {
      for (const TensorRef* t : {&layer.ffn_gate_exps, &layer.ffn_up_exps,
                                 &layer.ffn_down_exps}) {
        const std::uint64_t local_share =
            t == &layer.ffn_down_exps
                ? static_cast<std::uint64_t>(SpanBytes(t->type, ff_count)) *
                      t->rows * t->experts
                : static_cast<std::uint64_t>(t->RowBytes()) * ff_count *
                      t->experts;
        if (t->empty() || local_share == 0) {
          SetError(error_msg, "TP residency found an unbindable expert tensor");
          return std::nullopt;
        }
        out.full_bytes += t->SizeBytes();
        out.expert_full_bytes += t->SizeBytes();
        out.expert_local_bytes += local_share;
      }
    }
    add_replicated(layer.attn_norm);
    add_replicated(layer.attn_sinks);
    add_replicated(layer.wq_a);
    add_replicated(layer.q_a_norm);
    add_replicated(layer.wq_b);
    add_replicated(layer.wkv_a_mqa);
    add_replicated(layer.kv_a_norm);
    add_replicated(layer.wk_b);
    add_replicated(layer.wv_b);
    add_replicated(layer.wo);
    add_replicated(layer.attn_gate);
    add_replicated(layer.attn_post_norm);
    add_replicated(layer.indexer_attn_k);
    add_replicated(layer.indexer_k_norm);
    add_replicated(layer.indexer_kpool_value);
    add_replicated(layer.indexer_kpool_gate);
    add_replicated(layer.indexer_kpool_ape);
    add_replicated(layer.indexer_kpool_norm);
    add_replicated(layer.indexer_attn_q_b);
    add_replicated(layer.indexer_proj);
    add_replicated(layer.ffn_norm);
    add_replicated(layer.ffn_post_norm);
    add_replicated(layer.ffn_gate);
    add_replicated(layer.ffn_up);
    add_replicated(layer.ffn_down);
    add_replicated(layer.router);
    add_replicated(layer.router_bias);
    add_replicated(layer.routed_down);
    add_replicated(layer.routed_up);
    add_replicated(layer.ffn_gate_shexp);
    add_replicated(layer.ffn_up_shexp);
    add_replicated(layer.ffn_down_shexp);
    add_replicated(layer.engram_kv);
    add_replicated(layer.engram_kv_b);
    add_replicated(layer.engram_gate);
    add_replicated(layer.engram_lookup_norm);
    add_replicated(layer.engram_pre_gamma);
    add_replicated(layer.engram_hc_scale);
    add_replicated(layer.hc_attn_fn);
    add_replicated(layer.hc_attn_base);
    add_replicated(layer.hc_attn_scale);
    add_replicated(layer.hc_ffn_fn);
    add_replicated(layer.hc_ffn_base);
    add_replicated(layer.hc_ffn_scale);
    add_replicated(layer.nextn_eh_proj);
    add_replicated(layer.nextn_enorm);
    add_replicated(layer.nextn_hnorm);
    add_replicated(layer.nextn_shared_head_norm);
  }
  add_replicated(weights.token_embd);
  add_replicated(weights.output);
  add_replicated(weights.output_norm);
  add_replicated(weights.output_hc_fn);
  add_replicated(weights.output_hc_base);
  add_replicated(weights.output_hc_scale);
  if (!weights.per_layer_token_embd.empty()) {
    out.full_bytes += weights.per_layer_token_embd.SizeBytes();
    out.engram_full_bytes = weights.per_layer_token_embd.SizeBytes();
    out.engram_local_bytes = plan.engram.TableBytes();
  }
  out.local_bytes = out.replicated_bytes + out.expert_local_bytes +
                    out.engram_local_bytes;
  return out;
}

}  // namespace gufo::models::hy4_flash::distributed
