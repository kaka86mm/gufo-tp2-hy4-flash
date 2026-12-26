#include "src/models/hy4_flash/engine_impl.hpp"

namespace gufo::models::hy4_flash {

bool Hy4Engine::Impl::CanDflyBatchTree() const {
    return dfly_loaded_ && !dfly_corr_attn_ && !NoStep16() &&
           std::getenv("HY4_NO_PREFETCH_ENGRAM") == nullptr;
  }

void Hy4Engine::Impl::ResetSpecPldState(State& s) noexcept {
    s.pld_cooldown = 0u;
    s.pld_streak = 0u;
    s.pld_fail_shift = 0u;
    s.pld_just_broke_streak = false;
    s.spec_acc_ema_milli = 3200u;
  }

bool Hy4Engine::Impl::HasRankSymmetricSelfPld6(State& s, int anchor,
                                bool collective_env_only) {
    const std::size_t hist_n = s.tokens.size();
    if (hist_n < 4u) return false;
    SyncNgramIndex(s);
    if (s.ngram_head.empty()) return false;
    const std::size_t V = hist_n + 1u;
    const auto at = [&](std::size_t idx) -> std::int32_t {
      if (idx >= hist_n) return anchor;
      if (s.HasVisionRope() && idx < s.rope_prefix_len &&
          s.rope.ContainsImageToken(static_cast<std::uint32_t>(idx))) {
        return -1;
      }
      return s.tokens[idx];
    };
    const std::uint32_t max_mlen =
        (!Hy4EnvTruthy("HY4_NO_STEP26") && !Hy4EnvTruthy("HY4_NO_STEP26_PLD"))
            ? 24u
            : 8u;
    const bool step42_dual =
        collective_env_only
            ? (!Hy4EnvTruthy("HY4_NO_STEP42") &&
               !Hy4EnvTruthy("HY4_NO_STEP42_DUAL_PLD"))
            : Step42DualBranchPldEnabled();
    const bool sam_on =
        collective_env_only
            ? (!Hy4EnvTruthy("HY4_NO_STEP39") &&
               !Hy4EnvTruthy("HY4_NO_STEP39_SAM"))
            : Step39SamEnabled();
    const bool eager_on =
        sam_on && (collective_env_only
                       ? Hy4EnvTruthy("HY4_STEP39_SAM_EAGER")
                       : Step39SamEagerEnabled());
    bool need_3gram = true;
    if (eager_on) {
      s.sam.Sync(static_cast<std::uint32_t>(hist_n),
                 [&](std::uint32_t idx) { return NgramTokenAt(s, idx); });
      const auto at_u32 = [&](std::uint32_t idx) -> std::int32_t {
        return at(static_cast<std::size_t>(idx));
      };
      const int tail_arr[1] = {anchor};
      const SessionSam::Match m = s.sam.Lookup(
          static_cast<std::uint32_t>(hist_n), at_u32,
          std::span<const int>(tail_arr, 1), 4u, max_mlen, 4u);
      if (m.match_len >= 6u &&
          ((!m.has_alt && m.cont.size() >= 4u) ||
           (step42_dual && m.has_alt && m.cont.size() >= 2u))) {
        return true;
      }
      need_3gram = (hist_n > SessionSam::kWindowTokens && m.match_len < 6u);
    }
    if (need_3gram) {
      const std::int32_t q0 = at(V - 3u);
      const std::int32_t q1 = at(V - 2u);
      const std::int32_t q2 = at(V - 1u);
      if (!(q0 < 0 || q1 < 0 || q2 < 0)) {
        const std::uint32_t b =
            Hash3Gram(q0, q1, q2) & (State::kNgramBuckets - 1u);
        std::uint32_t best_mlen = 0u;
        std::int32_t best_pos = -1;
        std::uint32_t alt_mlen = 0u;
        std::int32_t alt_pos = -1;
        std::uint32_t probes = 0u;
        for (std::int32_t pos = s.ngram_head[b];
             pos >= 2 && probes < 64u;
             pos = s.ngram_prev[static_cast<std::size_t>(pos)], ++probes) {
          const std::size_t upos = static_cast<std::size_t>(pos);
          if (upos + 1u >= hist_n) continue;
          if (at(upos) != q2 || at(upos - 1u) != q1 || at(upos - 2u) != q0) continue;
          std::uint32_t mlen = 3u;
          while (mlen < max_mlen && upos >= mlen && V > mlen) {
            const std::int32_t hist = at(upos - mlen);
            const std::int32_t query = at(V - 1u - mlen);
            if (hist < 0 || query < 0 || hist != query) break;
            ++mlen;
          }
          if (mlen > best_mlen) {
            if (best_pos >= 0 && best_mlen >= 4u &&
                at(static_cast<std::size_t>(best_pos) + 1u) != at(upos + 1u) &&
                best_mlen > alt_mlen) {
              alt_mlen = best_mlen;
              alt_pos = best_pos;
            }
            best_mlen = mlen;
            best_pos = pos;
            if (best_mlen == max_mlen && alt_pos >= 0 &&
                (!step42_dual || alt_mlen >= max_mlen)) {
              break;
            }
          } else if (mlen >= 4u && mlen > alt_mlen && best_pos >= 0 &&
                     at(upos + 1u) !=
                         at(static_cast<std::size_t>(best_pos) + 1u)) {
            alt_mlen = mlen;
            alt_pos = pos;
          }
        }
        if (best_pos >= 0 && best_mlen >= 6u) {
          const std::size_t bstart = static_cast<std::size_t>(best_pos) + 1u;
          std::uint32_t cont_len = 0u;
          for (std::size_t p = bstart; p < hist_n && cont_len < 4u; ++p) {
            if (at(p) < 0) break;
            ++cont_len;
          }
          bool conflict = false;
          if (alt_pos >= 0 &&
              (!step42_dual ||
               (alt_mlen >= 6u && alt_mlen >= best_mlen))) {
            const std::size_t astart = static_cast<std::size_t>(alt_pos) + 1u;
            if (astart < hist_n && at(astart) >= 0 && at(astart) != at(bstart)) {
              conflict = true;
            }
          }
          if (!conflict && cont_len >= 4u) return true;
          if (step42_dual && conflict && cont_len >= 2u) return true;
        }
        if (sam_on && !eager_on && probes >= 64u && best_mlen < 8u) {
          s.sam.Sync(static_cast<std::uint32_t>(hist_n),
                     [&](std::uint32_t idx) { return NgramTokenAt(s, idx); });
          const auto at_u32 = [&](std::uint32_t idx) -> std::int32_t {
            return at(static_cast<std::size_t>(idx));
          };
          const int tail_arr[1] = {anchor};
          const SessionSam::Match m = s.sam.Lookup(
              static_cast<std::uint32_t>(hist_n), at_u32,
              std::span<const int>(tail_arr, 1), 4u, max_mlen, 4u);
          if (m.match_len >= 6u &&
              ((!m.has_alt && m.cont.size() >= 4u) ||
               (step42_dual && m.has_alt && m.cont.size() >= 2u))) {
            return true;
          }
        }
      }
    }
    const bool byte_pld_on =
        collective_env_only ? Step43BytePldCollectiveEnvEnabled()
                            : Step43BytePldEnabled();
    if (byte_pld_on && vocab_bytes_.Ready()) {
      s.byte_pld.Sync(vocab_bytes_, static_cast<std::uint32_t>(hist_n),
                      [&](std::uint32_t idx) { return NgramTokenAt(s, idx); });
      const auto bm = s.byte_pld.Lookup(
          vocab_bytes_, static_cast<std::uint32_t>(hist_n),
          [&](std::uint32_t idx) { return at(idx); },
          std::span<const int>(&anchor, 1), 4u, 32u, 10u,
          /*require_bpe_divergence=*/true);
      return (bm.equiv_mlen >= 8u) &&
             ((bm.alt_cont.empty() && bm.cont.size() >= 4u) ||
              (step42_dual && !bm.alt_cont.empty() &&
               bm.cont.size() >= 2u));
    }
    return false;
  }

bool Hy4Engine::Impl::CanBytePldHealDuringCooldown(const State& s) const noexcept {
    return s.pld_cooldown > 0u && s.pld_just_broke_streak &&
           Step43BytePldEnabled() && vocab_bytes_.Ready();
  }

const DeviceTensor& Hy4Engine::Impl::DflyHead() const {
    if (!NoStep14() && !NoStep14Head() && !dfly_head_q4k_.empty()) {
      return dfly_head_q4k_;
    }
    return draft_head_.empty() ? output_ : draft_head_;
  }

const DeviceTensor& Hy4Engine::Impl::DflyCorrGate() const {
    return (!NoStep14() && !NoStep14Head() && !dfly_corr_gate_q4k_.empty())
               ? dfly_corr_gate_q4k_
               : dfly_corr_gate_;
  }

const DeviceTensor& Hy4Engine::Impl::DflyCorrUp() const {
    return (!NoStep14() && !NoStep14Head() && !dfly_corr_up_q4k_.empty())
               ? dfly_corr_up_q4k_
               : dfly_corr_up_;
  }

const DeviceTensor& Hy4Engine::Impl::DflyCorrDown() const {
    return (!NoStep14() && !NoStep14Head() && !dfly_corr_down_q4k_.empty())
               ? dfly_corr_down_q4k_
               : dfly_corr_down_;
  }

std::uint32_t Hy4Engine::Impl::DflyMaxDrafts() const noexcept {
    if (dfly_sample_from_anchor_) {
      return std::min<std::uint32_t>(
          dfly_block_,
          dfly_lc_num_slots_ > 0u ? dfly_lc_num_slots_ : dfly_block_);
    }
    return dfly_block_ > 1u ? (dfly_block_ - 1u) : 0u;
  }

bool Hy4Engine::Impl::UseDfly21Lc() const {
    if (!dfly_logit_corr_) return false;
    if (const char* v = std::getenv("HY4_NO_STEP37")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
    }
    // In TP2, `use_lc` changes `conf_active` -> `conf_len` -> collective
    // AllReduce byte count in DflyDraftTree / DflyDraftBatch. Never read
    // an unsynchronized per-host `/tmp` file for a collective size.
    if (comm_ && comm_->world_size() == 2) return true;
    return !Hy4FileExists("/tmp/hy4-no-step37");
  }

bool Hy4Engine::Impl::UseDflyCausalAttn() const {
    if (const char* v = std::getenv("HY4_NO_STEP37")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
    }
    if (const char* v = std::getenv("HY4_NO_STEP37_CAUSAL")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
    }
    if (Hy4FileExists("/tmp/hy4-no-step37-causal")) return false;
    if (dfly_attn_causal_) return true;
    return EnvFlag("HY4_DFLY_CAUSAL") || Hy4FileExists("/tmp/hy4-dfly-causal");
  }

const DeviceTensor& Hy4Engine::Impl::DflyLcOutProj() const {
    return (Step38Dfly21LcQ8Enabled() && !dfly_lc_out_proj_q8_.empty())
               ? dfly_lc_out_proj_q8_
               : dfly_lc_out_proj_;
  }

int Hy4Engine::Impl::DflyLcOutTypeCode(GgmlType t) const {
    switch (t) {
      case GgmlType::kBF16:
        return 30;  // HY4_TYPE_BF16
      case GgmlType::kQ8_0:
        return 8;   // HY4_TYPE_Q8_0
      default:
        throw std::runtime_error("unsupported dfly lc out_proj type");
    }
  }

DeviceTensor Hy4Engine::Impl::DflyLcOutLocal(const DeviceTensor& lc_out,
                                            std::uint32_t head_rows,
                                            bool tp_shard) const {
    DeviceTensor local = lc_out;
    const std::uint32_t local_rows = tp_shard ? (head_rows / 2u) : head_rows;
    if (tp_shard) {
      const std::size_t row_bytes = RowBytes(lc_out.type, dfly_lc_rank_);
      local.data = static_cast<char*>(lc_out.data) +
                   static_cast<std::size_t>(rank_) * local_rows * row_bytes;
    }
    local.rows = local_rows;
    return local;
  }

void Hy4Engine::Impl::DflyComputeBaseLogits(const DeviceTensor& head,
                             std::uint32_t head_rows, bool tp_shard,
                             const float* x_rows, std::uint32_t tokens) {
    if (tokens == 0u || dfly_lc_base_logits_ == nullptr) return;
    const std::uint32_t local_rows = tp_shard ? (head_rows / 2u) : head_rows;
    DeviceTensor base_head = head;
    if (tp_shard) {
      const std::size_t row_bytes = RowBytes(head.type, config_.hidden_size);
      base_head.data = static_cast<char*>(head.data) +
                       static_cast<std::size_t>(rank_) * local_rows *
                           row_bytes;
    }
    base_head.rows = local_rows;
    const std::uint32_t max_gemv_tokens =
        Step43DflyEnabled()
            ? std::min<std::uint32_t>(
                  16u, SampleUintFile("/tmp/hy4-step43-dfly-gemv-max", 8u))
            : 3u;
    if (tokens <= max_gemv_tokens && !NoStep6() &&
        (base_head.type == GgmlType::kQ8_0 ||
         base_head.type == GgmlType::kQ4_K) &&
        hy4_gemv(static_cast<int>(base_head.type), base_head.data, x_rows,
                 dfly_lc_base_logits_, local_rows, config_.hidden_size, tokens,
                 gemv_scratch_, nullptr) == 0) {
      return;
    }
    if (tokens >= 4u && (local_rows % 16u) == 0u &&
        (config_.hidden_size % 256u) == 0u &&
        (base_head.type == GgmlType::kQ4_K ||
         base_head.type == GgmlType::kQ6_K ||
         base_head.type == GgmlType::kQ8_0) &&
        std::getenv("HY4_NO_F16_DENSE") == nullptr &&
        hy4_f16_dense(static_cast<int>(base_head.type), base_head.data, x_rows,
                      dfly_lc_base_logits_, local_rows, tokens,
                      config_.hidden_size, 1u, 0u, nullptr) == 0) {
      return;
    }
    DenseMatmulN(base_head, x_rows, dfly_lc_base_logits_, local_rows, tokens,
                 config_.hidden_size);
  }

void Hy4Engine::Impl::DflyComputeBatchBaseLogits(const DeviceTensor& head,
                                  std::uint32_t head_rows, bool tp_shard,
                                  std::uint32_t ns,
                                  const std::vector<std::uint32_t>& capped,
                                  std::uint32_t* sess_base_off) {
    std::uint32_t sel_host[kDflyBatchRows];
    std::uint32_t total_rows = 0u;
    for (std::uint32_t s = 0u; s < ns; ++s) {
      sess_base_off[s] = total_rows;
      for (std::uint32_t step = 0u; step < capped[s]; ++step) {
        const std::uint32_t slot_k =
            dfly_sample_from_anchor_ ? step : (step + 1u);
        sel_host[total_rows++] = s * dfly_block_ + slot_k;
      }
    }
    if (total_rows == 0u) return;
    Check(hipMemcpy(dfly_rope_pos_, sel_host,
                    static_cast<std::size_t>(total_rows) *
                        sizeof(std::uint32_t),
                    hipMemcpyHostToDevice),
          "dfly batch base row ids");
    CheckKernel(hy4_gather_rows_f32(dfly_xn_, dfly_rope_pos_, dfly_y_,
                                    total_rows, config_.hidden_size, nullptr),
                "dfly batch gather base rows");
    DflyComputeBaseLogits(head, head_rows, tp_shard, dfly_y_, total_rows);
  }

bool Hy4Engine::Impl::DflyLcScaleAndConf(float s_scale, const float* hs, float* conf_out,
                          int conf_mode, std::uint32_t na,
                          hipStream_t stream) {
    if (dfly_lc_low_ == nullptr) return true;
    if (conf_mode != 0 && !dfly_conf_with_lc_) conf_mode = 0;
    const float* conf_w =
        (conf_mode != 0 && !dfly_conf_w_.empty())
            ? dfly_conf_w_.as<float>()
            : nullptr;
    const int rc = hy4_dfly21_scale_and_conf(
        dfly_lc_low_, s_scale, hs, conf_w, conf_out, conf_mode, na,
        config_.hidden_size, dfly_lc_rank_, stream);
    if (rc != 0) {
      if (stream != nullptr) return false;
      throw std::runtime_error("hy4_dfly21_scale_and_conf failed");
    }
    return true;
  }

void Hy4Engine::Impl::DflyLcArgmaxRows(const DeviceTensor& lc_out, std::uint32_t head_rows,
                        bool tp_shard, std::uint32_t tokens,
                        std::uint32_t uniform_base_row,
                        const Hy4Dfly21BaseMap* base_map,
                        std::int32_t* out_idx_dev) {
    const std::uint32_t local_rows =
        tp_shard ? (head_rows / 2u) : head_rows;
    DeviceTensor local = DflyLcOutLocal(lc_out, head_rows, tp_shard);
    const int type_code = DflyLcOutTypeCode(lc_out.type);
    if (tp_shard) {
      EnsureHeadTpScratch(tokens);
      if (hy4_dfly21_lc_argmax(
              type_code, local.data, dfly_lc_low_, dfly_lc_base_logits_,
              uniform_base_row, base_map, local_rows, tokens, dfly_lc_rank_,
              nullptr, head_tp_buf_, rank_, nullptr) != 0) {
        throw std::runtime_error("hy4_dfly21_lc_argmax tp failed");
      }
      AllReduce(head_tp_buf_, 4u * tokens, kArLogits);
      CheckKernel(hy4_argmax_pick_tp2(head_tp_buf_, tokens, local_rows,
                                      out_idx_dev),
                  "dfly21 tp argmax pick");
    } else if (hy4_dfly21_lc_argmax(
                   type_code, local.data, dfly_lc_low_,
                   dfly_lc_base_logits_, uniform_base_row, base_map,
                   local_rows, tokens, dfly_lc_rank_, out_idx_dev, nullptr, 0u,
                   nullptr) != 0) {
      throw std::runtime_error("hy4_dfly21_lc_argmax failed");
    }
  }

void Hy4Engine::Impl::DflyLcTop2Rows(const DeviceTensor& lc_out, std::uint32_t head_rows,
                      bool tp_shard, std::uint32_t tokens,
                      std::uint32_t uniform_base_row,
                      const Hy4Dfly21BaseMap* base_map,
                      std::int32_t* out_idx1_host, float* out_val1_host,
                      std::int32_t* out_idx2_host, float* out_val2_host) {
    EnsureTreeScratch();
    const std::uint32_t local_rows =
        tp_shard ? (head_rows / 2u) : head_rows;
    DeviceTensor local = DflyLcOutLocal(lc_out, head_rows, tp_shard);
    const int type_code = DflyLcOutTypeCode(lc_out.type);
    if (tp_shard) {
      EnsureHeadTpScratch(tokens);
      if (hy4_dfly21_lc_top2(
              type_code, local.data, dfly_lc_low_, dfly_lc_base_logits_,
              uniform_base_row, base_map, local_rows, tokens, dfly_lc_rank_,
              nullptr, nullptr, nullptr, nullptr, head_tp_buf_, rank_,
              nullptr) != 0) {
        throw std::runtime_error("hy4_dfly21_lc_top2 tp failed");
      }
      AllReduce(head_tp_buf_, 8u * tokens, kArLogits);
      CheckKernel(hy4_top2_pick_tp2(head_tp_buf_, tokens, local_rows,
                                    tree_top2_idx1_, tree_top2_val1_,
                                    tree_top2_idx2_, tree_top2_val2_),
                  "dfly21 tp top2 pick");
    } else if (hy4_dfly21_lc_top2(
                   type_code, local.data, dfly_lc_low_,
                   dfly_lc_base_logits_, uniform_base_row, base_map,
                   local_rows, tokens, dfly_lc_rank_, tree_top2_idx1_,
                   tree_top2_val1_, tree_top2_idx2_, tree_top2_val2_, nullptr,
                   0u, nullptr) != 0) {
      throw std::runtime_error("hy4_dfly21_lc_top2 failed");
    }
    Check(hipMemcpy(out_idx1_host, tree_top2_idx1_,
                    tokens * sizeof(std::int32_t), hipMemcpyDeviceToHost),
          "dfly21 top2 idx1");
    Check(hipMemcpy(out_val1_host, tree_top2_val1_, tokens * sizeof(float),
                    hipMemcpyDeviceToHost),
          "dfly21 top2 val1");
    Check(hipMemcpy(out_idx2_host, tree_top2_idx2_,
                    tokens * sizeof(std::int32_t), hipMemcpyDeviceToHost),
          "dfly21 top2 idx2");
    Check(hipMemcpy(out_val2_host, tree_top2_val2_, tokens * sizeof(float),
                    hipMemcpyDeviceToHost),
          "dfly21 top2 val2");
  }

bool Hy4Engine::Impl::DflyLcTop4Rows(const DeviceTensor& lc_out, std::uint32_t head_rows,
                      std::uint32_t tokens,
                      std::uint32_t uniform_base_row,
                      const Hy4Dfly21BaseMap* base_map,
                      std::vector<std::int32_t>* out_idx,
                      std::vector<float>* out_val) {
    EnsureTreeScratch();
    if (tree_top4_idx_ == nullptr || tree_top4_val_ == nullptr) return false;
    const int type_code = DflyLcOutTypeCode(lc_out.type);
    if (hy4_dfly21_lc_top4(type_code, lc_out.data, dfly_lc_low_,
                           dfly_lc_base_logits_, uniform_base_row, base_map,
                           head_rows, tokens, dfly_lc_rank_, tree_top4_idx_,
                           tree_top4_val_, nullptr, 0u, nullptr) != 0) {
      return false;
    }
    for (std::uint32_t s = 0u; s < 4u; ++s) {
      Check(hipMemcpy(out_idx->data() + static_cast<std::size_t>(s) * tokens,
                      tree_top4_idx_ + static_cast<std::size_t>(s) * tokens,
                      tokens * sizeof(std::int32_t), hipMemcpyDeviceToHost),
            "dfly21 top4 idx");
      Check(hipMemcpy(out_val->data() + static_cast<std::size_t>(s) * tokens,
                      tree_top4_val_ + static_cast<std::size_t>(s) * tokens,
                      tokens * sizeof(float), hipMemcpyDeviceToHost),
            "dfly21 top4 val");
    }
    return true;
  }

Hy4Engine::Impl::DflyBackboneViews Hy4Engine::Impl::DflyBackbone(const DflyLayer& l, bool tp_dfly,
                                 std::uint32_t head_begin,
                                 std::uint32_t cur_heads,
                                 std::uint32_t head_v,
                                 std::uint32_t inter_begin,
                                 std::uint32_t cur_inter) {
    const bool q4k = Step30DflyQ4KEnabled();
    const DeviceTensor& gate_base =
        (q4k && !l.gate_q4k.empty()) ? l.gate_q4k : l.gate;
    const DeviceTensor& o_base =
        tp_dfly ? ((q4k && !l.o_tp_q4k.empty()) ? l.o_tp_q4k : l.o_tp)
                : ((q4k && !l.o_q4k.empty()) ? l.o_q4k : l.o);
    const DeviceTensor& fg_base =
        (q4k && !l.ffn_gate_q4k.empty()) ? l.ffn_gate_q4k : l.ffn_gate;
    const DeviceTensor& fu_base =
        (q4k && !l.ffn_up_q4k.empty()) ? l.ffn_up_q4k : l.ffn_up;
    const DeviceTensor& fd_base =
        tp_dfly
            ? ((q4k && !l.ffn_down_tp_q4k.empty()) ? l.ffn_down_tp_q4k
                                                   : l.ffn_down_tp)
            : ((q4k && !l.ffn_down_q4k.empty()) ? l.ffn_down_q4k : l.ffn_down);
    DflyBackboneViews v;
    v.gate = gate_base;
    v.gate.rows = cur_heads * head_v;
    v.gate.data = static_cast<char*>(gate_base.data) +
                  static_cast<std::size_t>(head_begin) * head_v *
                      RowBytes(gate_base.type, gate_base.cols);
    v.o = o_base;
    v.ffn_gate = fg_base;
    v.ffn_gate.rows = cur_inter;
    v.ffn_gate.data = static_cast<char*>(fg_base.data) +
                      static_cast<std::size_t>(inter_begin) *
                          RowBytes(fg_base.type, fg_base.cols);
    v.ffn_up = fu_base;
    v.ffn_up.rows = cur_inter;
    v.ffn_up.data = static_cast<char*>(fu_base.data) +
                    static_cast<std::size_t>(inter_begin) *
                        RowBytes(fu_base.type, fu_base.cols);
    v.ffn_down = fd_base;
    return v;
  }

DeviceTensor Hy4Engine::Impl::UploadDflyExperts(DflySafeTensors& st, const std::string& name,
                                 std::uint32_t experts, std::uint64_t rows,
                                 std::uint64_t cols, const char* label) {
    const std::size_t per_expert = static_cast<std::size_t>(rows) * cols;
    if (per_expert % 32 != 0)
      throw std::runtime_error(std::string("dfly moe shape: ") + label);
    const std::size_t blocks = per_expert / 32;
    DeviceTensor d;
    d.rows = static_cast<std::uint32_t>(rows * experts);
    d.cols = static_cast<std::uint32_t>(cols);
    d.experts = experts;
    d.type = GgmlType::kQ8_0;
    d.data = NewDevice<DflyQ8Block>(blocks * experts);
    std::vector<float> host;
    std::vector<DflyQ8Block> q(blocks);
    std::string error;
    for (std::uint32_t e = 0; e < experts; ++e) {
      if (!st.ReadSlice(name, static_cast<std::uint64_t>(e) * per_expert,
                        per_expert, &host, &error))
        throw std::runtime_error("dfly: " + error);
      for (std::size_t b = 0; b < blocks; ++b) {
        const float* v = host.data() + b * 32;
        float amax = 0.0F;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(v[i]));
        const float scale = amax / 127.0F;
        const float inv = scale > 0.0F ? 1.0F / scale : 0.0F;
        q[b].d = __float2half(scale);
        for (int i = 0; i < 32; ++i)
          q[b].qs[i] = static_cast<std::int8_t>(std::lrintf(v[i] * inv));
      }
      Check(hipMemcpy(d.as<DflyQ8Block>() + e * blocks, q.data(),
                      blocks * sizeof(DflyQ8Block), hipMemcpyHostToDevice),
            label);
    }
    return d;
  }

void Hy4Engine::Impl::MirrorDraftLayerToQ8(DeviceLayer& d) {
    d.wq_a = MakeQ8Mirror(d.wq_a, "draft wq_a q8");
    d.wq_b = MakeQ8Mirror(d.wq_b, "draft wq_b q8");
    d.wkv_a_mqa = MakeQ8Mirror(d.wkv_a_mqa, "draft wkv q8");
    d.wk_b = MakeQ8Mirror(d.wk_b, "draft wk_b q8");
    d.wv_b = MakeQ8Mirror(d.wv_b, "draft wv_b q8");
    d.wo = MakeQ8Mirror(d.wo, "draft wo q8");
    d.attn_gate = MakeQ8Mirror(d.attn_gate, "draft attn_gate q8");
    d.router = MakeQ8Mirror(d.router, "draft router q8");
    d.routed_down = MakeQ8Mirror(d.routed_down, "draft routed_down q8");
    d.routed_up = MakeQ8Mirror(d.routed_up, "draft routed_up q8");
    d.gate_exps = MakeQ8Mirror(d.gate_exps, "draft gate_exps q8");
    d.up_exps = MakeQ8Mirror(d.up_exps, "draft up_exps q8");
    d.down_exps = MakeQ8Mirror(d.down_exps, "draft down_exps q8");
    d.gate_shexp = MakeQ8Mirror(d.gate_shexp, "draft gate_shexp q8");
    d.up_shexp = MakeQ8Mirror(d.up_shexp, "draft up_shexp q8");
    d.down_shexp = MakeQ8Mirror(d.down_shexp, "draft down_shexp q8");
    d.nextn_eh_proj = MakeQ8Mirror(d.nextn_eh_proj, "draft eh_proj q8");
  }

DeviceTensor Hy4Engine::Impl::UploadDfly(const std::vector<float>& host, std::uint64_t rows,
                          std::uint64_t cols, bool quantize,
                          const char* label) {
    DeviceTensor d;
    d.rows = static_cast<std::uint32_t>(rows);
    d.cols = static_cast<std::uint32_t>(cols);
    d.experts = 1;
    std::size_t bytes = 0;
    std::vector<DflyQ8Block> blocks;
    if (quantize) {
      if (cols % 32 != 0 || host.size() != rows * cols) {
        throw std::runtime_error(std::string("dfly shape: ") + label);
      }
      blocks.resize(rows * cols / 32);
      for (std::size_t b = 0; b < blocks.size(); ++b) {
        const float* v = host.data() + b * 32;
        float amax = 0.0F;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(v[i]));
        const float scale = amax / 127.0F;
        const float inv = scale > 0.0F ? 1.0F / scale : 0.0F;
        blocks[b].d = __float2half(scale);
        for (int i = 0; i < 32; ++i) {
          blocks[b].qs[i] =
              static_cast<std::int8_t>(std::lrintf(v[i] * inv));
        }
      }
      bytes = blocks.size() * sizeof(DflyQ8Block);
      d.type = GgmlType::kQ8_0;
    } else {
      bytes = host.size() * sizeof(float);
      d.type = GgmlType::kF32;
    }
    auto b = std::make_unique<GpuBuffer>(bytes);
    Check(hipMemcpy(b->ptr,
                    quantize ? static_cast<const void*>(blocks.data())
                             : static_cast<const void*>(host.data()),
                    bytes, hipMemcpyHostToDevice),
          label);
    d.data = b->ptr;
    buffers_.push_back(std::move(b));
    return d;
  }

DeviceTensor Hy4Engine::Impl::UploadDflyBf16(const std::vector<std::uint16_t>& host,
                              std::uint64_t rows, std::uint64_t cols,
                              const char* label) {
    DeviceTensor d;
    d.rows = static_cast<std::uint32_t>(rows);
    d.cols = static_cast<std::uint32_t>(cols);
    d.experts = 1;
    d.type = GgmlType::kBF16;
    if (host.size() != static_cast<std::size_t>(rows) * cols) {
      throw std::runtime_error(std::string("dfly bf16 shape: ") + label);
    }
    const std::size_t bytes = host.size() * sizeof(std::uint16_t);
    auto b = std::make_unique<GpuBuffer>(bytes);
    Check(hipMemcpy(b->ptr, host.data(), bytes, hipMemcpyHostToDevice), label);
    d.data = b->ptr;
    buffers_.push_back(std::move(b));
    return d;
  }

void Hy4Engine::Impl::LoadDfly(const std::string& path) {
    if (config_.hidden_size != 3072 || config_.kv_lora_rank != 512 ||
        config_.rotary_dim != 64 || config_.NopeDim() != 192 ||
        config_.q_lora_rank != 1024 || config_.value_length_mla != 256) {
      std::fprintf(stderr, "[dfly] dimensions do not match this checkpoint\n");
      return;
    }
    DflySafeTensors st;
    std::string error;
    if (!st.Open(path, &error)) {
      std::fprintf(stderr, "[dfly] %s\n", error.c_str());
      return;
    }
    constexpr std::uint64_t kHidden = 3072, kHeads = 32, kQLora = 1024,
                           kKvLora = 512, kNope = 192, kRope = 64,
                           kHeadK = kNope + kRope, kHeadV = 256,
                           kLatent = kKvLora + kRope, kInter = 9216;
    std::vector<float> host;
    auto matrix = [&](const std::string& name, std::uint64_t rows,
                      std::uint64_t cols, DeviceTensor* out) {
      if (!st.Read(name, {rows, cols}, &host, &error)) {
        throw std::runtime_error("dfly: " + error);
      }
      *out = UploadDfly(host, rows, cols, true, name.c_str());
    };
    auto vector = [&](const std::string& name, std::uint64_t n,
                      DeviceTensor* out) {
      if (!st.Read(name, {n}, &host, &error)) {
        throw std::runtime_error("dfly: " + error);
      }
      *out = UploadDfly(host, 1, n, false, name.c_str());
    };
    const std::string top = "model.dfly_layers.";
    const bool has_lc = st.Has(top + "logit_correction.out_proj.weight");
    // The file states its own geometry. A converted checkpoint carries
    // `block_size` and `target_layers`; a file without them is the original
    // 5-layer, block-8 drafter.
    std::uint32_t dfly_layers = 0;
    while (st.Has(top + std::to_string(dfly_layers) + ".input_layernorm.weight"))
      ++dfly_layers;
    if (dfly_layers == 0 || dfly_layers > kDflyLayersMax) {
      std::fprintf(stderr, "[dfly] unsupported layer count %u\n", dfly_layers);
      return;
    }
    std::vector<float> geo;
    if (st.Read(top + "block_size", {1}, &geo, nullptr) && geo.size() == 1) {
      const auto block = static_cast<std::uint32_t>(std::lround(geo.front()));
      if (block < 2 || block > kDflyBlockMax) {
        std::fprintf(stderr, "[dfly] unsupported block size %u\n", block);
        return;
      }
      dfly_block_ = block;
    }
    geo.clear();
    if (st.Read(top + "target_layers", {dfly_layers}, &geo, nullptr) &&
        geo.size() == dfly_layers) {
      dfly_taps_.clear();
      for (const float value : geo)
        dfly_taps_.push_back(static_cast<std::uint32_t>(std::lround(value)));
    }
    // DFly2.1 starts draft step k from anchor slot k-1; legacy DFly2 uses
    // slots 1..block-1. An explicit geometry tensor wins; a file carrying
    // logit_correction without one is DFly2.1.
    dfly_sample_from_anchor_ = false;
    geo.clear();
    if (st.Read(top + "sample_from_anchor", {1}, &geo, nullptr) &&
        geo.size() == 1) {
      dfly_sample_from_anchor_ = std::lround(geo.front()) != 0;
    } else if (has_lc) {
      dfly_sample_from_anchor_ = true;
    }
    geo.clear();
    const bool has_attn_causal =
        st.Read(top + "attn_causal", {1}, &geo, nullptr) && geo.size() == 1;
    if (has_attn_causal) {
      dfly_attn_causal_ = std::lround(geo.front()) != 0;
    }
    // Test knob: run a drafter outside its trained block. Slots past the
    // trained block are out of distribution, so this exists to measure what
    // they are worth, never to serve.
    if (std::FILE* f = std::fopen("/tmp/hy4-dfly-block", "r")) {
      unsigned value = 0;
      if (std::fscanf(f, "%u", &value) == 1 && value >= 2 &&
          value <= kDflyBlockMax)
        dfly_block_ = value;
      std::fclose(f);
    }
    if (dfly_taps_.size() != dfly_layers) {
      std::fprintf(stderr, "[dfly] %u draft layers need %u target layers\n",
                   dfly_layers, dfly_layers);
      return;
    }
    for (const std::uint32_t tl : dfly_taps_) {
      if (tl >= layers_.size() || layers_[tl].is_swa ||
          !layers_[tl].owns_indexer) {
        std::fprintf(stderr,
                     "[dfly] target layer %u is not a sparse indexer layer\n",
                     tl);
        return;
      }
    }
    {
      std::vector<std::uint64_t> dims;
      if (st.Shape(top + "0.mlp.gate_proj.weight", &dims) && dims.size() == 2 &&
          dims[0] >= 1 && dims[0] <= (std::uint64_t{1} << 16))
        dfly_inter_ = static_cast<std::uint32_t>(dims[0]);
    }
    const bool moe = st.Has(top + "0.mlp.experts.gate_up_proj");
    dfly_layers_.resize(dfly_layers);
    for (std::uint32_t i = 0; i < dfly_layers; ++i) {
      DflyLayer& l = dfly_layers_[i];
      const std::string p = top + std::to_string(i) + ".";
      const std::string a = p + "self_attn.";
      vector(p + "input_layernorm.weight", kHidden, &l.attn_norm);
      matrix(a + "q_a_proj.weight", kQLora, kHidden, &l.q_a);
      vector(a + "q_a_layernorm.weight", kQLora, &l.q_a_norm);
      matrix(a + "q_b_proj.weight", kHeads * kHeadK, kQLora, &l.q_b);
      matrix(a + "kv_a_proj_with_mqa.weight", kLatent, kHidden, &l.kv_a);
      vector(a + "kv_a_layernorm.weight", kKvLora, &l.kv_a_norm);
      matrix(a + "linear_gate.weight", kHeads * kHeadV, kHidden, &l.gate);
      matrix(a + "o_proj.weight", kHidden, kHeads * kHeadV, &l.o);
      if (world_ == 2 && (kHeads % 2 == 0)) {
        const std::uint64_t half_cols = (kHeads / 2) * kHeadV;
        const std::uint64_t col0 = static_cast<std::uint64_t>(rank_) * half_cols;
        std::vector<float> slice(kHidden * half_cols);
        for (std::uint64_t r = 0; r < kHidden; ++r) {
          std::memcpy(slice.data() + r * half_cols,
                      host.data() + r * (kHeads * kHeadV) + col0,
                      half_cols * sizeof(float));
        }
        l.o_tp = UploadDfly(slice, kHidden, half_cols, true, "dfly o_tp");
      }
      vector(a + "post_proj_norm.weight", kHidden, &l.post_proj_norm);
      vector(a + "learnable_sink_param", kHeads, &l.sinks);
      vector(p + "post_attention_layernorm.weight", kHidden, &l.ffn_norm);
      if (moe) {
        std::vector<std::uint64_t> dims;
        if (!st.Shape(p + "mlp.gate.weight", &dims) || dims.size() != 2)
          throw std::runtime_error("dfly: moe router shape");
        l.moe = true;
        l.moe_experts = static_cast<std::uint32_t>(dims[0]);
        // The published drafter routes to three experts with the target's
        // sigmoid router and scales the renormalized weights by 3.998.
        l.moe_used = 3;
        l.moe_scale = 3.998F;
        if (!st.Shape(p + "mlp.routed_expert_down_proj.weight", &dims) ||
            dims.size() != 2)
          throw std::runtime_error("dfly: moe latent shape");
        l.moe_latent = static_cast<std::uint32_t>(dims[0]);
        if (!st.Shape(p + "mlp.shared_experts.gate_proj.weight", &dims) ||
            dims.size() != 2)
          throw std::runtime_error("dfly: moe shared shape");
        l.moe_ff = static_cast<std::uint32_t>(dims[0]);
        {
          std::vector<float> router;
          if (!st.Read(p + "mlp.gate.weight", {l.moe_experts, kHidden},
                       &router, &error))
            throw std::runtime_error("dfly: " + error);
          l.moe_router = UploadDfly(router, l.moe_experts, kHidden, false,
                                    "dfly moe router");
        }
        vector(p + "mlp.expert_bias", l.moe_experts, &l.moe_bias);
        matrix(p + "mlp.routed_expert_down_proj.weight", l.moe_latent, kHidden,
               &l.moe_routed_down);
        matrix(p + "mlp.routed_expert_up_proj.weight", kHidden, l.moe_latent,
               &l.moe_routed_up);
        matrix(p + "mlp.shared_experts.gate_proj.weight", l.moe_ff, kHidden,
               &l.moe_shared_gate);
        matrix(p + "mlp.shared_experts.up_proj.weight", l.moe_ff, kHidden,
               &l.moe_shared_up);
        matrix(p + "mlp.shared_experts.down_proj.weight", kHidden, l.moe_ff,
               &l.moe_shared_down);
        vector(p + "mlp.combine_output_norm.weight", kHidden,
               &l.moe_combine_norm);
        l.moe_gate_up =
            UploadDflyExperts(st, p + "mlp.experts.gate_up_proj",
                              l.moe_experts, 2 * l.moe_ff, l.moe_latent,
                              "dfly moe gate_up");
        l.moe_down = UploadDflyExperts(st, p + "mlp.experts.down_proj",
                                       l.moe_experts, l.moe_latent, l.moe_ff,
                                       "dfly moe down");
      } else {
        matrix(p + "mlp.gate_proj.weight", dfly_inter_, kHidden, &l.ffn_gate);
        matrix(p + "mlp.up_proj.weight", dfly_inter_, kHidden, &l.ffn_up);
        matrix(p + "mlp.down_proj.weight", kHidden, dfly_inter_, &l.ffn_down);
        if (world_ == 2 && (dfly_inter_ % 2 == 0) &&
            ((dfly_inter_ / 2) % 256 == 0)) {
          const std::uint64_t half_inter = dfly_inter_ / 2;
          const std::uint64_t col0 =
              static_cast<std::uint64_t>(rank_) * half_inter;
          std::vector<float> slice(kHidden * half_inter);
          for (std::uint64_t r = 0; r < kHidden; ++r) {
            std::memcpy(slice.data() + r * half_inter,
                        host.data() + r * dfly_inter_ + col0,
                        half_inter * sizeof(float));
          }
          l.ffn_down_tp =
              UploadDfly(slice, kHidden, half_inter, true, "dfly ffn_down_tp");
        }
      }
      if (!l.moe && Step30DflyQ4KOptIn()) {
        // Step 30 Track 1B (opt-in via HY4_DFLY_Q4K=1): Q4_K mirrors of the
        // five dense backbone matrices (plus the two TP2-sliced copies).
        // Default OFF by Step 30 Honesty Gate (clean ABBA showed -1.7% story /
        // -3.1% conc-12 vs Q8_0 due to draft acceptance loss + 434.5 MiB/rank).
        l.gate_q4k = MakeQ4KFromQ8Mirror(l.gate, "dfly gate q4k");
        l.o_q4k = MakeQ4KFromQ8Mirror(l.o, "dfly o q4k");
        l.o_tp_q4k = MakeQ4KFromQ8Mirror(l.o_tp, "dfly o_tp q4k");
        l.ffn_gate_q4k =
            MakeQ4KFromQ8Mirror(l.ffn_gate, "dfly ffn_gate q4k");
        l.ffn_up_q4k = MakeQ4KFromQ8Mirror(l.ffn_up, "dfly ffn_up q4k");
        l.ffn_down_q4k =
            MakeQ4KFromQ8Mirror(l.ffn_down, "dfly ffn_down q4k");
        l.ffn_down_tp_q4k =
            MakeQ4KFromQ8Mirror(l.ffn_down_tp, "dfly ffn_down_tp q4k");
        const auto q4k_mib = [](const DeviceTensor& t) -> double {
          if (t.empty() || t.cols == 0u) return 0.0;
          return static_cast<double>(RowBytes(t.type, t.cols)) * t.rows *
                 t.experts / (1024.0 * 1024.0);
        };
        dfly_backbone_q4k_mib_ += q4k_mib(l.gate_q4k) + q4k_mib(l.o_q4k) +
                                 q4k_mib(l.o_tp_q4k) +
                                 q4k_mib(l.ffn_gate_q4k) +
                                 q4k_mib(l.ffn_up_q4k) +
                                 q4k_mib(l.ffn_down_q4k) +
                                 q4k_mib(l.ffn_down_tp_q4k);
        std::fprintf(stderr,
                     "[dfly] step30 backbone_q4k layer=%u gate=%.1f o=%.1f "
                     "ffn=%.1f/%.1f/%.1f MiB\n",
                     i, q4k_mib(l.gate_q4k), q4k_mib(l.o_q4k),
                     q4k_mib(l.ffn_gate_q4k), q4k_mib(l.ffn_up_q4k),
                     q4k_mib(l.ffn_down_q4k));
      }
      std::vector<float> kv_b;
      if (!st.Read(a + "kv_b_proj.weight",
                   {kHeads * (kNope + kHeadV), kKvLora}, &kv_b, &error)) {
        throw std::runtime_error("dfly: " + error);
      }
      host.assign(static_cast<std::size_t>(kHeads) * kKvLora * kNope, 0.0F);
      for (std::uint32_t h = 0; h < kHeads; ++h) {
        for (std::uint32_t r = 0; r < kNope; ++r) {
          const float* row =
              kv_b.data() +
              (static_cast<std::size_t>(h) * (kNope + kHeadV) + r) * kKvLora;
          for (std::uint32_t m = 0; m < kKvLora; ++m) {
            host[(static_cast<std::size_t>(h) * kKvLora + m) * kNope + r] =
                row[m];
          }
        }
      }
      l.wk_b = UploadDfly(host, kHeads * kKvLora, kNope, true, "dfly wk_b");
      host.assign(static_cast<std::size_t>(kHeads) * kHeadV * kKvLora, 0.0F);
      for (std::uint32_t h = 0; h < kHeads; ++h) {
        std::memcpy(
            host.data() + static_cast<std::size_t>(h) * kHeadV * kKvLora,
            kv_b.data() +
                (static_cast<std::size_t>(h) * (kNope + kHeadV) + kNope) *
                    kKvLora,
            static_cast<std::size_t>(kHeadV) * kKvLora * sizeof(float));
      }
      l.wv_b = UploadDfly(host, kHeads * kHeadV, kKvLora, true, "dfly wv_b");
    }
    vector(top + "mtp_fusion.enorm.weight", kHidden, &dfly_fuse_enorm_);
    vector(top + "mtp_fusion.hnorm.weight", kHidden, &dfly_fuse_hnorm_);
    matrix(top + "mtp_fusion.eh_proj.weight", kHidden, 2 * kHidden,
           &dfly_fuse_eh_);
    vector(top + "mtp_fusion.gate", kHidden, &dfly_fuse_gate_);
    dfly_fuse012_ = st.Has(top + "mtp_fusion.gate1") &&
                    st.Has(top + "mtp_fusion.gate2");
    if (dfly_fuse012_) {
      vector(top + "mtp_fusion.gate1", kHidden, &dfly_fuse_gate1_);
      vector(top + "mtp_fusion.gate2", kHidden, &dfly_fuse_gate2_);
    }
    if (!has_attn_causal) {
      dfly_attn_causal_ =
          has_lc || dfly_sample_from_anchor_ || dfly_fuse012_;
    }
    if (has_lc) {
      // DFly2.1 replaces hidden_correction with a low-rank logit correction.
      dfly_logit_corr_ = true;
      vector(top + "logit_correction.hidden_norm.weight", kHidden,
             &dfly_corr_hnorm_);
      vector(top + "logit_correction.embed_norm.weight", kHidden,
             &dfly_corr_enorm_);
      matrix(top + "logit_correction.gate_proj.weight", kHidden, 2 * kHidden,
             &dfly_corr_gate_);
      matrix(top + "logit_correction.up_proj.weight", kHidden, 2 * kHidden,
             &dfly_corr_up_);
      dfly_corr_gate_q4k_ =
          MakeQ4KFromQ8Mirror(dfly_corr_gate_, "dfly lc gate q4k");
      dfly_corr_up_q4k_ =
          MakeQ4KFromQ8Mirror(dfly_corr_up_, "dfly lc up q4k");
      dfly_lc_rank_ = 128u;
      std::vector<std::uint64_t> lc_dims;
      if (!st.Shape(top + "logit_correction.down_proj.weight", &lc_dims) ||
          lc_dims.size() != 2 || lc_dims[0] != dfly_lc_rank_ ||
          lc_dims[1] != kHidden) {
        throw std::runtime_error("dfly: logit_correction.down_proj shape");
      }
      if (!st.Read(top + "logit_correction.down_proj.weight",
                   {dfly_lc_rank_, kHidden}, &host, &error)) {
        throw std::runtime_error("dfly: " + error);
      }
      dfly_lc_down_ = UploadDfly(host, dfly_lc_rank_, kHidden, true,
                                 "dfly lc down");
      if (!st.Shape(top + "logit_correction.out_proj.weight", &lc_dims) ||
          lc_dims.size() != 2 || lc_dims[0] != config_.vocab_size ||
          lc_dims[1] != dfly_lc_rank_) {
        throw std::runtime_error("dfly: logit_correction.out_proj shape");
      }
      std::vector<std::uint16_t> bf16;
      if (!st.ReadBf16Raw(top + "logit_correction.out_proj.weight",
                          {config_.vocab_size, dfly_lc_rank_}, &bf16,
                          &error)) {
        throw std::runtime_error("dfly: " + error);
      }
      dfly_lc_out_proj_ = UploadDflyBf16(
          bf16, config_.vocab_size, dfly_lc_rank_, "dfly lc out_proj");
      dfly_lc_out_proj_q8_ =
          MakeQ8Mirror(dfly_lc_out_proj_, "dfly lc out_proj q8");
      if (!st.Shape(top + "logit_correction.slot_scale", &lc_dims) ||
          lc_dims.size() != 1 || lc_dims[0] < 1 ||
          lc_dims[0] > kDflyBlockMax) {
        throw std::runtime_error("dfly: logit_correction.slot_scale shape");
      }
      const std::uint64_t n_slots = lc_dims[0];
      if (!st.Read(top + "logit_correction.slot_scale", {n_slots}, &host,
                   &error)) {
        throw std::runtime_error("dfly: " + error);
      }
      dfly_lc_slot_scale_.assign(host.data(), host.data() + n_slots);
      dfly_lc_num_slots_ = static_cast<std::uint32_t>(n_slots);
      dfly_lc_low_ = NewDevice<float>(
          static_cast<std::size_t>(kDflyMaxSessions) * dfly_lc_rank_);
      dfly_lc_base_logits_ = NewDevice<float>(
          static_cast<std::size_t>(kDflyBatchRows) * config_.vocab_size);
    } else {
      dfly_logit_corr_ = false;
      vector(top + "hidden_correction.hidden_norm.weight", kHidden,
             &dfly_corr_hnorm_);
      vector(top + "hidden_correction.embed_norm.weight", kHidden,
             &dfly_corr_enorm_);
      matrix(top + "hidden_correction.gate_proj.weight", kHidden,
             2 * kHidden, &dfly_corr_gate_);
      matrix(top + "hidden_correction.up_proj.weight", kHidden, 2 * kHidden,
             &dfly_corr_up_);
      matrix(top + "hidden_correction.down_proj.weight", kHidden, kHidden,
             &dfly_corr_down_);
      dfly_corr_gate_q4k_ =
          MakeQ4KFromQ8Mirror(dfly_corr_gate_, "dfly corr gate q4k");
      dfly_corr_up_q4k_ =
          MakeQ4KFromQ8Mirror(dfly_corr_up_, "dfly corr up q4k");
      dfly_corr_down_q4k_ =
          MakeQ4KFromQ8Mirror(dfly_corr_down_, "dfly corr down q4k");
      if (st.Has(top + "hidden_correction.attention.q_in.weight")) {
        dfly_corr_attn_ = true;
        matrix(top + "hidden_correction.attention.q_in.weight", kQLora,
               2 * kHidden, &dfly_corr_q_in_);
        vector(top + "hidden_correction.attention.q_a_layernorm.weight", kQLora,
               &dfly_corr_q_norm_);
        matrix(top + "hidden_correction.attention.q_b_proj.weight",
               kHeads * kHeadK, kQLora, &dfly_corr_q_b_);
        matrix(top + "hidden_correction.attention.kv_in.weight", kLatent,
               2 * kHidden, &dfly_corr_kv_in_);
        vector(top + "hidden_correction.attention.kv_a_layernorm.weight", kKvLora,
               &dfly_corr_kv_norm_);
        matrix(top + "hidden_correction.attention.kv_b_proj.weight",
               kHeads * (kNope + kHeadV), kKvLora, &dfly_corr_kv_b_);
        matrix(top + "hidden_correction.attention.o_proj.weight", kHidden,
               kHeads * kHeadV, &dfly_corr_o_);
        {
          std::vector<float> kv_b;
          if (!st.Read(top + "hidden_correction.attention.kv_b_proj.weight",
                       {kHeads * (kNope + kHeadV), kKvLora}, &kv_b, &error))
            throw std::runtime_error("dfly: " + error);
          std::vector<float> wk(static_cast<std::size_t>(kHeads) * kKvLora * kNope);
          for (std::uint32_t h = 0; h < kHeads; ++h)
            for (std::uint32_t r = 0; r < kNope; ++r) {
              const float* row =
                  kv_b.data() +
                  (static_cast<std::size_t>(h) * (kNope + kHeadV) + r) * kKvLora;
              for (std::uint32_t m = 0; m < kKvLora; ++m)
                wk[(static_cast<std::size_t>(h) * kKvLora + m) * kNope + r] =
                    row[m];
            }
          dfly_corr_wk_b_ = UploadDfly(wk, kHeads * kKvLora, kNope, true,
                                       "dfly corr wk_b");
          std::vector<float> wv(static_cast<std::size_t>(kHeads) * kHeadV * kKvLora);
          for (std::uint32_t h = 0; h < kHeads; ++h)
            std::memcpy(
                wv.data() + static_cast<std::size_t>(h) * kHeadV * kKvLora,
                kv_b.data() +
                    (static_cast<std::size_t>(h) * (kNope + kHeadV) + kNope) *
                        kKvLora,
                static_cast<std::size_t>(kHeadV) * kKvLora * sizeof(float));
          dfly_corr_wv_b_ = UploadDfly(wv, kHeads * kHeadV, kKvLora, true,
                                       "dfly corr wv_b");
        }
        {
          // F32 on the host side: the gate is read back per slot.
          std::vector<float> table;
          if (!st.Read(top + "hidden_correction.attention.block_gate.weight",
                       {kHeads, 2 * kHidden}, &table, &error))
            throw std::runtime_error("dfly: " + error);
          dfly_corr_block_gate_ = UploadDfly(table, kHeads, 2 * kHidden, false,
                                             "dfly corr block gate");
        }
        {  // F32 tables: 32 heads x 16 slots, plus the per-head sink.
          std::vector<float> table;
          if (!st.Read(top + "hidden_correction.attention.block_gate_bias",
                       {kHeads, 16}, &table, &error))
            throw std::runtime_error("dfly: " + error);
          dfly_corr_block_gate_bias_ =
              UploadDfly(table, kHeads * 16, 1, false, "dfly corr block gate bias");
          if (!st.Read(top + "hidden_correction.attention.block_rel_bias",
                       {kHeads, 16}, &table, &error))
            throw std::runtime_error("dfly: " + error);
          dfly_corr_block_rel_bias_ =
              UploadDfly(table, kHeads * 16, 1, false, "dfly corr block rel bias");
          if (!st.Read(top + "hidden_correction.attention.block_sink", {kHeads},
                       &table, &error))
            throw std::runtime_error("dfly: " + error);
          dfly_corr_block_sink_ =
              UploadDfly(table, kHeads, 1, false, "dfly corr block sink");
        }
      }
    }
    vector(top + "final_norm.weight", kHidden, &dfly_final_norm_);
    // The confidence head is what the early-stop gate reads. A drafter
    // without one (the published DFly2-B6) drafts its whole block; the gate is
    // skipped rather than silencing every draft.
    dfly_conf_enabled_ = false;
    dfly_conf_with_lc_ = false;
    if (st.Has(top + "confidence_head.proj.weight")) {
      std::vector<std::uint64_t> conf_dims;
      if (!st.Shape(top + "confidence_head.proj.weight", &conf_dims) ||
          conf_dims.size() != 2 || conf_dims[0] != 1) {
        throw std::runtime_error("dfly: confidence_head.proj shape");
      }
      if (conf_dims[1] == kHidden) {
        if (!st.Read(top + "confidence_head.proj.weight", {1, kHidden},
                     &host, &error)) {
          throw std::runtime_error("dfly: " + error);
        }
        dfly_conf_w_ =
            UploadDfly(host, 1, kHidden, false, "dfly confidence weight");
      } else if (dfly_logit_corr_ &&
                 conf_dims[1] == kHidden + dfly_lc_rank_) {
        if (!st.Read(top + "confidence_head.proj.weight",
                     {1, kHidden + dfly_lc_rank_}, &host, &error)) {
          throw std::runtime_error("dfly: " + error);
        }
        dfly_conf_w_ = UploadDfly(host, 1, kHidden + dfly_lc_rank_, false,
                                  "dfly confidence weight lc");
        dfly_conf_with_lc_ = true;
      } else {
        throw std::runtime_error("dfly: confidence_head.proj shape");
      }
      if (!st.Read(top + "confidence_head.proj.bias", {1}, &host, &error)) {
        throw std::runtime_error("dfly: " + error);
      }
      dfly_conf_b_ = host[0];
      dfly_conf_enabled_ = true;
    }
    dfly_x_ = NewDevice<float>(kDflyBatchRows * kHidden);
    dfly_xn_ = NewDevice<float>(kDflyBatchRows * kHidden);
    dfly_y_ = NewDevice<float>(kDflyBatchRows * kHidden);
    dfly_qr_ = NewDevice<float>(kDflyBatchRows * kQLora);
    dfly_q_ = NewDevice<float>(kDflyBatchRows * kHeads * kHeadK);
    dfly_q_nope_ = NewDevice<float>(kDflyBatchRows * kHeads * kNope);
    dfly_q_pe_ = NewDevice<float>(kDflyBatchRows * kHeads * kRope);
    dfly_kva_ = NewDevice<float>(kDflyBatchRows * kLatent);
    dfly_qfull_ = NewDevice<float>(kDflyBatchRows * kHeads * kLatent);
    dfly_att_ = NewDevice<float>(kDflyBatchRows * kHeads * kKvLora);
    dfly_attv_ = NewDevice<float>(kDflyBatchRows * kHeads * kHeadV);
    dfly_gate_ = NewDevice<float>(kDflyBatchRows * kHeads * kHeadV);
    dfly_ffa_ = NewDevice<float>(kDflyBatchRows * dfly_inter_);
    dfly_ffb_ = NewDevice<float>(kDflyBatchRows * dfly_inter_);
    dfly_ffc_ = NewDevice<float>(kDflyBatchRows * dfly_inter_);
    dfly_hs_ = NewDevice<float>(kHidden);
    dfly_hk_ = NewDevice<float>(kHidden);
    dfly_cat_ = NewDevice<float>(2 * kHidden);
    dfly_f_ = NewDevice<float>(kHidden);
    dfly_conf_ = NewDevice<float>(1);
    dfly_logits_ = NewDevice<float>(config_.vocab_size);
    dfly_argmax_ = NewDevice<std::int32_t>(1);
    dfly_tokens_ = NewDevice<std::int32_t>(kDflyBatchRows);
    dfly_slot_out_ = NewDevice<float>(2 * kDflyBlockMax);
    dfly_f_batch_ = NewDevice<float>(kDflyMaxSessions * kHidden);
    dfly_hs_batch_ = NewDevice<float>(kDflyMaxSessions * kHidden);
    dfly_prev_embed_ = NewDevice<float>(kDflyMaxSessions * kHidden);
    dfly_cat_batch_ = NewDevice<float>(kDflyMaxSessions * 2 * kHidden);
    dfly_hk_batch_ = NewDevice<float>(kDflyMaxSessions * kHidden);
    dfly_conf_batch_ = NewDevice<float>(std::max<std::size_t>(kDflyMaxSessions, 8));
    dfly_logits_batch_ =
        NewDevice<float>(static_cast<std::size_t>(kDflyMaxSessions) *
                         config_.vocab_size);
    dfly_argmax_batch_ =
        NewDevice<std::int32_t>(kDflyMaxSessions);
    dfly_prev_tokens_ =
        NewDevice<std::int32_t>(kDflyMaxSessions);
    dfly_q_abs_f16_ = NewDevice<__half>(kDflyBatchRows * kHeads * kLatent);
    dfly_block_kv_f16_ = NewDevice<__half>(kDflyBatchRows * kLatent);
    dfly_rope_pos_ = NewDevice<std::uint32_t>(kDflyBatchRows);
    dfly_keys_ = NewDevice<__half>((kDflyMaxKeys + kDflyBlockMax) * kLatent);
    dfly_cells_ = NewDevice<std::int32_t>(
        kDflyBlockMax * (kDflyMaxKeys + kDflyBlockMax));
    dfly_scores_ = NewDevice<float>(
        static_cast<std::size_t>(kDflyBlockMax) * kHeads *
        (kDflyMaxKeys + kDflyBlockMax));
    if (moe) {
      const auto& d0 = dfly_layers_.front();
      const std::size_t rows = kDflyBatchRows;
      dfly_moe_logits_ = NewDevice<float>(rows * d0.moe_experts);
      dfly_moe_routed_ = NewDevice<float>(rows * d0.moe_latent);
      dfly_moe_gate_ = NewDevice<float>(rows * d0.moe_used * d0.moe_ff);
      dfly_moe_up_ = NewDevice<float>(rows * d0.moe_used * d0.moe_ff);
      dfly_moe_mid_ = NewDevice<float>(rows * d0.moe_used * d0.moe_ff);
      dfly_moe_down_ = NewDevice<float>(rows * d0.moe_used * d0.moe_latent);
      dfly_moe_wts_ = NewDevice<float>(rows * d0.moe_used);
      dfly_moe_sum_ = NewDevice<float>(rows * d0.moe_latent);
      dfly_moe_routed_up_ = NewDevice<float>(rows * kHidden);
      dfly_moe_shared_gate_ = NewDevice<float>(rows * d0.moe_ff);
      dfly_moe_shared_up_ = NewDevice<float>(rows * d0.moe_ff);
      dfly_moe_shared_mid_ = NewDevice<float>(rows * d0.moe_ff);
      dfly_moe_shared_out_ = NewDevice<float>(rows * kHidden);
      dfly_moe_gather_ = NewDevice<float>(rows * 3 * 2048);
      dfly_moe_gate2_ = NewDevice<float>(rows * 3 * 2048);
      dfly_moe_up2_ = NewDevice<float>(rows * 3 * 2048);
      dfly_moe_src_ = NewDevice<std::uint32_t>(rows * 3);
      dfly_moe_expert_ = NewDevice<std::int32_t>(rows * 3);
      dfly_corr_in_ = NewDevice<float>(
          static_cast<std::size_t>(kDflyMaxSessions) * kDflyBlockMax * 2 *
          kHidden);
      dfly_corr_blk_ = NewDevice<float>(kDflyBlockMax * kLatent);
      dfly_corr_block_out_ = NewDevice<float>(32 * 512);
      dfly_corr_keys_batch_ = NewDevice<float>(
          static_cast<std::size_t>(kDflyMaxSessions) * kDflyBlockMax *
          kLatent);
      dfly_corr_block_in_batch_ = NewDevice<float>(
          static_cast<std::size_t>(kDflyMaxSessions) * kDflyBlockMax * 2 *
          kHidden);
    }
    // Numerical self-test for the MoE draft layer: a fixed input row through
    // DflyMoeRows, dumped for comparison against the reference implementation.
    if (moe && std::filesystem::exists("/tmp/hy4-dfly-moe-selftest")) {
      std::vector<float> in(kHidden), out(kHidden);
      std::uint32_t seed = 12345;
      for (auto& v : in) {
        seed = seed * 1664525u + 1013904223u;
        v = static_cast<float>(static_cast<std::int32_t>(seed)) / 2147483648.0F;
      }
      DflyMoeRows(dfly_layers_.front(), in.data(), out.data(), 1);
      if (std::FILE* f = std::fopen("/tmp/hy4-moe-selftest.bin", "wb")) {
        std::fwrite(in.data(), sizeof(float), in.size(), f);
        std::fwrite(out.data(), sizeof(float), out.size(), f);
        std::fclose(f);
      }
      std::fprintf(stderr, "[dfly] moe selftest in=%.4f out=%.4f\n", in[0],
                   out[0]);
    }
    dfly_loaded_ = true;
    std::fprintf(stderr, "[dfly] loaded DFly2 drafter: %s (%u layers, block %u%s)\n",
                 path.c_str(), DflyLayerCount(), dfly_block_,
                 moe ? ", moe" : "");
    if (dfly_logit_corr_ || dfly_fuse012_ || dfly_sample_from_anchor_ ||
        dfly_attn_causal_ || dfly_conf_with_lc_) {
      std::fprintf(stderr,
                   "[dfly] DFly2.1 fuse012=%d sample_from_anchor=%d causal=%d "
                   "lc_rank=%u lc_slots=%u conf_dim=%u lc_q8=%d\n",
                   dfly_fuse012_ ? 1 : 0,
                   dfly_sample_from_anchor_ ? 1 : 0,
                   dfly_attn_causal_ ? 1 : 0, dfly_lc_rank_,
                   dfly_lc_num_slots_,
                   dfly_conf_w_.empty() ? 0u : dfly_conf_w_.cols,
                   Step38Dfly21LcQ8Enabled() && !dfly_lc_out_proj_q8_.empty()
                       ? 1
                       : 0);
    }
    if (dfly_backbone_q4k_mib_ > 0.0) {
      std::fprintf(stderr,
                   "[dfly] step30 backbone_q4k=%.1f MiB/rank "
                   "(Q8_0 originals resident; /tmp/hy4-no-step30-dfly-q4k "
                   "reverts live)\n",
                   dfly_backbone_q4k_mib_);
    }
  }

int Hy4Engine::Impl::DflyTapSlot(std::uint32_t il) const {
    static constexpr std::uint32_t kTargets[] = {25, 29, 33, 37, 41};
    if (!dfly_loaded_) return -1;
    for (std::uint32_t i = 0; i < DflyLayerCount(); ++i) {
      if (kTargets[i] == il) return static_cast<int>(i);
    }
    return -1;
  }

void Hy4Engine::Impl::CaptureDflySelection(State& state, std::uint32_t il,
                            const std::int32_t* cells, bool has_sel) {
    const int slot = DflyTapSlot(il);
    if (slot < 0 || state.dfly_taps.empty()) return;
    state.dfly_tap_rows = 1;
    state.dfly_tap_base = 0;
    state.dfly_tap_row = 0;
    state.dfly_tap_has_sel[static_cast<std::size_t>(slot) *
                               kHy4DflyTapRows] = has_sel ? 1 : 0;
    if (has_sel) {
      Check(hipMemcpyAsync(
                state.dfly_taps[slot], cells,
                static_cast<std::size_t>(state.dfly_tap_stride) *
                    sizeof(std::int32_t),
                hipMemcpyDeviceToDevice, nullptr),
            "dfly tap store");
    }
  }

void Hy4Engine::Impl::CaptureDflySelectionRow(State& state, std::uint32_t il,
                               const std::int32_t* cells, bool has_sel,
                               std::uint32_t row) {
    const int slot = DflyTapSlot(il);
    if (slot < 0 || state.dfly_taps.empty() ||
        row >= kHy4DflyTapRows) {
      return;
    }
    state.dfly_tap_has_sel[static_cast<std::size_t>(slot) *
                               kHy4DflyTapRows + row] =
        has_sel ? 1 : 0;
    if (has_sel) {
      Check(hipMemcpyAsync(
                state.dfly_taps[slot] +
                    static_cast<std::size_t>(row) * state.dfly_tap_stride,
                cells,
                static_cast<std::size_t>(state.dfly_tap_stride) *
                    sizeof(std::int32_t),
                hipMemcpyDeviceToDevice, nullptr),
            "dfly row tap store");
    }
  }

void Hy4Engine::Impl::CaptureDflySelectionRun(State& state, std::uint32_t il,
                               const std::int32_t* cells,
                               std::uint32_t cell_stride,
                               std::uint32_t first_row,
                               std::uint32_t count) {
    const int slot = DflyTapSlot(il);
    if (slot < 0 || state.dfly_taps.empty() || count == 0 ||
        first_row >= kHy4DflyTapRows) {
      return;
    }
    const std::uint32_t n = std::min(count, kHy4DflyTapRows - first_row);
    for (std::uint32_t i = 0; i < n; ++i) {
      state.dfly_tap_has_sel[static_cast<std::size_t>(slot) *
                                 kHy4DflyTapRows +
                             first_row + i] = 1;
    }
    if (!NoStep9() && !NoStep9Idx() && cell_stride == state.dfly_tap_stride) {
      Check(hipMemcpyAsync(
                state.dfly_taps[slot] +
                    static_cast<std::size_t>(first_row) *
                        state.dfly_tap_stride,
                cells,
                static_cast<std::size_t>(n) * state.dfly_tap_stride *
                    sizeof(std::int32_t),
                hipMemcpyDeviceToDevice, nullptr),
            "dfly run tap store");
    } else {
      for (std::uint32_t i = 0; i < n; ++i) {
        Check(hipMemcpyAsync(
                  state.dfly_taps[slot] +
                      static_cast<std::size_t>(first_row + i) *
                          state.dfly_tap_stride,
                  cells + static_cast<std::size_t>(i) * cell_stride,
                  static_cast<std::size_t>(state.dfly_tap_stride) *
                      sizeof(std::int32_t),
                  hipMemcpyDeviceToDevice, nullptr),
              "dfly row tap store");
      }
    }
  }

void Hy4Engine::Impl::CaptureDflyBatchSelections(State& state, std::uint32_t il,
                                  std::uint32_t T, std::uint32_t fast,
                                  const std::int32_t* cells,
                                  std::uint32_t cell_stride,
                                  bool indexed_by_t) {
    const int slot = DflyTapSlot(il);
    if (slot < 0 || state.dfly_taps.empty() || cells == nullptr ||
        fast >= T) {
      return;
    }
    const std::uint32_t rows = std::min<std::uint32_t>(T, kHy4DflyTapRows);
    const std::uint32_t first = T - rows;
    for (std::uint32_t t = first; t < T; ++t) {
      const std::uint32_t local = t - first;
      const bool has_sel = t >= fast;
      state.dfly_tap_has_sel[static_cast<std::size_t>(slot) *
                                 kHy4DflyTapRows + local] =
          has_sel ? 1 : 0;
      if (!has_sel) continue;
      const int32_t* src =
          cells + static_cast<std::size_t>(indexed_by_t ? t : (t - fast)) *
                      cell_stride;
      Check(hipMemcpyAsync(
                state.dfly_taps[slot] +
                    static_cast<std::size_t>(local) * state.dfly_tap_stride,
                src,
                static_cast<std::size_t>(state.dfly_tap_stride) *
                    sizeof(std::int32_t),
                hipMemcpyDeviceToDevice, nullptr),
            "dfly batch tap store");
    }
    state.dfly_tap_base = first;
    state.dfly_tap_rows = rows;
    state.dfly_tap_row = rows - 1;
  }

void Hy4Engine::Impl::EnsureBatchDflyPinned() {
    if (dfly_batch_pinned_ != nullptr) return;
    // kDflyBatchPinnedWords floats: the fused head packet
    // (`4*na + conf_len + meta_len`, 109 at na = ns = 12) lands at the front,
    // and the rank-0 meta staging starts at kDflyBatchMetaPinOff (60 control
    // words precede it) and spans `1 + 4*ns` = 49.
    Check(hipHostMalloc(&dfly_batch_pinned_,
                        kDflyBatchPinnedWords * sizeof(float)),
          "alloc dfly batch pinned");
  }

void Hy4Engine::Impl::EnsureDflyH2dScratch() {
    if (dfly_h2d_pinned_ == nullptr) {
      Check(hipHostMalloc(&dfly_h2d_pinned_, sizeof(DflyH2dPinned)),
            "alloc dfly h2d pinned");
    }
    if (dfly_batch_slot_pinned_ == nullptr) {
      Check(hipHostMalloc(&dfly_batch_slot_pinned_,
                          sizeof(DflyBatchSlotPinned), hipHostMallocMapped),
            "alloc dfly batch slot pinned");
      dfly_batch_slot_dev_ = nullptr;
      if (hipHostGetDevicePointer(
              reinterpret_cast<void**>(&dfly_batch_slot_dev_),
              dfly_batch_slot_pinned_, 0) != hipSuccess) {
        dfly_batch_slot_dev_ = nullptr;
        (void)hipGetLastError();
      }
      DestroyDflyGraphs();
    }
    if (dfly_spec_h_ptrs_dev_ == nullptr) {
      Check(hipMalloc(&dfly_spec_h_ptrs_dev_,
                      kDflyMaxSessions * sizeof(const float*)),
            "alloc dfly spec_h ptrs dev");
    }
    if (dfly_slot_h2d_ev_ == nullptr) {
      Check(hipEventCreateWithFlags(&dfly_slot_h2d_ev_, hipEventDisableTiming),
            "create dfly slot h2d ev");
    }
    if (dfly_h2d_ev_ == nullptr) {
      Check(hipEventCreateWithFlags(&dfly_h2d_ev_, hipEventDisableTiming),
            "create dfly h2d ev");
    } else {
      Check(hipEventSynchronize(dfly_h2d_ev_), "sync dfly h2d ev");
    }
  }

void Hy4Engine::Impl::DestroyDflyGraphs() {
    for (auto& entry : dfly_graphs_) {
      if (entry.exec != nullptr) {
        (void)hipGraphExecDestroy(entry.exec);
        entry.exec = nullptr;
      }
    }
    dfly_graphs_.clear();
    if (dfly_graph_stream_ != nullptr) {
      (void)hipStreamDestroy(dfly_graph_stream_);
      dfly_graph_stream_ = nullptr;
    }
  }

void Hy4Engine::Impl::DflyMoeRows(const DflyLayer& l, const float* x, float* out,
                   std::uint32_t n) {
    constexpr std::uint32_t hidden = 3072;
    const std::uint32_t latent = l.moe_latent;
    const std::uint32_t ff = l.moe_ff;
    const std::uint32_t experts = l.moe_experts;
    const std::uint32_t used = l.moe_used;
    if (n == 0 || n > kDflyBatchRows || experts == 0 || used == 0) return;
    DenseMatmulN(l.moe_router, x, dfly_moe_logits_, experts, n, hidden);
    std::vector<float> logits(static_cast<std::size_t>(n) * experts);
    Check(hipMemcpy(logits.data(), dfly_moe_logits_,
                    logits.size() * sizeof(float), hipMemcpyDeviceToHost),
          "dfly moe router");
    std::vector<float> bias(experts);
    Check(hipMemcpy(bias.data(), l.moe_bias.as<float>(),
                    experts * sizeof(float), hipMemcpyDeviceToHost),
          "dfly moe bias");
    std::vector<std::int32_t> sel(static_cast<std::size_t>(n) * used);
    std::vector<float> wts(static_cast<std::size_t>(n) * used);
    std::vector<float> prob(experts);
    std::vector<float> choice(experts);
    for (std::uint32_t r = 0; r < n; ++r) {
      const float* row = logits.data() + static_cast<std::size_t>(r) * experts;
      for (std::uint32_t e = 0; e < experts; ++e) {
        prob[e] = 1.0F / (1.0F + std::exp(-row[e]));
        choice[e] = prob[e] + bias[e];
      }
      float sum = 0.0F;
      for (std::uint32_t u = 0; u < used; ++u) {
        std::uint32_t best = 0;
        for (std::uint32_t e = 1; e < experts; ++e)
          if (choice[e] > choice[best]) best = e;
        sel[static_cast<std::size_t>(r) * used + u] =
            static_cast<std::int32_t>(best);
        wts[static_cast<std::size_t>(r) * used + u] = prob[best];
        sum += prob[best];
        choice[best] = -std::numeric_limits<float>::infinity();
      }
      const float denom = std::max(sum, 6.103515625e-5F);
      for (std::uint32_t u = 0; u < used; ++u)
        wts[static_cast<std::size_t>(r) * used + u] =
            wts[static_cast<std::size_t>(r) * used + u] / denom * l.moe_scale;
    }
    Check(hipMemcpy(dfly_moe_wts_, wts.data(), wts.size() * sizeof(float),
                    hipMemcpyHostToDevice),
          "dfly moe weights");
    DenseMatmulN(l.moe_routed_down, x, dfly_moe_routed_, latent, n, hidden);
    const auto* gate_up = static_cast<const DflyQ8Block*>(l.moe_gate_up.data);
    const auto* down = static_cast<const DflyQ8Block*>(l.moe_down.data);
    const std::size_t gate_blocks = std::size_t(2 * ff) * latent / 32;
    const std::size_t up_offset = std::size_t(ff) * latent / 32;
    const std::size_t down_blocks = std::size_t(latent) * ff / 32;
    // The fused tensor stores two halves along its output rows; which half is
    // the gate is a property of the checkpoint's export. /tmp/hy4-dfly-moe-up-first
    // reads the up half first, for checkpoints exported the other way round.
    const DflyQ8Block* first = gate_up;
    const DflyQ8Block* second = gate_up + up_offset;
    if (Hy4FileExists("/tmp/hy4-dfly-moe-up-first")) std::swap(first, second);
    // Gather the routed rows and run every assignment in one launch: the
    // per-assignment launches cost more than the math here.
    const std::uint32_t assignments = n * used;
    std::vector<std::uint32_t> src_rows(assignments);
    std::vector<std::int32_t> expert_idx(assignments);
    for (std::uint32_t a = 0; a < assignments; ++a) {
      src_rows[a] = a / used;
      expert_idx[a] = sel[a];
      Check(hipMemcpyAsync(dfly_moe_gather_ + static_cast<std::size_t>(a) * latent,
                           dfly_moe_routed_ +
                               static_cast<std::size_t>(src_rows[a]) * latent,
                           static_cast<std::size_t>(latent) * sizeof(float),
                           hipMemcpyDeviceToDevice, nullptr),
            "dfly moe gather");
    }
    Check(hipMemcpy(dfly_moe_src_, src_rows.data(),
                    assignments * sizeof(std::uint32_t), hipMemcpyHostToDevice),
          "dfly moe src");
    Check(hipMemcpy(dfly_moe_expert_, expert_idx.data(),
                    assignments * sizeof(std::int32_t), hipMemcpyHostToDevice),
          "dfly moe expert");
    if (hy4_moe_grouped_q8_gemv(first, dfly_moe_gather_, dfly_moe_src_,
                                dfly_moe_expert_, dfly_moe_gate2_,
                                assignments, ff, latent, gate_blocks) == 0 ||
        hy4_moe_grouped_q8_gemv(second, dfly_moe_gather_, dfly_moe_src_,
                                dfly_moe_expert_, dfly_moe_up2_, assignments,
                                ff, latent, gate_blocks) == 0)
      throw std::runtime_error("dfly moe gate/up failed");
    CheckKernel(hy4_swiglu_clamp(dfly_moe_gate2_, dfly_moe_up2_,
                                 dfly_moe_mid_,
                                 static_cast<std::uint64_t>(assignments) * ff,
                                 std::numeric_limits<float>::infinity()),
                "dfly moe swiglu");
    CheckKernel(hy4_swiglu_clamp(dfly_moe_gate_, dfly_moe_up_, dfly_moe_mid_,
                                 static_cast<std::uint64_t>(n) * used * ff,
                                 std::numeric_limits<float>::infinity()),
                "dfly moe swiglu");
    if (hy4_moe_grouped_q8_gemv(down, dfly_moe_mid_, dfly_moe_src_,
                                dfly_moe_expert_, dfly_moe_down_, assignments,
                                latent, ff, down_blocks) == 0)
      throw std::runtime_error("dfly moe down failed");
    CheckKernel(hy4_moe_weighted_sum(dfly_moe_down_, dfly_moe_wts_,
                                     dfly_moe_sum_, n, used, latent),
                "dfly moe weighted sum");
    DenseMatmulN(l.moe_routed_up, dfly_moe_sum_, dfly_moe_routed_up_, hidden, n,
                 latent);
    DenseMatmulN(l.moe_shared_gate, x, dfly_moe_shared_gate_, ff, n, hidden);
    DenseMatmulN(l.moe_shared_up, x, dfly_moe_shared_up_, ff, n, hidden);
    CheckKernel(hy4_swiglu_clamp(
                    dfly_moe_shared_gate_, dfly_moe_shared_up_,
                    dfly_moe_shared_mid_, static_cast<std::uint64_t>(n) * ff,
                    std::numeric_limits<float>::infinity()),
                "dfly moe shared swiglu");
    DenseMatmulN(l.moe_shared_down, dfly_moe_shared_mid_,
                 dfly_moe_shared_out_, hidden, n, ff);
    CheckKernel(hy4_add_rows(dfly_moe_routed_up_, dfly_moe_shared_out_,
                             static_cast<std::uint64_t>(n) * hidden),
                "dfly moe shared add");
    CheckKernel(hy4_rms_norm(dfly_moe_routed_up_,
                             l.moe_combine_norm.as<float>(), out, n, hidden,
                             config_.rms_eps),
                "dfly moe combine norm");
  }

void Hy4Engine::Impl::DflyGatherTargetKeys(const void* cache, std::uint32_t layer,
                            const std::int32_t* sel, std::uint32_t n_sel,
                            std::uint32_t key_rows, const char* what) {
    if (LayerUsesQ8Kv(layer)) {
      CheckKernel(hy4_dfly_gather_q8kv_to_half(
                      cache, sel, n_sel, key_rows,
                      static_cast<std::uint32_t>(context_), dfly_keys_),
                  what);
      return;
    }
    if (sel != nullptr) {
      CheckKernel(hy4_dfly_gather_half(cache, sel, n_sel, key_rows,
                                       static_cast<std::uint32_t>(context_),
                                       dfly_keys_),
                  what);
      return;
    }
    Check(hipMemcpy(dfly_keys_, cache,
                    static_cast<std::size_t>(n_sel) * key_rows * sizeof(__half),
                    hipMemcpyDeviceToDevice),
          what);
  }

void Hy4Engine::Impl::DflyCorrRow(const DflyLayer& l, const float* inputs,
                   const float* block_inputs, std::uint32_t pos,
                   std::uint32_t pos0, std::uint32_t block_slots,
                   std::uint32_t n_sel, float base, float* delta) {
    constexpr std::uint32_t hidden = 3072, heads = 32, nope = 192, rot = 64,
                           kv_lora = 512, latent = 576, q_lora = 1024;
    if (n_sel == 0) return;
    const float scale = 1.0F / std::sqrt(static_cast<float>(256));
    const bool cpu_block = Hy4FileExists("/tmp/hy4-dfly-cpu-block");
    DenseMatmulN(dfly_corr_q_in_, inputs, dfly_qr_, q_lora, 1, 2 * hidden);
    CheckKernel(hy4_rms_norm(dfly_qr_, dfly_corr_q_norm_.as<float>(), dfly_qr_,
                             1, q_lora, config_.rms_eps),
                "dfly corr q norm");
    DenseMatmulN(dfly_corr_q_b_, dfly_qr_, dfly_q_, heads * 256, 1, q_lora);
    CheckKernel(hy4_rope_tail_tokens(dfly_q_, 1, heads, 256, rot, pos, base),
                "dfly corr q rope");
    CheckKernel(hy4_split_q(dfly_q_, dfly_q_nope_, dfly_q_pe_, 1, heads, 256,
                            nope, rot),
                "dfly corr split q");
    CheckKernel(hy4_absorb_q(dfly_q_nope_, dfly_q_pe_, dfly_corr_wk_b_.data, 1,
                             heads, nope, kv_lora, rot, dfly_qfull_),
                "dfly corr absorb q");
    CheckKernel(hy4_mla_attention_cells_f16_buf(
                    dfly_qfull_, dfly_keys_, l.sinks.as<float>(), 1, n_sel,
                    dfly_cells_, heads, latent, kv_lora, scale, dfly_att_,
                    dfly_scores_),
                "dfly corr attn");
    {
      std::FILE* f = std::fopen("/tmp/hy4-dfly-dump", "r");
      if (f != nullptr) {
        std::fclose(f);
        DumpBuffer("/tmp/dfly.att_ctx", dfly_att_,
                   static_cast<std::size_t>(heads) * kv_lora);
      }
    }
    if (block_slots > 0 && !cpu_block) {
      // All-GPU block read: kv_in/rms/rope for every slot's own [h;e] row,
      // then one launch computes the sink+rel-bias softmax and the tanh gate
      // and adds the gated block value to the context read in dfly_att_.
      for (std::uint32_t j = 0; j < block_slots; ++j) {
        float* key = dfly_corr_blk_ + static_cast<std::size_t>(j) * latent;
        DenseMatmulN(dfly_corr_kv_in_,
                     block_inputs + static_cast<std::size_t>(j) * 2 * hidden,
                     key, latent, 1, 2 * hidden);
        CheckKernel(hy4_rms_norm(key, dfly_corr_kv_norm_.as<float>(), key, 1,
                                 kv_lora, config_.rms_eps),
                    "dfly corr block kv norm");
        CheckKernel(hy4_rope_tail_tokens(key, 1, 1, latent, rot, pos0 + j,
                                         base),
                    "dfly corr block rope");
      }
      if (hy4_dfly_corr_block(
              dfly_qfull_, dfly_corr_blk_, dfly_att_,
              static_cast<const float*>(dfly_corr_block_sink_.data),
              static_cast<const float*>(dfly_corr_block_rel_bias_.data),
              static_cast<const float*>(dfly_corr_block_gate_.data),
              static_cast<const float*>(dfly_corr_block_gate_bias_.data),
              inputs, block_slots, heads, latent, kv_lora, 2 * hidden,
              scale) == 0) {
        throw std::runtime_error("dfly corr block kernel failed");
      }
    } else if (block_slots > 0) {
      // Gated block read: the slot's own block keys, projected through kv_in
      // from each slot's [h;e], rope'd at its slot position, with their own
      // softmax (sink + relative bias) and a per-head tanh gate.
      std::vector<float> key(static_cast<std::size_t>(block_slots) * latent);
      std::vector<float> qabs(static_cast<std::size_t>(heads) * latent);
      for (std::uint32_t j = 0; j < block_slots; ++j) {
        DenseMatmulN(dfly_corr_kv_in_,
                     block_inputs + static_cast<std::size_t>(j) * 2 * hidden,
                     dfly_corr_blk_, latent, 1, 2 * hidden);
        CheckKernel(hy4_rms_norm(dfly_corr_blk_,
                                 dfly_corr_kv_norm_.as<float>(),
                                 dfly_corr_blk_, 1, kv_lora, config_.rms_eps),
                    "dfly corr block kv norm");
        CheckKernel(hy4_rope_tail_tokens(dfly_corr_blk_, 1, 1, latent, rot,
                                         pos0 + j, base),
                    "dfly corr block rope");
        Check(hipMemcpy(key.data() + static_cast<std::size_t>(j) * latent,
                        dfly_corr_blk_,
                        static_cast<std::size_t>(latent) * sizeof(float),
                        hipMemcpyDeviceToHost),
              "dfly corr block key");
      }
      Check(hipMemcpy(qabs.data(), dfly_qfull_,
                      qabs.size() * sizeof(float), hipMemcpyDeviceToHost),
            "dfly corr block q");
      std::vector<float> sink(heads), gate_bias(heads * 16), rel(heads * 16),
          gate_w(static_cast<std::size_t>(heads) * 2 * hidden);
      Check(hipMemcpy(sink.data(), dfly_corr_block_sink_.data,
                      heads * sizeof(float), hipMemcpyDeviceToHost),
            "dfly corr block sink");
      Check(hipMemcpy(gate_bias.data(), dfly_corr_block_gate_bias_.data,
                      gate_bias.size() * sizeof(float), hipMemcpyDeviceToHost),
            "dfly corr block gate bias");
      Check(hipMemcpy(rel.data(), dfly_corr_block_rel_bias_.data,
                      rel.size() * sizeof(float), hipMemcpyDeviceToHost),
            "dfly corr block rel bias");
      Check(hipMemcpy(gate_w.data(), dfly_corr_block_gate_.data,
                      gate_w.size() * sizeof(float), hipMemcpyDeviceToHost),
            "dfly corr block gate");
      std::vector<float> gate(2 * hidden);
      Check(hipMemcpy(gate.data(), inputs, gate.size() * sizeof(float),
                      hipMemcpyDeviceToHost),
            "dfly corr block inputs");
      std::vector<float> blk(static_cast<std::size_t>(heads) * kv_lora, 0.0F);
      std::vector<float> score(16);
      for (std::uint32_t h = 0; h < heads; ++h) {
        // The sink is a logit of its own; the scores carry the attention's
        // scaling, as the reference's block read computes them.
        const float best = sink[h];
        for (std::uint32_t j = 0; j < block_slots; ++j) {
          const float* k = key.data() + static_cast<std::size_t>(j) * latent;
          const float* qh = qabs.data() + static_cast<std::size_t>(h) * latent;
          float dot = 0.0F;
          for (std::uint32_t d = 0; d < latent; ++d) dot += qh[d] * k[d];
          // Slot distance k - j, as the reference's relative table.
          score[j] = dot * scale + rel[h * 16 + (block_slots - 1 - j)];
        }
        float mx = best;
        for (std::uint32_t j = 0; j < block_slots; ++j)
          mx = std::max(mx, score[j]);
        float sum = std::exp(best - mx);
        for (std::uint32_t j = 0; j < block_slots; ++j) {
          score[j] = std::exp(score[j] - mx);
          sum += score[j];
        }
        for (std::uint32_t j = 0; j < block_slots; ++j) {
          const float w = score[j] / sum;
          const float* k = key.data() + static_cast<std::size_t>(j) * latent;
          for (std::uint32_t d = 0; d < kv_lora; ++d)
            blk[static_cast<std::size_t>(h) * kv_lora + d] += w * k[d];
        }
        float a = 0.0F;
        for (std::uint32_t d = 0; d < gate.size(); ++d)
          a += gate_w[static_cast<std::size_t>(h) * gate.size() + d] * gate[d];
        const float g = std::tanh(a + gate_bias[h * 16 + (block_slots - 1)]);
        for (std::uint32_t d = 0; d < kv_lora; ++d)
          blk[static_cast<std::size_t>(h) * kv_lora + d] *= g;
      }
      Check(hipMemcpy(dfly_corr_block_out_, blk.data(),
                      blk.size() * sizeof(float), hipMemcpyHostToDevice),
            "dfly corr block out");
      CheckKernel(hy4_add_rows(dfly_att_, dfly_corr_block_out_,
                               static_cast<std::uint64_t>(heads) * kv_lora),
                  "dfly corr block add");
    }
    {
      std::FILE* f = std::fopen("/tmp/hy4-dfly-dump", "r");
      if (f != nullptr) {
        std::fclose(f);
        DumpBuffer("/tmp/dfly.att_all", dfly_att_,
                   static_cast<std::size_t>(heads) * kv_lora);
      }
    }
    CheckKernel(hy4_apply_wv(dfly_att_, dfly_corr_wv_b_.data, 1, heads,
                             kv_lora, 256, dfly_attv_),
                "dfly corr wv");
    {
      std::FILE* f = std::fopen("/tmp/hy4-dfly-dump", "r");
      if (f != nullptr) {
        std::fclose(f);
        DumpBuffer("/tmp/dfly.attv", dfly_attv_,
                   static_cast<std::size_t>(heads) * 256);
      }
    }
    DenseMatmulN(dfly_corr_o_, dfly_attv_, dfly_y_, hidden, 1, heads * 256);
    if (std::FILE* f = std::fopen("/tmp/hy4-dfly-dump", "r")) {
      std::fclose(f);
      DumpBuffer("/tmp/dfly.corr_ctx", dfly_y_, hidden);
    }
    CheckKernel(hy4_add_rows(delta, dfly_y_, hidden), "dfly corr add");
  }

void Hy4Engine::Impl::DflyCorrBatch(const DflyLayer& l,
                     const std::vector<std::uint32_t>& active,
                     std::span<State*> states, std::uint32_t slot,
                     const float* cat_batch, float* block_in,
                     float* hk_batch,
                     const std::vector<const std::int32_t*>& sel_ptr,
                     const std::vector<std::uint32_t>& sel_n,
                     const std::vector<std::uint32_t>& sel_pos,
                     std::uint32_t corr_kv_layer, float base) {
    const std::uint32_t na = static_cast<std::uint32_t>(active.size());
    if (na == 0 || slot == 0) return;
    constexpr std::uint32_t hidden = 3072, heads = 32, nope = 192, rot = 64,
                           kv_lora = 512, latent = 576, q_lora = 1024;
    const float scale = 1.0F / std::sqrt(static_cast<float>(256));
    DenseMatmulN(dfly_corr_q_in_, cat_batch, dfly_qr_, q_lora, na,
                 2 * hidden);
    CheckKernel(hy4_rms_norm(dfly_qr_, dfly_corr_q_norm_.as<float>(),
                             dfly_qr_, na, q_lora, config_.rms_eps),
                "dfly batch corr q norm");
    DenseMatmulN(dfly_corr_q_b_, dfly_qr_, dfly_q_, heads * 256, na, q_lora);
    for (std::uint32_t j = 0; j < na; ++j) {
      CheckKernel(hy4_rope_tail_tokens(
                      dfly_q_ + static_cast<std::size_t>(j) * heads * 256, 1,
                      heads, 256, rot, sel_pos[active[j]] + slot, base),
                  "dfly batch corr q rope");
    }
    CheckKernel(hy4_split_q(dfly_q_, dfly_q_nope_, dfly_q_pe_, na, heads, 256,
                            nope, rot),
                "dfly batch corr split q");
    CheckKernel(hy4_absorb_q(dfly_q_nope_, dfly_q_pe_, dfly_corr_wk_b_.data,
                             na, heads, nope, kv_lora, rot, dfly_qfull_),
                "dfly batch corr absorb q");

    for (std::uint32_t j = 0; j < na; ++j) {
      const std::uint32_t s = active[j];
      const std::uint32_t n_sel = sel_n[s];
      float* att = dfly_att_ + static_cast<std::size_t>(j) * heads * kv_lora;
      if (n_sel == 0) {
        Check(hipMemsetAsync(att, 0, heads * kv_lora * sizeof(float)),
              "dfly batch corr att clear");
        continue;
      }
      const std::int32_t* sel = sel_ptr[s];
      CheckKernel(hy4_dfly_cells(sel, n_sel, 1, dfly_cells_, n_sel + 1),
                  "dfly batch corr cells");
      DflyGatherTargetKeys(states[s]->kv_cache[corr_kv_layer], corr_kv_layer,
                           sel, n_sel, latent, "dfly batch corr keys");
      CheckKernel(hy4_mla_attention_cells_f16_buf(
                      dfly_qfull_ + static_cast<std::size_t>(j) * heads *
                                        latent,
                      dfly_keys_, l.sinks.as<float>(), 1, n_sel, dfly_cells_,
                      heads, latent, kv_lora, scale, att, dfly_scores_),
                  "dfly batch corr context");
    }

    // Block keys: one projection over all sessions and their prefix rows.
    for (std::uint32_t j = 0; j < na; ++j) {
      const std::uint32_t s = active[j];
      Check(hipMemcpyAsync(
                dfly_corr_block_in_batch_ +
                    static_cast<std::size_t>(j) * slot * 2 * hidden,
                block_in + static_cast<std::size_t>(s) * dfly_block_ * 2 *
                                hidden,
                static_cast<std::size_t>(slot) * 2 * hidden * sizeof(float),
                hipMemcpyDeviceToDevice, nullptr),
            "dfly batch corr block rows");
    }
    DenseMatmulN(dfly_corr_kv_in_, dfly_corr_block_in_batch_,
                 dfly_corr_keys_batch_, latent, na * slot, 2 * hidden);
    CheckKernel(hy4_rms_norm_strided(
                    dfly_corr_keys_batch_,
                    dfly_corr_kv_norm_.as<float>(), dfly_corr_keys_batch_,
                    na * slot, kv_lora, latent, config_.rms_eps),
                "dfly batch corr block kv norm");
    for (std::uint32_t j = 0; j < na; ++j) {
      const std::uint32_t s = active[j];
      CheckKernel(hy4_rope_tail_tokens(
                      dfly_corr_keys_batch_ +
                          static_cast<std::size_t>(j) * slot * latent,
                      slot, 1, latent, rot, sel_pos[s], base),
                  "dfly batch corr block rope");
    }
    for (std::uint32_t j = 0; j < na; ++j) {
      if (hy4_dfly_corr_block(
              dfly_qfull_ + static_cast<std::size_t>(j) * heads * latent,
              dfly_corr_keys_batch_ +
                  static_cast<std::size_t>(j) * slot * latent,
              dfly_att_ + static_cast<std::size_t>(j) * heads * kv_lora,
              static_cast<const float*>(dfly_corr_block_sink_.data),
              static_cast<const float*>(dfly_corr_block_rel_bias_.data),
              static_cast<const float*>(dfly_corr_block_gate_.data),
              static_cast<const float*>(dfly_corr_block_gate_bias_.data),
              cat_batch + static_cast<std::size_t>(j) * 2 * hidden, slot,
              heads, latent, kv_lora, 2 * hidden, scale) == 0) {
        throw std::runtime_error("dfly batch corr block failed");
      }
    }
    CheckKernel(hy4_apply_wv(dfly_att_, l.wv_b.data, na, heads, kv_lora, 256,
                             dfly_attv_),
                "dfly batch corr wv");
    DenseMatmulN(l.o, dfly_attv_, dfly_y_, hidden, na, heads * 256);
    CheckKernel(hy4_add_rows(hk_batch, dfly_y_,
                             static_cast<std::uint64_t>(na) * hidden),
                "dfly batch corr add");
  }

void Hy4Engine::Impl::RebuildDraftTreeMeta(DraftTree* tree) {
    const std::uint32_t m = static_cast<std::uint32_t>(tree->tokens.size());
    tree->depths.assign(m, 0u);
    tree->anc_packed.assign(m, 0ull);
    tree->max_depth = 0u;
    tree->has_branch = false;
    if (m == 0u) return;
    for (std::uint32_t u = 1u; u < m; ++u) {
      const std::uint32_t p = static_cast<std::uint32_t>(tree->parents[u]);
      const std::uint32_t d = tree->depths[p] + 1u;
      tree->depths[u] = d;
      tree->anc_packed[u] =
          tree->anc_packed[p] | (static_cast<std::uint64_t>(u) << (4u * d));
      if (d > tree->max_depth) tree->max_depth = d;
      if (p != u - 1u) tree->has_branch = true;
    }
  }

bool Hy4Engine::Impl::BuildPldBypassTree(int anchor, std::uint32_t mode,
                                 std::uint32_t len, const int* toks,
                                 DraftTree* tree) {
    if (tree == nullptr || toks == nullptr || anchor < 0) return false;
    if (mode == 2u && len >= 4u && len <= kMaxPldChain) {
      tree->tokens = {anchor};
      tree->parents = {-1};
      for (std::uint32_t pi = 0u; pi < len; ++pi) {
        const std::int32_t par =
            static_cast<std::int32_t>(tree->tokens.size() - 1u);
        tree->tokens.push_back(toks[pi]);
        tree->parents.push_back(par);
      }
      RebuildDraftTreeMeta(tree);
      return true;
    }
    if (mode == 3u && len >= 4u && len <= kMaxPldChain) {
      const std::uint32_t len1 =
          toks[0] >= 0 ? static_cast<std::uint32_t>(toks[0]) : 0u;
      if (!(len1 >= 2u && 1u + len1 < len)) return false;
      const std::uint32_t len2 = len - 1u - len1;
      if (!(len2 >= 1u && toks[1] != toks[1u + len1])) return false;
      if (1u + len1 + len2 > kMaxTreeNodes) return false;
      tree->tokens.clear();
      tree->parents.clear();
      tree->tokens.push_back(anchor);
      tree->parents.push_back(-1);
      for (std::uint32_t pi = 0u; pi < len1; ++pi) {
        tree->tokens.push_back(toks[1u + pi]);
        tree->parents.push_back(static_cast<std::int32_t>(pi));
      }
      std::int32_t prev = 0;
      for (std::uint32_t pi = 0u; pi < len2; ++pi) {
        const std::int32_t node =
            static_cast<std::int32_t>(tree->tokens.size());
        tree->tokens.push_back(toks[1u + len1 + pi]);
        tree->parents.push_back(prev);
        prev = node;
      }
      RebuildDraftTreeMeta(tree);
      return true;
    }
    return false;
  }

bool Hy4Engine::Impl::PrepareDflyBlock(State& state, int anchor, std::uint32_t count,
                        bool allow_dump, DflySingleCtx* ctx,
                        bool force_tp_off) {
    if (!dfly_loaded_ || count == 0) return false;
    const std::uint32_t max_sel = config_.indexer_top_k;
    if (max_sel == 0 || max_sel + dfly_block_ > kDflyMaxKeys + dfly_block_) {
      return false;
    }
    ctx->timing = std::getenv("HY4_DFLY_TIMING") != nullptr ||
                  Hy4FileExists("/tmp/hy4-dfly-timing");
    ctx->t0 = std::chrono::steady_clock::now();
    const std::uint32_t a = static_cast<std::uint32_t>(state.tokens.size());
    const std::uint32_t hidden = config_.hidden_size;
    const std::uint32_t heads = 32;
    const std::uint32_t kv_lora = 512;
    const std::uint32_t head_v = 256;
    const std::uint32_t nope = 192;
    const std::uint32_t rot = 64;
    const std::uint32_t latent = 576;
    const std::uint32_t q_lora = 1024;
    const std::uint32_t inter = 9216;
    const float base = config_.RopeThetaFor(0);  // dense layers share base
    count = std::min<std::uint32_t>(count, DflyMaxDrafts());
    ctx->count = count;
    const bool dfly_causal = UseDflyCausalAttn();
    const bool no_step15 = NoStep15();
    const bool no_step15_dfly = NoStep15Dfly();
    const bool dfly_dump = allow_dump && Hy4FileExists("/tmp/hy4-dfly-dump");
    const bool step6_dfly =
        !NoStep6() && !dfly_dump &&
        std::getenv("HY4_NO_DFLY_FAST") == nullptr &&
        !Hy4FileExists("/tmp/hy4-no-dfly-fast") && dfly_block_ == 8u &&
        dfly_q_abs_f16_ != nullptr && dfly_block_kv_f16_ != nullptr &&
        dfly_rope_pos_ != nullptr;
    ctx->step6_dfly = step6_dfly;
    const bool step15_dfly_h2d =
        !no_step15 && !no_step15_dfly && !allow_dump &&
        dfly_block_ <= kDflyBatchRows && (hidden % 4u) == 0u &&
        hidden <= 4096u;
    const bool dfly_gemv = std::getenv("HY4_NO_GEMV_DENSE") == nullptr &&
                           !Hy4FileExists("/tmp/hy4-no-gemv-dense");
    ctx->dfly_gemv = dfly_gemv;
    const bool step13_dfly_norm =
        !NoStep13() && !NoStep13Dfly() && !allow_dump && (hidden % 4u) == 0u &&
        hidden <= 4096u;
    const bool step15_dfly_wmma =
        !no_step15 && !no_step15_dfly && step13_dfly_norm && up16_enabled_ &&
        dfly_block_ >= 16u && (hidden % 256u) == 0u && (q_lora % 256u) == 0u &&
        std::getenv("HY4_NO_F16_DENSE") == nullptr &&
        !Hy4FileExists("/tmp/hy4-no-f16-dense-mid");
    const int32_t mask_token = 120009;
    bool fuse_l0_done = false;
    if (step15_dfly_h2d) {
      EnsureDflyH2dScratch();
      dfly_h2d_pinned_->tokens[0] = anchor;
      for (std::uint32_t b = 1u; b < dfly_block_; ++b) {
        dfly_h2d_pinned_->tokens[b] = mask_token;
      }
      if (step6_dfly) {
        const std::uint32_t rope_a0 = state.TextRopePos(a);
        for (std::uint32_t b = 0u; b < 8u; ++b) {
          dfly_h2d_pinned_->rope_pos[b] = rope_a0 + b;
        }
      }
      const DflyLayer* l0 = DflyLayerCount() > 0 ? &dfly_layers_[0] : nullptr;
      const bool l0_fast =
          Step36DflyGraphEnabled() && step6_dfly && l0 != nullptr && !l0->moe &&
          (dfly_fuse_eh_.type == GgmlType::kQ8_0 ||
           dfly_fuse_eh_.type == GgmlType::kQ4_K ||
           dfly_fuse_eh_.type == GgmlType::kQ6_K) &&
          l0->q_a.type == GgmlType::kQ8_0 && l0->kv_a.type == GgmlType::kQ8_0 &&
          l0->q_b.type == GgmlType::kQ8_0 && l0->wk_b.type == GgmlType::kQ8_0 &&
          l0->wv_b.type == GgmlType::kQ8_0 && l0->gate.type == GgmlType::kQ8_0 &&
          l0->o.type == GgmlType::kQ8_0 &&
          l0->ffn_gate.type == GgmlType::kQ8_0 &&
          l0->ffn_up.type == GgmlType::kQ8_0 &&
          l0->ffn_down.type == GgmlType::kQ8_0 &&
          !step15_dfly_wmma && dfly_gemv;
      if (l0_fast) {
        const bool tp_dfly =
            !force_tp_off && std::getenv("HY4_NO_TP_DFLY") == nullptr &&
            !Hy4FileExists("/tmp/hy4-no-tp-dfly") && comm_ &&
            comm_->world_size() == 2 && !l0->o_tp.empty() &&
            !l0->ffn_down_tp.empty();
        const std::uint32_t cur_heads = tp_dfly ? (heads / 2u) : heads;
        const std::uint32_t head_begin = tp_dfly ? (rank_ * cur_heads) : 0u;
        DeviceTensor q_b_cur = l0->q_b;
        q_b_cur.rows = cur_heads * 256u;
        q_b_cur.data = static_cast<char*>(l0->q_b.data) +
                       static_cast<std::size_t>(head_begin) * 256u *
                           RowBytes(l0->q_b.type, q_lora);
        const void* wk_b_ptr =
            static_cast<const char*>(l0->wk_b.data) +
            static_cast<std::size_t>(head_begin) * kv_lora *
                RowBytes(l0->wk_b.type, nope);
        dfly_h2d_pinned_->spec_h_ptrs[0] = state.spec_h;
        auto mix_key = [](std::uint64_t h, std::uint64_t v) {
          return h ^ (v + 0x9e3779b97f4a7c15ULL + (h << 6u) + (h >> 2u));
        };
        std::uint64_t fuse_l0_key = 0x53364c305f4c3055ULL;
        fuse_l0_key = mix_key(fuse_l0_key, hidden);
        fuse_l0_key = mix_key(fuse_l0_key, dfly_block_);
        fuse_l0_key = mix_key(fuse_l0_key, q_lora);
        fuse_l0_key = mix_key(fuse_l0_key, latent);
        fuse_l0_key = mix_key(fuse_l0_key, tp_dfly ? 1u : 0u);
        fuse_l0_key =
            mix_key(fuse_l0_key, Step30DflyQ4KEnabled() ? 1u : 0u);
        fuse_l0_key = mix_key(
            fuse_l0_key, reinterpret_cast<std::uintptr_t>(token_embd_.data));
        fuse_l0_key = mix_key(
            fuse_l0_key, reinterpret_cast<std::uintptr_t>(dfly_fuse_eh_.data));
        fuse_l0_key = mix_key(
            fuse_l0_key,
            reinterpret_cast<std::uintptr_t>(dfly_fuse_gate_.data));
        fuse_l0_key = mix_key(fuse_l0_key, dfly_fuse012_ ? 1u : 0u);
        fuse_l0_key = mix_key(
            fuse_l0_key,
            reinterpret_cast<std::uintptr_t>(dfly_fuse_gate1_.data));
        fuse_l0_key = mix_key(
            fuse_l0_key,
            reinterpret_cast<std::uintptr_t>(dfly_fuse_gate2_.data));
        fuse_l0_key = mix_key(
            fuse_l0_key, reinterpret_cast<std::uintptr_t>(l0->q_a.data));
        fuse_l0_key = mix_key(
            fuse_l0_key, reinterpret_cast<std::uintptr_t>(l0->kv_a.data));
        fuse_l0_key = mix_key(
            fuse_l0_key, reinterpret_cast<std::uintptr_t>(q_b_cur.data));
        fuse_l0_key = mix_key(
            fuse_l0_key, reinterpret_cast<std::uintptr_t>(wk_b_ptr));
        fuse_l0_key = mix_key(
            fuse_l0_key, reinterpret_cast<std::uintptr_t>(dfly_h2d_pinned_));
        fuse_l0_key = mix_key(
            fuse_l0_key, reinterpret_cast<std::uintptr_t>(dfly_spec_h_ptrs_dev_));
        auto run_l0 = [&](hipStream_t s) -> bool {
          if (hipMemcpyAsync(dfly_tokens_, dfly_h2d_pinned_->tokens,
                             dfly_block_ * sizeof(std::int32_t),
                             hipMemcpyHostToDevice, s) != hipSuccess) {
            return false;
          }
          if (hipMemcpyAsync(dfly_rope_pos_, dfly_h2d_pinned_->rope_pos,
                             8u * sizeof(std::uint32_t),
                             hipMemcpyHostToDevice, s) != hipSuccess) {
            return false;
          }
          if (hipMemcpyAsync(dfly_spec_h_ptrs_dev_,
                             dfly_h2d_pinned_->spec_h_ptrs,
                             sizeof(const float*), hipMemcpyHostToDevice,
                             s) != hipSuccess) {
            return false;
          }
          if (hy4_embedding_batch(token_embd_.data, TypeCode(token_embd_.type),
                                  dfly_tokens_, dfly_block_,
                                  config_.vocab_size, hidden, 1, dfly_x_, s) ==
              0) {
            return false;
          }
          if (hy4_dfly_fuse_prep_batch(
                  dfly_x_, dfly_spec_h_ptrs_dev_, nullptr,
                  dfly_fuse_enorm_.as<float>(),
                  dfly_fuse_hnorm_.as<float>(), dfly_cat_, 1u, dfly_block_,
                  hidden, config_.rms_eps, s) == 0) {
            return false;
          }
          DenseMatmulN(dfly_fuse_eh_, dfly_cat_, dfly_f_, hidden, 1,
                       2u * hidden, nullptr, nullptr, s);
          if (dfly_fuse012_) {
            if (hy4_dfly_fuse012_gate_batch(
                    dfly_x_, dfly_f_, dfly_fuse_gate_.as<float>(),
                    dfly_fuse_gate1_.as<float>(), dfly_fuse_gate2_.as<float>(),
                    1u, dfly_block_, hidden, s) == 0) {
              return false;
            }
          } else if (hy4_dfly_fuse_gate_batch(dfly_x_, dfly_f_,
                                              dfly_fuse_gate_.as<float>(), 1u,
                                              dfly_block_, hidden, s) == 0) {
            return false;
          }
          if (hy4_rms_norm(dfly_x_, l0->attn_norm.as<float>(), dfly_xn_,
                           dfly_block_, hidden, config_.rms_eps, s) == 0) {
            return false;
          }
          if (hy4_gemv_pair(static_cast<int>(l0->q_a.type), l0->q_a.data,
                            dfly_qr_, q_lora, l0->kv_a.data, dfly_kva_, latent,
                            dfly_xn_, hidden, dfly_block_, gemv_scratch_, s) !=
              0) {
            if (s != nullptr) return false;
            DenseMatmulN(l0->q_a, dfly_xn_, dfly_qr_, q_lora, dfly_block_,
                         hidden);
            DenseMatmulN(l0->kv_a, dfly_xn_, dfly_kva_, latent, dfly_block_,
                         hidden);
          }
          if (hy4_rms_norm(dfly_qr_, l0->q_a_norm.as<float>(), dfly_qr_,
                           dfly_block_, q_lora, config_.rms_eps, s) == 0) {
            return false;
          }
          DenseMatmulN(q_b_cur, dfly_qr_, dfly_q_, cur_heads * 256u,
                       dfly_block_, q_lora, nullptr, nullptr, s);
          if (hy4_dfly_kv_store_f16(
                  dfly_kva_, l0->kv_a_norm.as<float>(), dfly_rope_pos_,
                  dfly_block_kv_f16_, dfly_block_, latent, kv_lora, rot, base,
                  config_.rms_eps, s) == 0) {
            return false;
          }
          if (hy4_f16_absorb_q_packed_f16(dfly_q_, wk_b_ptr, dfly_block_,
                                          cur_heads, nope, kv_lora, rot,
                                          dfly_rope_pos_, base,
                                          dfly_q_abs_f16_, s) != 0) {
            if (s != nullptr) return false;
            throw std::runtime_error("dfly f16 absorb q failed");
          }
          return true;
        };
        if (RunOrCaptureDflyGraph(fuse_l0_key, run_l0)) {
          fuse_l0_done = true;
          Check(hipEventRecord(dfly_h2d_ev_, nullptr), "record dfly h2d ev");
        }
      }
      if (!fuse_l0_done) {
        Check(hipMemcpyAsync(dfly_tokens_, dfly_h2d_pinned_->tokens,
                             dfly_block_ * sizeof(std::int32_t),
                             hipMemcpyHostToDevice, nullptr),
              "dfly tokens async");
        if (step6_dfly) {
          Check(hipMemcpyAsync(dfly_rope_pos_, dfly_h2d_pinned_->rope_pos,
                               8u * sizeof(std::uint32_t),
                               hipMemcpyHostToDevice, nullptr),
                "dfly rope pos async");
        }
        Check(hipEventRecord(dfly_h2d_ev_, nullptr), "record dfly h2d ev");
        CheckKernel(hy4_embedding_batch(
                        token_embd_.data, TypeCode(token_embd_.type),
                        dfly_tokens_, dfly_block_, config_.vocab_size, hidden, 1,
                        dfly_x_),
                    "dfly embed");
        CheckKernel(hy4_dfly_fuse_prep_batch(
                        dfly_x_, nullptr, state.spec_h,
                        dfly_fuse_enorm_.as<float>(),
                        dfly_fuse_hnorm_.as<float>(), dfly_cat_, 1u,
                        dfly_block_, hidden, config_.rms_eps, nullptr),
                    "dfly fuse prep step15");
        DenseMatmulN(dfly_fuse_eh_, dfly_cat_, dfly_f_, hidden, 1,
                     2u * hidden);
        if (dfly_fuse012_) {
          CheckKernel(hy4_dfly_fuse012_gate_batch(
                          dfly_x_, dfly_f_, dfly_fuse_gate_.as<float>(),
                          dfly_fuse_gate1_.as<float>(),
                          dfly_fuse_gate2_.as<float>(), 1u, dfly_block_, hidden,
                          nullptr),
                      "dfly fuse012 gate step15");
        } else {
          CheckKernel(hy4_dfly_fuse_gate_batch(
                          dfly_x_, dfly_f_, dfly_fuse_gate_.as<float>(), 1u,
                          dfly_block_, hidden, nullptr),
                      "dfly fuse gate step15");
        }
      }
    } else {
      std::vector<std::int32_t> tokens(dfly_block_, mask_token);
      tokens[0] = anchor;
      Check(hipMemcpy(dfly_tokens_, tokens.data(),
                      tokens.size() * sizeof(std::int32_t),
                      hipMemcpyHostToDevice),
            "dfly tokens");
      CheckKernel(hy4_embedding_batch(
                      token_embd_.data, TypeCode(token_embd_.type),
                      dfly_tokens_, dfly_block_, config_.vocab_size, hidden, 1,
                      dfly_x_),
                  "dfly embed");
      CheckKernel(hy4_rms_norm(dfly_x_, dfly_fuse_enorm_.as<float>(),
                               dfly_cat_, 1, hidden, config_.rms_eps),
                  "dfly fuse enorm");
      CheckKernel(hy4_rms_norm(state.spec_h, dfly_fuse_hnorm_.as<float>(),
                               dfly_cat_ + hidden, 1, hidden, config_.rms_eps),
                  "dfly fuse hnorm");
      DenseMatmulN(dfly_fuse_eh_, dfly_cat_, dfly_f_, hidden, 1, 2 * hidden);
      if (dfly_fuse012_) {
        CheckKernel(hy4_dfly_fuse012_gate_batch(
                        dfly_x_, dfly_f_, dfly_fuse_gate_.as<float>(),
                        dfly_fuse_gate1_.as<float>(),
                        dfly_fuse_gate2_.as<float>(), 1u, dfly_block_, hidden,
                        nullptr),
                    "dfly fuse012 gate");
      } else {
        CheckKernel(hy4_mul_add(dfly_x_, dfly_f_, dfly_fuse_gate_.as<float>(),
                                hidden, hidden),
                    "dfly fuse gate");
      }
      if (step6_dfly) {
        const std::uint32_t rope_a0 = state.TextRopePos(a);
        std::uint32_t rope_host[8];
        for (std::uint32_t b = 0; b < 8u; ++b) rope_host[b] = rope_a0 + b;
        Check(hipMemcpy(dfly_rope_pos_, rope_host, sizeof(rope_host),
                        hipMemcpyHostToDevice),
              "dfly rope pos");
      }
    }
    ctx->t1 = std::chrono::steady_clock::now();
    if (allow_dump) {
      std::FILE* flag = std::fopen("/tmp/hy4-dfly-dump", "r");
      if (flag != nullptr) {
        std::fclose(flag);
        // The target's embedding row for the anchor (the drafter shares the
        // target's embedding and head, so the reference cannot recompute it).
        DumpBuffer("/tmp/dfly.embed_anchor", dfly_x_, hidden);
        DumpBuffer("/tmp/dfly.fuse", dfly_f_, hidden);
      }
    }
    const float scale = 1.0F / std::sqrt(static_cast<float>(256));
    const auto& target_layers = dfly_taps_;
    const DflyLayer* corr_layer = nullptr;
    std::uint32_t corr_sel = 0;
    std::uint32_t corr_pos = 0;
    std::uint32_t dump_n_sel = 0;
    std::uint32_t dump_pos = 0;
    bool dfly_xn_ready = false;
    bool dfly_xn_f16_ready = false;
    bool dfly_final_ready = false;
    for (std::uint32_t li = 0; li < DflyLayerCount(); ++li) {
      const DflyLayer& l = dfly_layers_[li];
      const std::uint32_t tl = target_layers[li];
      const int tap_slot = DflyTapSlot(tl);
      const bool has_sel =
          tap_slot >= 0 && !state.dfly_tap_has_sel.empty() &&
          state.dfly_tap_row < state.dfly_tap_rows &&
          state.dfly_tap_has_sel[static_cast<std::size_t>(tap_slot) *
                                     kHy4DflyTapRows +
                                 state.dfly_tap_row] != 0;
      const std::uint32_t n_sel =
          has_sel ? max_sel : std::min<std::uint32_t>(a, max_sel);
      const std::int32_t* sel =
          has_sel ? state.dfly_taps[tap_slot] +
                        static_cast<std::size_t>(state.dfly_tap_row) *
                            state.dfly_tap_stride
                  : nullptr;
      corr_layer = &l;
      corr_pos = state.TextRopePos(a);
      corr_sel = n_sel;
      dump_n_sel = n_sel;
      dump_pos = corr_pos;
      if (step6_dfly && !l.moe && l.q_b.type == GgmlType::kQ8_0 &&
          l.wk_b.type == GgmlType::kQ8_0 && l.wv_b.type == GgmlType::kQ8_0 &&
          l.gate.type == GgmlType::kQ8_0 && l.o.type == GgmlType::kQ8_0 &&
          l.ffn_gate.type == GgmlType::kQ8_0 &&
          l.ffn_up.type == GgmlType::kQ8_0 &&
          l.ffn_down.type == GgmlType::kQ8_0) {
        const bool tp_dfly =
            !force_tp_off && std::getenv("HY4_NO_TP_DFLY") == nullptr &&
            !Hy4FileExists("/tmp/hy4-no-tp-dfly") && comm_ &&
            comm_->world_size() == 2 && !l.o_tp.empty() &&
            !l.ffn_down_tp.empty();
        const std::uint32_t cur_heads = tp_dfly ? (heads / 2u) : heads;
        const std::uint32_t head_begin = tp_dfly ? (rank_ * cur_heads) : 0u;
        const std::uint32_t cur_inter = tp_dfly ? (dfly_inter_ / 2u) : dfly_inter_;
        const std::uint32_t inter_begin = tp_dfly ? (rank_ * cur_inter) : 0u;

        DeviceTensor q_b_cur = l.q_b;
        q_b_cur.rows = cur_heads * 256u;
        q_b_cur.data = static_cast<char*>(l.q_b.data) +
                       static_cast<std::size_t>(head_begin) * 256u *
                           RowBytes(l.q_b.type, q_lora);
        const void* wk_b_ptr = static_cast<const char*>(l.wk_b.data) +
                               static_cast<std::size_t>(head_begin) * kv_lora *
                                   RowBytes(l.wk_b.type, nope);
        const void* wv_b_ptr = static_cast<const char*>(l.wv_b.data) +
                               static_cast<std::size_t>(head_begin) * head_v *
                                   RowBytes(l.wv_b.type, kv_lora);
        const float* sinks_ptr = l.sinks.as<float>() + head_begin;
        const DflyBackboneViews dfly_bb =
            DflyBackbone(l, tp_dfly, head_begin, cur_heads, head_v,
                         inter_begin, cur_inter);
        const DeviceTensor& gate_cur = dfly_bb.gate;
        const DeviceTensor& o_cur = dfly_bb.o;
        const DeviceTensor& ffn_gate_cur = dfly_bb.ffn_gate;
        const DeviceTensor& ffn_up_cur = dfly_bb.ffn_up;
        const DeviceTensor& ffn_down_cur = dfly_bb.ffn_down;

        const void* dfly_xn_f16 = nullptr;
        if (!(li == 0u && fuse_l0_done)) {
        if (step15_dfly_wmma) {
          if (dfly_xn_ready && dfly_xn_f16_ready) {
            dfly_xn_f16 = b_norm_f16_;
            dfly_xn_ready = false;
            dfly_xn_f16_ready = false;
          } else {
            dfly_xn_f16 = EnsureFp16Buf(&b_norm_f16_, &b_norm_f16_cap_,
                                        static_cast<std::size_t>(dfly_block_) *
                                            hidden);
            if (dfly_xn_ready) {
              gufo::hip::LaunchFloatToFp16(
                  dfly_xn_, b_norm_f16_,
                  static_cast<std::size_t>(dfly_block_) * hidden, nullptr);
              dfly_xn_ready = false;
            } else {
              CheckKernel(hy4_rms_norm_f16(dfly_x_, l.attn_norm.as<float>(),
                                           dfly_xn_, b_norm_f16_, dfly_block_,
                                           hidden, config_.rms_eps),
                          "dfly attn norm f16 step15");
            }
            dfly_xn_f16_ready = false;
          }
        } else if (!dfly_xn_ready) {
          CheckKernel(hy4_rms_norm(dfly_x_, l.attn_norm.as<float>(), dfly_xn_,
                                   dfly_block_, hidden, config_.rms_eps),
                      "dfly attn norm");
        } else {
          dfly_xn_ready = false;
        }
        const bool dfly_qk_wmma =
            step15_dfly_wmma && dfly_xn_f16 != nullptr &&
            l.q_a.type == GgmlType::kQ8_0 && l.kv_a.type == GgmlType::kQ8_0 &&
            hy4_f16_dense_pair(static_cast<int>(l.q_a.type), l.q_a.data,
                               dfly_qr_, q_lora, l.kv_a.data, dfly_kva_, latent,
                               dfly_xn_f16, dfly_block_, hidden, 1u,
                               nullptr) == 0;
        const bool dfly_qk_fused =
            !dfly_qk_wmma && dfly_gemv && l.q_a.type == GgmlType::kQ8_0 &&
            l.kv_a.type == GgmlType::kQ8_0 &&
            hy4_gemv_pair(static_cast<int>(l.q_a.type), l.q_a.data, dfly_qr_,
                          q_lora, l.kv_a.data, dfly_kva_, latent, dfly_xn_,
                          hidden, dfly_block_, gemv_scratch_, nullptr) == 0;
        if (!dfly_qk_wmma && !dfly_qk_fused) {
          DenseMatmulN(l.q_a, dfly_xn_, dfly_qr_, q_lora, dfly_block_, hidden);
          DenseMatmulN(l.kv_a, dfly_xn_, dfly_kva_, latent, dfly_block_, hidden);
        }
        if (step15_dfly_wmma) {
          void* qr_f16 = EnsureFp16Buf(
              &b_qr_norm_f16_, &b_qr_norm_f16_cap_,
              static_cast<std::size_t>(dfly_block_) * q_lora);
          CheckKernel(hy4_rms_norm_f16(dfly_qr_, l.q_a_norm.as<float>(),
                                       dfly_qr_, qr_f16, dfly_block_, q_lora,
                                       config_.rms_eps),
                      "dfly q norm f16 step15");
          if (hy4_f16_dense(static_cast<int>(q_b_cur.type), q_b_cur.data,
                            qr_f16, dfly_q_, cur_heads * 256u, dfly_block_,
                            q_lora, 1u, 1u, nullptr) != 0) {
            DenseMatmulN(q_b_cur, dfly_qr_, dfly_q_, cur_heads * 256u,
                         dfly_block_, q_lora);
          }
        } else {
          CheckKernel(hy4_rms_norm(dfly_qr_, l.q_a_norm.as<float>(), dfly_qr_,
                                   dfly_block_, q_lora, config_.rms_eps),
                      "dfly q norm");
          DenseMatmulN(q_b_cur, dfly_qr_, dfly_q_, cur_heads * 256u, dfly_block_,
                       q_lora);
        }
        CheckKernel(hy4_dfly_kv_store_f16(
                        dfly_kva_, l.kv_a_norm.as<float>(), dfly_rope_pos_,
                        dfly_block_kv_f16_, dfly_block_, latent, kv_lora, rot,
                        base, config_.rms_eps),
                    "dfly kv store f16");
        if (hy4_f16_absorb_q_packed_f16(
                dfly_q_, wk_b_ptr, dfly_block_, cur_heads, nope, kv_lora, rot,
                dfly_rope_pos_, base, dfly_q_abs_f16_, nullptr) != 0) {
          throw std::runtime_error("dfly f16 absorb q failed");
        }
        }
        if (LayerUsesQ8Kv(tl)) {
          // Step 26 Track 1B: the Q8 block reader keeps the 8-token draft
          // block FP16 and dequantises the target history inside the kernel.
          Hy4DflyMlaMeta12 mla_meta12{};
          mla_meta12.kv_by_session[0] = state.kv_cache[tl];
          mla_meta12.sel_by_session[0] = has_sel ? sel : nullptr;
          mla_meta12.n_sel[0] = n_sel;
          CheckKernel(dfly_causal
                          ? hy4_dfly_mla_q8kv_causal(
                                dfly_q_abs_f16_, dfly_block_kv_f16_,
                                &mla_meta12, 1u, dfly_block_,
                                static_cast<std::uint32_t>(context_), sinks_ptr,
                                scale, dfly_att_, cur_heads, latent, kv_lora)
                          : hy4_dfly_mla_q8kv(
                                dfly_q_abs_f16_, dfly_block_kv_f16_,
                                &mla_meta12, 1u, dfly_block_,
                                static_cast<std::uint32_t>(context_), sinks_ptr,
                                scale, dfly_att_, cur_heads, latent, kv_lora),
                      "dfly wmma mla q8");
        } else {
          Hy4DflyMlaMeta mla_meta{};
          mla_meta.kv_by_session[0] = state.kv_cache[tl];
          mla_meta.sel_by_session[0] = has_sel ? sel : nullptr;
          mla_meta.n_sel[0] = n_sel;
          CheckKernel(dfly_causal
                          ? hy4_dfly_mla_f16_causal(
                                dfly_q_abs_f16_, dfly_block_kv_f16_, &mla_meta,
                                1u, dfly_block_,
                                static_cast<std::uint32_t>(context_), sinks_ptr,
                                scale, dfly_att_, cur_heads, latent, kv_lora)
                          : hy4_dfly_mla_f16(
                                dfly_q_abs_f16_, dfly_block_kv_f16_, &mla_meta,
                                1u, dfly_block_,
                                static_cast<std::uint32_t>(context_), sinks_ptr,
                                scale, dfly_att_, cur_heads, latent, kv_lora),
                      "dfly wmma mla");
        }
        bool single_wv_done = false;
        if (step15_dfly_wmma &&
            hy4_f32_to_f16_flat(
                dfly_att_, dfly_q_abs_f16_,
                static_cast<std::uint64_t>(dfly_block_) * cur_heads *
                    kv_lora) != 0) {
          single_wv_done =
              hy4_f16_dense(static_cast<int>(l.wv_b.type), wv_b_ptr,
                            dfly_q_abs_f16_, dfly_attv_, head_v, dfly_block_,
                            kv_lora, cur_heads, 1u, nullptr) == 0;
        }
        if (!single_wv_done) {
          single_wv_done =
              hy4_f16_dense(static_cast<int>(l.wv_b.type), wv_b_ptr, dfly_att_,
                            dfly_attv_, head_v, dfly_block_, kv_lora, cur_heads,
                            0u, nullptr) == 0;
        }
        if (!single_wv_done) {
          CheckKernel(hy4_apply_wv(dfly_att_, wv_b_ptr, dfly_block_, cur_heads,
                                   kv_lora, head_v, dfly_attv_),
                      "dfly apply wv");
        }
        const bool single_fused_go =
            step15_dfly_wmma && dfly_xn_f16 != nullptr &&
            !Hy4FileExists("/tmp/hy4-no-f16-attn-gate") &&
            ((cur_heads * head_v) % 256u) == 0u &&
            hy4_f16_dense_attn_gate(
                static_cast<int>(gate_cur.type), gate_cur.data, dfly_xn_f16,
                dfly_gate_, cur_heads * head_v, dfly_block_, hidden, 1u, 3u,
                dfly_attv_, nullptr) == 0 &&
            hy4_f16_dense(static_cast<int>(o_cur.type), o_cur.data, dfly_gate_,
                          dfly_y_, hidden, dfly_block_, cur_heads * head_v, 1u,
                          1u, nullptr) == 0;
        if (!single_fused_go) {
          if (!(dfly_gemv &&
                hy4_gemv_gate(static_cast<int>(gate_cur.type), gate_cur.data,
                              dfly_xn_, dfly_attv_, cur_heads * head_v, hidden,
                              dfly_block_, gemv_scratch_, nullptr) == 0)) {
            DenseMatmulN(gate_cur, dfly_xn_, dfly_gate_, cur_heads * head_v,
                         dfly_block_, hidden);
            CheckKernel(hy4_sigmoid_mul(dfly_attv_, dfly_gate_,
                                        dfly_block_ * cur_heads * head_v),
                        "dfly attn gate");
          }
          DenseMatmulN(o_cur, dfly_attv_, dfly_y_, hidden, dfly_block_,
                       cur_heads * head_v);
        }
        bool single_ffn_f16_ready = false;
        if (step13_dfly_norm) {
          const void* peer_attn = nullptr;
          int peer_attn_mode = 0;
          if (tp_dfly &&
              !AllReduceDeferAdd(dfly_y_, dfly_block_ * hidden, kArAttnOut,
                                 &peer_attn, &peer_attn_mode)) {
            AllReduce(dfly_y_, dfly_block_ * hidden, kArAttnOut);
          }
          void* ffn_f16_out =
              step15_dfly_wmma
                  ? EnsureFp16Buf(&b_norm_f16_, &b_norm_f16_cap_,
                                  static_cast<std::size_t>(dfly_block_) * hidden)
                  : nullptr;
          CheckKernel(
              hy4_dfly_residual_norm_f16(
                  dfly_x_, dfly_y_, peer_attn, peer_attn_mode,
                  l.post_proj_norm.as<float>(), l.ffn_norm.as<float>(),
                  dfly_xn_, ffn_f16_out, dfly_block_, hidden, config_.rms_eps),
              "dfly attn->ffn step13");
          single_ffn_f16_ready = (ffn_f16_out != nullptr);
        } else {
          if (tp_dfly) {
            AllReduce(dfly_y_, dfly_block_ * hidden, kArAttnOut);
          }
          CheckKernel(hy4_rms_norm(dfly_y_, l.post_proj_norm.as<float>(),
                                   dfly_y_, dfly_block_, hidden,
                                   config_.rms_eps),
                      "dfly post proj norm");
          CheckKernel(hy4_add_rows(dfly_x_, dfly_y_, dfly_block_ * hidden),
                      "dfly attn add");
          CheckKernel(hy4_rms_norm(dfly_x_, l.ffn_norm.as<float>(), dfly_xn_,
                                   dfly_block_, hidden, config_.rms_eps),
                      "dfly ffn norm");
        }
        const bool single_ffn_wmma =
            step15_dfly_wmma && single_ffn_f16_ready && !NoStep9() &&
            !NoStep9Swiglu() && (cur_inter % 256u) == 0u &&
            hy4_f16_dense_swiglu(static_cast<int>(ffn_gate_cur.type),
                                 ffn_gate_cur.data, ffn_up_cur.data,
                                 b_norm_f16_, dfly_ffc_, cur_inter, dfly_block_,
                                 hidden, 3u, 0.0F, nullptr) == 0 &&
            hy4_f16_dense(static_cast<int>(ffn_down_cur.type),
                          ffn_down_cur.data, dfly_ffc_, dfly_y_, hidden,
                          dfly_block_, cur_inter, 1u, 1u, nullptr) == 0;
        if (!single_ffn_wmma) {
          if (!(dfly_gemv &&
                hy4_gemv_swiglu(static_cast<int>(ffn_gate_cur.type),
                                ffn_gate_cur.data, ffn_up_cur.data, dfly_xn_,
                                dfly_ffc_, cur_inter, hidden, 0.0F, dfly_block_,
                                gemv_scratch_, nullptr) == 0)) {
            DenseMatmulN(ffn_gate_cur, dfly_xn_, dfly_ffa_, cur_inter,
                         dfly_block_, hidden);
            DenseMatmulN(ffn_up_cur, dfly_xn_, dfly_ffb_, cur_inter, dfly_block_,
                         hidden);
            CheckKernel(hy4_swiglu_clamp(
                            dfly_ffa_, dfly_ffb_, dfly_ffc_,
                            dfly_block_ * cur_inter,
                            std::numeric_limits<float>::infinity()),
                        "dfly swiglu");
          }
          if (!tp_dfly && dfly_gemv &&
              hy4_gemv_add(static_cast<int>(ffn_down_cur.type), ffn_down_cur.data,
                           dfly_ffc_, dfly_x_, dfly_x_, hidden, cur_inter,
                           dfly_block_, gemv_scratch_, nullptr) == 0) {
            continue;
          }
          DenseMatmulN(ffn_down_cur, dfly_ffc_, dfly_y_, hidden, dfly_block_,
                       cur_inter);
        }
        if (step13_dfly_norm) {
          const void* peer_ffn = nullptr;
          int peer_ffn_mode = 0;
          if (tp_dfly &&
              !AllReduceDeferAdd(dfly_y_, dfly_block_ * hidden, kArAttnOut,
                                 &peer_ffn, &peer_ffn_mode)) {
            AllReduce(dfly_y_, dfly_block_ * hidden, kArAttnOut);
          }
          const bool is_last_dl = (li + 1u == DflyLayerCount());
          const bool next_is_fast =
              !is_last_dl && !dfly_layers_[li + 1u].moe &&
              dfly_layers_[li + 1u].q_b.type == GgmlType::kQ8_0 &&
              dfly_layers_[li + 1u].wk_b.type == GgmlType::kQ8_0 &&
              dfly_layers_[li + 1u].wv_b.type == GgmlType::kQ8_0 &&
              dfly_layers_[li + 1u].gate.type == GgmlType::kQ8_0 &&
              dfly_layers_[li + 1u].o.type == GgmlType::kQ8_0 &&
              dfly_layers_[li + 1u].ffn_gate.type == GgmlType::kQ8_0 &&
              dfly_layers_[li + 1u].ffn_up.type == GgmlType::kQ8_0 &&
              dfly_layers_[li + 1u].ffn_down.type == GgmlType::kQ8_0;
          const float* next_w =
              is_last_dl ? dfly_final_norm_.as<float>()
                         : (next_is_fast
                                ? dfly_layers_[li + 1u].attn_norm.as<float>()
                                : nullptr);
          void* next_f16 =
              (!is_last_dl && next_is_fast && step15_dfly_wmma)
                  ? EnsureFp16Buf(&b_norm_f16_, &b_norm_f16_cap_,
                                  static_cast<std::size_t>(dfly_block_) * hidden)
                  : nullptr;
          CheckKernel(
              hy4_dfly_residual_norm_f16(
                  dfly_x_, dfly_y_, peer_ffn, peer_ffn_mode, nullptr, next_w,
                  next_w != nullptr ? dfly_xn_ : nullptr, next_f16, dfly_block_,
                  hidden, config_.rms_eps),
              "dfly ffn->next step13");
          if (is_last_dl) {
            dfly_final_ready = true;
          } else if (next_is_fast) {
            dfly_xn_ready = true;
            dfly_xn_f16_ready = (next_f16 != nullptr);
          }
          continue;
        }
        if (tp_dfly) {
          AllReduce(dfly_y_, dfly_block_ * hidden, kArAttnOut);
        }
        CheckKernel(hy4_add_rows(dfly_x_, dfly_y_, dfly_block_ * hidden),
                    "dfly ffn add");
        continue;
      }
      CheckKernel(hy4_rms_norm(dfly_x_, l.attn_norm.as<float>(), dfly_xn_,
                               dfly_block_, hidden, config_.rms_eps),
                  "dfly attn norm");
      const bool dfly_qk_fused =
          dfly_gemv && l.q_a.type == GgmlType::kQ8_0 &&
          l.kv_a.type == GgmlType::kQ8_0 &&
          hy4_gemv_pair(static_cast<int>(l.q_a.type), l.q_a.data, dfly_qr_,
                        q_lora, l.kv_a.data, dfly_kva_, latent, dfly_xn_,
                        hidden, dfly_block_, gemv_scratch_, nullptr) == 0;
      if (!dfly_qk_fused) {
        DenseMatmulN(l.q_a, dfly_xn_, dfly_qr_, q_lora, dfly_block_, hidden);
      }
      CheckKernel(hy4_rms_norm(dfly_qr_, l.q_a_norm.as<float>(), dfly_qr_,
                               dfly_block_, q_lora, config_.rms_eps),
                  "dfly q norm");
      DenseMatmulN(l.q_b, dfly_qr_, dfly_q_, heads * 256, dfly_block_, q_lora);
      if (!dfly_qk_fused) {
        DenseMatmulN(l.kv_a, dfly_xn_, dfly_kva_, latent, dfly_block_, hidden);
      }
      CheckKernel(hy4_rms_norm_strided(
                      dfly_kva_, l.kv_a_norm.as<float>(), dfly_kva_,
                      dfly_block_, kv_lora, latent, config_.rms_eps),
                  "dfly kv norm");
      const std::uint32_t rope_a = state.TextRopePos(a);
      CheckKernel(hy4_rope_tail_tokens(dfly_kva_, dfly_block_, 1, latent, rot,
                                       rope_a, base),
                  "dfly kv rope");
      CheckKernel(hy4_rope_tail_tokens(dfly_q_, dfly_block_, heads, 256, rot,
                                       rope_a, base),
                  "dfly q rope");
      CheckKernel(hy4_split_q(dfly_q_, dfly_q_nope_, dfly_q_pe_, dfly_block_,
                              heads, 256, nope, rot),
                  "dfly split q");
      CheckKernel(hy4_absorb_q(dfly_q_nope_, dfly_q_pe_, l.wk_b.data,
                               dfly_block_, heads, nope, kv_lora, rot,
                               dfly_qfull_),
                  "dfly absorb q");
      const std::uint32_t key_stride = n_sel + dfly_block_;
      CheckKernel(dfly_causal
                      ? hy4_dfly_cells_causal(sel, n_sel, dfly_block_,
                                              dfly_cells_, key_stride)
                      : hy4_dfly_cells(sel, n_sel, dfly_block_, dfly_cells_,
                                       key_stride),
                  "dfly cells");
      if (n_sel > 0) {
        DflyGatherTargetKeys(state.kv_cache[tl], tl, sel, n_sel, latent,
                             "dfly target keys");
      }
      CheckKernel(hy4_f32_to_f16_flat(
                      dfly_kva_,
                      dfly_keys_ + static_cast<std::size_t>(n_sel) * latent,
                      static_cast<std::uint64_t>(dfly_block_) * latent),
                  "dfly block keys");
      // Every slot attends to the same selected + block rows, so one batched
      // attention launch covers all eight queries (and, for eight rows, takes
      // the fused prefill GEMM path instead of eight small passes).
      CheckKernel(hy4_mla_attention_cells_f16_buf(
                      dfly_qfull_, dfly_keys_, l.sinks.as<float>(), dfly_block_,
                      key_stride, dfly_cells_, heads, latent, kv_lora, scale,
                      dfly_att_, dfly_scores_),
                  "dfly attention");
      CheckKernel(hy4_apply_wv(dfly_att_, l.wv_b.data, dfly_block_, heads,
                               kv_lora, head_v, dfly_attv_),
                  "dfly apply wv");
      const bool dfly_gate_fused =
          dfly_gemv && l.gate.type == GgmlType::kQ8_0 &&
          hy4_gemv_gate(static_cast<int>(l.gate.type), l.gate.data, dfly_xn_,
                        dfly_attv_, heads * head_v, hidden, dfly_block_,
                        gemv_scratch_, nullptr) == 0;
      if (!dfly_gate_fused) {
        DenseMatmulN(l.gate, dfly_xn_, dfly_gate_, heads * head_v, dfly_block_,
                     hidden);
        CheckKernel(hy4_sigmoid_mul(dfly_attv_, dfly_gate_,
                                    dfly_block_ * heads * head_v),
                    "dfly attn gate");
      }
      DenseMatmulN(l.o, dfly_attv_, dfly_y_, hidden, dfly_block_,
                   heads * head_v);
      CheckKernel(hy4_rms_norm(dfly_y_, l.post_proj_norm.as<float>(),
                               dfly_y_, dfly_block_, hidden, config_.rms_eps),
                  "dfly post proj norm");
      CheckKernel(hy4_add_rows(dfly_x_, dfly_y_, dfly_block_ * hidden),
                  "dfly attn add");
      CheckKernel(hy4_rms_norm(dfly_x_, l.ffn_norm.as<float>(), dfly_xn_,
                               dfly_block_, hidden, config_.rms_eps),
                  "dfly ffn norm");
      if (l.moe) {
        DflyMoeRows(l, dfly_xn_, dfly_y_, dfly_block_);
      } else {
        if (std::getenv("HY4_NO_GEMV_DENSE") == nullptr &&
            !Hy4FileExists("/tmp/hy4-no-gemv-dense") &&
            l.ffn_gate.type == GgmlType::kQ8_0 &&
            l.ffn_up.type == GgmlType::kQ8_0 &&
            hy4_gemv_swiglu(static_cast<int>(l.ffn_gate.type), l.ffn_gate.data,
                            l.ffn_up.data, dfly_xn_, dfly_ffc_, inter, hidden,
                            0.0F, dfly_block_, gemv_scratch_, nullptr) == 0) {
        } else {
          DenseMatmulN(l.ffn_gate, dfly_xn_, dfly_ffa_, inter, dfly_block_,
                       hidden);
          DenseMatmulN(l.ffn_up, dfly_xn_, dfly_ffb_, inter, dfly_block_,
                       hidden);
          CheckKernel(hy4_swiglu_clamp(
                          dfly_ffa_, dfly_ffb_, dfly_ffc_,
                          dfly_block_ * inter,
                          std::numeric_limits<float>::infinity()),
                      "dfly swiglu");
        }
        DenseMatmulN(l.ffn_down, dfly_ffc_, dfly_y_, hidden, dfly_block_,
                     inter);
      }
      CheckKernel(hy4_add_rows(dfly_x_, dfly_y_, dfly_block_ * hidden),
                  "dfly ffn add");
      if (allow_dump) {
        std::FILE* flag = std::fopen("/tmp/hy4-dfly-dump", "r");
        if (flag != nullptr) {
          std::fclose(flag);
          DumpRaw("/tmp/dfly.layer" + std::to_string(li + 1), dfly_x_,
                  static_cast<std::size_t>(dfly_block_) * hidden *
                      sizeof(float));
        }
      }
    }
    if (!dfly_final_ready) {
      CheckKernel(hy4_rms_norm(dfly_x_, dfly_final_norm_.as<float>(),
                               dfly_xn_, dfly_block_, hidden, config_.rms_eps),
                  "dfly final norm");
    }
    ctx->t2 = std::chrono::steady_clock::now();
    ctx->corr_layer = corr_layer;
    ctx->corr_sel = corr_sel;
    ctx->corr_pos = corr_pos;
    ctx->dump_n_sel = dump_n_sel;
    ctx->dump_pos = dump_pos;
    ctx->corr_dump = false;
    if (allow_dump) {
      if (std::FILE* f = std::fopen("/tmp/hy4-dfly-dump", "r")) {
        std::fclose(f);
        ctx->corr_dump = true;
        const std::uint32_t stride = dump_n_sel + dfly_block_;
        DumpRaw("/tmp/dfly.keys", dfly_keys_,
                static_cast<std::size_t>(stride) * latent * sizeof(__half));
        DumpBuffer("/tmp/dfly.spec_h", state.spec_h, hidden);
        DumpBuffer("/tmp/dfly.x0", dfly_xn_, hidden);
        DumpBuffer("/tmp/dfly.xn", dfly_xn_,
                   static_cast<std::size_t>(dfly_block_) * hidden);
        const std::int32_t meta[6] = {anchor, static_cast<std::int32_t>(dump_pos),
                                      static_cast<std::int32_t>(stride),
                                      static_cast<std::int32_t>(dfly_block_),
                                      static_cast<std::int32_t>(DflyLayerCount()),
                                      static_cast<std::int32_t>(count)};
        if (FILE* g = std::fopen("/tmp/dfly.meta", "wb")) {
          std::fwrite(meta, sizeof(meta), 1, g);
          std::fclose(g);
        }
      }
    }
    return true;
  }

std::vector<int> Hy4Engine::Impl::DflyDraft(State& state, int anchor, std::uint32_t count,
                             float min_accept) {
    std::vector<int> drafts;
    DflySingleCtx ctx{};
    if (!PrepareDflyBlock(state, anchor, count, true, &ctx)) return drafts;
    const auto dfly_t0 = ctx.t0;
    const auto dfly_t1 = ctx.t1;
    const auto dfly_t2 = ctx.t2;
    count = ctx.count;
    const std::uint32_t hidden = config_.hidden_size;
    const float base = config_.RopeThetaFor(0);
    const DflyLayer* corr_layer = ctx.corr_layer;
    const std::uint32_t corr_sel = ctx.corr_sel;
    const std::uint32_t corr_pos = ctx.corr_pos;
    const bool step6_dfly = ctx.step6_dfly;
    const bool dfly_gemv = ctx.dfly_gemv;
    const bool corr_dump = ctx.corr_dump;
    const bool dfly_timing = ctx.timing;
    DeviceTensor head = DflyHead();
    std::uint32_t head_rows = head.rows;
    if (const char* v = std::getenv("HY4_DFLY_HEAD_ROWS")) {
      head_rows = std::min<std::uint32_t>(
          head_rows, static_cast<std::uint32_t>(std::atoi(v)));
    }
    if (std::FILE* f = std::fopen("/tmp/hy4-dfly-head-rows", "r")) {
      unsigned file_rows = 0;
      if (std::fscanf(f, "%u", &file_rows) == 1 && file_rows != 0) {
        head_rows = std::min<std::uint32_t>(head_rows, file_rows);
      }
      std::fclose(f);
    }
    head.rows = head_rows;
    const bool no_conf =
        min_accept <= 0.0F || Hy4FileExists("/tmp/hy4-dfly-no-conf");
    float* slot_conf = dfly_slot_out_;
    std::int32_t* slot_token =
        reinterpret_cast<std::int32_t*>(dfly_slot_out_ + dfly_block_);
    // Slot k embeds the token slot k - 1 drafted, the anchor for the first,
    // straight from device memory. Its confidence is read back as soon as
    // it lands, and a slot whose confidence ends the chain gets no head
    // pass: the head is the 394 MB of Q8 the slot's time goes to, and with
    // all seven slots run before the cutoff was applied, five of a cycle's
    // seven went unused. /tmp/hy4-dfly-late-cut brings that back.
    const bool early_cut = !no_conf && !Hy4FileExists("/tmp/hy4-dfly-late-cut");
    const bool tp_dfly_head = comm_ && comm_->world_size() == 2 &&
                              (head_rows % 2 == 0) &&
                              !Hy4FileExists("/tmp/hy4-no-tp-head");
    const bool use_lc = UseDfly21Lc();
    const DeviceTensor& lc_out = DflyLcOutProj();
    const bool lc_conf = use_lc && dfly_conf_enabled_ && dfly_conf_with_lc_;
    const bool legacy_conf = dfly_conf_enabled_ && !lc_conf &&
                             (!dfly_logit_corr_ || use_lc);
    const bool conf_active = lc_conf || legacy_conf;
    if (use_lc) {
      const std::uint32_t base_rows_begin =
          dfly_sample_from_anchor_ ? 0u : 1u;
      DflyComputeBaseLogits(
          head, head_rows, tp_dfly_head,
          dfly_xn_ + static_cast<std::size_t>(base_rows_begin) * hidden,
          count);
    }
    if (dfly_corr_attn_ && corr_layer != nullptr) {
      // Slot 0 of the block is the anchor row (row 0) and the token before
      // it, as the reference's block keys are [h_j; e_{j-1}] for j=0..k-1.
      std::int32_t prev_token =
          state.tokens.empty() ? anchor : state.tokens.back();
      Check(hipMemcpy(dfly_prev_tokens_, &prev_token, sizeof(prev_token),
                      hipMemcpyHostToDevice),
            "dfly block slot0 token");
      CheckKernel(hy4_embedding_batch(
                      token_embd_.data, TypeCode(token_embd_.type),
                      dfly_prev_tokens_, 1, config_.vocab_size, hidden, 1,
                      dfly_y_),
                  "dfly block slot0 embed");
      CheckKernel(hy4_rms_norm(dfly_xn_, dfly_corr_hnorm_.as<float>(),
                               dfly_cat_, 1, hidden, config_.rms_eps),
                  "dfly block slot0 hnorm");
      CheckKernel(hy4_rms_norm(dfly_y_, dfly_corr_enorm_.as<float>(),
                               dfly_cat_ + hidden, 1, hidden,
                               config_.rms_eps),
                  "dfly block slot0 enorm");
      Check(hipMemcpyAsync(dfly_corr_in_, dfly_cat_,
                           static_cast<std::size_t>(2 * hidden) * sizeof(float),
                           hipMemcpyDeviceToDevice, nullptr),
            "dfly block slot0 in");
      if (Hy4FileExists("/tmp/hy4-dfly-dump")) {
        DumpBuffer("/tmp/dfly.cat0", dfly_cat_, 2 * hidden);
      }
    }
    std::uint32_t drafted = 0;
    float accept = 1.0F;
    for (std::uint32_t k = 1; k <= count; ++k) {
      const std::uint32_t slot_k =
          dfly_sample_from_anchor_ ? (k - 1u) : k;
      const float* hs =
          dfly_xn_ + static_cast<std::size_t>(slot_k) * hidden;
      const std::int32_t* previous =
          k == 1 ? dfly_tokens_ : slot_token + (k - 2);
      if (step6_dfly) {
        CheckKernel(hy4_dfly_slot_prep_batch(
                        dfly_xn_, token_embd_.data, TypeCode(token_embd_.type),
                        config_.vocab_size, dfly_corr_hnorm_.as<float>(),
                        dfly_corr_enorm_.as<float>(), previous, nullptr, 1u,
                        dfly_block_, slot_k, hidden, config_.rms_eps, nullptr,
                        dfly_cat_),
                    "dfly slot prep");
      } else {
        CheckKernel(hy4_embedding_batch(
                        token_embd_.data, TypeCode(token_embd_.type),
                        previous, 1, config_.vocab_size, hidden, 1, dfly_y_),
                    "dfly prev embed");
        CheckKernel(hy4_rms_norm(hs, dfly_corr_hnorm_.as<float>(), dfly_cat_,
                                 1, hidden, config_.rms_eps),
                    "dfly corr hnorm");
        CheckKernel(hy4_rms_norm(dfly_y_, dfly_corr_enorm_.as<float>(),
                                 dfly_cat_ + hidden, 1, hidden,
                                 config_.rms_eps),
                    "dfly corr enorm");
      }
      const DeviceTensor& corr_gate = DflyCorrGate();
      const DeviceTensor& corr_up = DflyCorrUp();
      const DeviceTensor& corr_down = DflyCorrDown();
      if (std::getenv("HY4_NO_GEMV_DENSE") == nullptr &&
          !Hy4FileExists("/tmp/hy4-no-gemv-dense") &&
          corr_gate.type == corr_up.type &&
          (corr_gate.type == GgmlType::kQ8_0 ||
           corr_gate.type == GgmlType::kQ4_K) &&
          hy4_gemv_swiglu(static_cast<int>(corr_gate.type), corr_gate.data,
                          corr_up.data, dfly_cat_, dfly_ffc_, hidden,
                          2 * hidden, 0.0F, 1, gemv_scratch_, nullptr) == 0) {
      } else {
        DenseMatmulN(corr_gate, dfly_cat_, dfly_ffa_, hidden, 1, 2 * hidden);
        DenseMatmulN(corr_up, dfly_cat_, dfly_ffb_, hidden, 1, 2 * hidden);
        CheckKernel(hy4_swiglu_clamp(
                        dfly_ffa_, dfly_ffb_, dfly_ffc_, hidden,
                        std::numeric_limits<float>::infinity()),
                    "dfly corr swiglu");
      }
      const float s_scale =
          (use_lc && (k - 1u) < dfly_lc_slot_scale_.size())
              ? dfly_lc_slot_scale_[k - 1u]
              : 1.0F;
      if (use_lc) {
        bool lc_down_done = false;
        if (step6_dfly && dfly_gemv &&
            (dfly_lc_down_.type == GgmlType::kQ8_0 ||
             dfly_lc_down_.type == GgmlType::kQ4_K)) {
          lc_down_done =
              hy4_gemv(static_cast<int>(dfly_lc_down_.type),
                       dfly_lc_down_.data, dfly_ffc_, dfly_lc_low_,
                       dfly_lc_rank_, hidden, 1u, gemv_scratch_, nullptr) == 0;
        }
        if (!lc_down_done) {
          DenseMatmulN(dfly_lc_down_, dfly_ffc_, dfly_lc_low_, dfly_lc_rank_,
                       1u, hidden);
        }
        DflyLcScaleAndConf(s_scale, hs, slot_conf + (k - 1),
                           lc_conf ? ((tp_dfly_head && rank_ != 0u) ? 2 : 1)
                                   : 0,
                           1u);
      } else if (dfly_logit_corr_) {
        Check(hipMemcpyAsync(dfly_hk_, hs,
                             static_cast<std::size_t>(hidden) * sizeof(float),
                             hipMemcpyDeviceToDevice, nullptr),
              "dfly lc skip hs");
      } else if (!(step6_dfly && dfly_gemv &&
                   (corr_down.type == GgmlType::kQ8_0 ||
                    corr_down.type == GgmlType::kQ4_K) &&
                   hy4_gemv_add(static_cast<int>(corr_down.type), corr_down.data,
                                dfly_ffc_, hs, dfly_hk_, hidden, hidden, 1u,
                                gemv_scratch_, nullptr) == 0)) {
        DenseMatmulN(corr_down, dfly_ffc_, dfly_hk_, hidden, 1, hidden);
        CheckKernel(hy4_add_rows(dfly_hk_, hs, hidden), "dfly corr add");
      }
      {
        std::FILE* flag = std::fopen("/tmp/hy4-dfly-dump", "r");
        if (flag != nullptr) {
          std::fclose(flag);
          DumpBuffer("/tmp/dfly.prev" + std::to_string(k), dfly_y_, hidden);
          DumpBuffer("/tmp/dfly.cat" + std::to_string(k), dfly_cat_,
                     2 * hidden);
        }
      }
      if (dfly_corr_attn_ && corr_layer != nullptr) {
        Check(hipMemcpyAsync(
                  dfly_corr_in_ + static_cast<std::size_t>(k) * 2 * hidden,
                  dfly_cat_,
                  static_cast<std::size_t>(2 * hidden) * sizeof(float),
                  hipMemcpyDeviceToDevice, nullptr),
              "dfly corr block in");
        DflyCorrRow(*corr_layer, dfly_cat_, dfly_corr_in_, corr_pos + k,
                    corr_pos, k, corr_sel, base, dfly_hk_);
      }
      if (legacy_conf && !use_lc)
        DenseMatmulN(dfly_conf_w_, dfly_hk_, slot_conf + (k - 1), 1, 1, hidden);
      else if (legacy_conf && use_lc)
        DenseMatmulN(dfly_conf_w_, hs, slot_conf + (k - 1), 1, 1, hidden);
      if (early_cut && conf_active) {
        if (tp_dfly_head) {
          if (rank_ != 0) {
            Check(hipMemsetAsync(slot_conf + (k - 1), 0, sizeof(float),
                                 nullptr),
                  "dfly conf clear");
          }
          AllReduce(slot_conf + (k - 1), 1, kArSync);
        }
        float confidence = 0.0F;
        Check(hipMemcpy(&confidence, slot_conf + (k - 1), sizeof(confidence),
                        hipMemcpyDeviceToHost),
              "dfly slot confidence");
        accept *= 1.0F / (1.0F + std::exp(-(confidence + dfly_conf_b_)));
        if (accept < min_accept) break;
      }
      if (use_lc) {
        DflyLcArgmaxRows(lc_out, head_rows, tp_dfly_head, 1u,
                         static_cast<std::uint32_t>(k - 1u), nullptr,
                         slot_token + (k - 1));
      } else {
        HeadArgmaxRows(head, dfly_hk_, dfly_logits_, head_rows, 1, hidden,
                       slot_token + (k - 1), tp_dfly_head);
      }
      if (corr_dump) {
        DumpBuffer("/tmp/dfly.h" + std::to_string(k), dfly_hk_, hidden);
        DumpBuffer("/tmp/dfly.logits" + std::to_string(k), dfly_logits_,
                   config_.vocab_size);
      }
      ++drafted;
    }
    std::vector<float> slot_host(2 * dfly_block_);
    Check(hipMemcpy(slot_host.data(), dfly_slot_out_,
                    slot_host.size() * sizeof(float), hipMemcpyDeviceToHost),
          "dfly slots");
    const std::int32_t* slot_token_host =
        reinterpret_cast<const std::int32_t*>(slot_host.data() + dfly_block_);
    if (corr_dump && dfly_corr_attn_) {
      DumpBuffer("/tmp/dfly.corr_in", dfly_corr_in_,
                 static_cast<std::size_t>(dfly_block_) * 2 * hidden);
      if (FILE* tf = std::fopen("/tmp/dfly.tokens", "wb")) {
        std::fwrite(slot_host.data() + dfly_block_, sizeof(std::int32_t),
                    dfly_block_, tf);
        std::fclose(tf);
      }
    }
    if (early_cut) {
      for (std::uint32_t k = 0; k < drafted; ++k) {
        drafts.push_back(slot_token_host[k]);
      }
    } else {
      for (std::uint32_t k = 1; k <= count; ++k) {
        if (!no_conf && conf_active) {
          accept *= 1.0F / (1.0F + std::exp(-(slot_host[k - 1] + dfly_conf_b_)));
          if (accept < min_accept) break;
        }
        drafts.push_back(slot_token_host[k - 1]);
      }
    }
    if (dfly_timing) {
      const auto t3 = std::chrono::steady_clock::now();
      const auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
      };
      std::fprintf(stderr,
                   "[dfly] fuse=%.1f layers=%.1f slots=%.1f total=%.1fms "
                   "drafts=%zu\n",
                   ms(dfly_t0, dfly_t1), ms(dfly_t1, dfly_t2),
                   ms(dfly_t2, t3), ms(dfly_t0, t3), drafts.size());
    }
    return drafts;
  }

bool Hy4Engine::Impl::DflyDraftTree(State& state, int anchor, std::uint32_t count,
                     float min_accept, DraftTree* tree,
                     bool* out_tp_synced,
                     bool allow_pld_bypass,
                     bool* out_pld_bypass,
                     std::uint32_t pld_max_k,
                     bool allow_pld,
                     bool sampled_tree,
                     bool allow_pld_pre_sync,
                     std::uint32_t* out_next_local_mode) {
    if (out_tp_synced != nullptr) *out_tp_synced = false;
    if (out_pld_bypass != nullptr) *out_pld_bypass = false;
    tree->tokens = {anchor};
    tree->parents = {-1};
    RebuildDraftTreeMeta(tree);
    const std::uint32_t cur_local_mode =
        (comm_ && comm_->world_size() == 2) ? step39_local_dfly_mode_ : 0u;
    if (out_next_local_mode != nullptr) *out_next_local_mode = cur_local_mode;
    const bool r0_local_slots = (cur_local_mode >= 1u);
    const bool r0_local_full = (cur_local_mode >= 2u);
    if (!dfly_loaded_ || dfly_corr_attn_ || count == 0u) return false;
    const std::uint32_t max_drafts = DflyMaxDrafts();
    if (max_drafts == 0u) return false;
    count = std::min<std::uint32_t>(count, max_drafts);
    if (r0_local_full && rank_ != 0u) return true;
    const std::uint32_t hidden = config_.hidden_size;
    DeviceTensor head = DflyHead();
    std::uint32_t head_rows = head.rows;
    if (const char* v = std::getenv("HY4_DFLY_HEAD_ROWS")) {
      head_rows = std::min<std::uint32_t>(
          head_rows, static_cast<std::uint32_t>(std::atoi(v)));
    }
    if (std::FILE* f = std::fopen("/tmp/hy4-dfly-head-rows", "r")) {
      unsigned file_rows = 0;
      if (std::fscanf(f, "%u", &file_rows) == 1 && file_rows != 0) {
        head_rows = std::min<std::uint32_t>(head_rows, file_rows);
      }
      std::fclose(f);
    }
    head.rows = head_rows;
    const bool tp_dfly_head =
        !r0_local_slots && comm_ && comm_->world_size() == 2 &&
        (head_rows % 2 == 0) && !Hy4FileExists("/tmp/hy4-no-tp-head");
    const bool step13_tree_sync = !NoStep13() && !NoStep13Dfly();
    const bool step15_tree_pld =
        allow_pld && !NoStep15() && !NoStep15Pld() && step13_tree_sync &&
        (!state.HasVisionRope() ||
         (Step34PostVisionSpecEnabled() && PostImageTreeSafe(state)));
    std::uint32_t r0_pld_mode = 0u;
    std::uint32_t r0_pld_len = 0u;
    std::uint32_t r0_pld_mlen = 0u;
    int r0_pld_alt_tok = -1;
    int r0_pld_toks[kMaxPldChain] = {0, 0, 0, 0, 0, 0, 0, 0,
                                     0, 0, 0, 0, 0, 0, 0};
    auto probe_r0_pld = [&]() {
      const bool cooldown_heal_only = CanBytePldHealDuringCooldown(state);
      if (!(step15_tree_pld && rank_ == 0u &&
            (state.pld_cooldown == 0u || cooldown_heal_only))) {
        return;
      }
      SyncNgramIndex(state);
      const std::uint32_t max_pld =
          Step26PldEnabled()
              ? std::min<std::uint32_t>(
                    kMaxPldChain, std::max<std::uint32_t>(count, pld_max_k))
              : std::min<std::uint32_t>(7u, count);
      const std::uint32_t want_k =
          (allow_pld_bypass && Step26PldEnabled())
              ? max_pld
              : ((allow_pld_bypass && state.pld_streak >= 1u)
                     ? std::min<std::uint32_t>(
                           7u, std::max<std::uint32_t>(count, 7u))
                     : std::min<std::uint32_t>(7u, count));
      std::vector<int> ng_cont;
      std::vector<int> ng_alt;
      std::uint32_t ng_mlen = 0u;
      bool from_byte_pld = false;
      bool subtoken_healed = false;
      LookupPromptNgram(state, std::span<const int>(&anchor, 1), want_k,
                        &ng_cont, &ng_mlen, &ng_alt, &from_byte_pld,
                        &subtoken_healed);
      if (cooldown_heal_only && !(from_byte_pld && subtoken_healed)) return;
      if (!ng_cont.empty()) {
        const bool high_conf =
            allow_pld_bypass && ng_alt.empty() && ng_cont.size() >= 4u &&
            (Step26PldEnabled()
                 ? (ng_mlen >= 8u || (ng_mlen >= 6u && state.pld_streak >= 1u))
                 : (ng_mlen >= 10u ||
                    (ng_mlen >= 7u && state.pld_streak >= 1u)));
        const bool dual_len_ok =
            Step26PldEnabled()
                ? (ng_mlen >= 8u || (ng_mlen >= 6u && state.pld_streak >= 1u))
                : (ng_mlen >= 10u || (ng_mlen >= 7u && state.pld_streak >= 1u));
        if (high_conf) {
          r0_pld_mode = 2u;
        } else if (Step42DualBranchPldEnabled() && !sampled_tree &&
                   allow_pld_bypass && !ng_alt.empty() &&
                   ng_cont.size() >= 2u && ng_alt[0] != ng_cont[0] &&
                   dual_len_ok) {
          const std::uint32_t len1 = std::min<std::uint32_t>(
              5u, static_cast<std::uint32_t>(ng_cont.size()));
          const std::uint32_t len2 = std::min<std::uint32_t>(
              2u, static_cast<std::uint32_t>(ng_alt.size()));
          r0_pld_mode = 3u;
          r0_pld_mlen = ng_mlen;
          r0_pld_alt_tok = ng_alt[0];
          r0_pld_len = 1u + len1 + len2;  // <= 8 <= kMaxPldChain
          r0_pld_toks[0] = static_cast<int>(len1);
          for (std::uint32_t pi = 0u; pi < len1; ++pi) {
            r0_pld_toks[1u + pi] = ng_cont[pi];
          }
          for (std::uint32_t pi = 0u; pi < len2; ++pi) {
            r0_pld_toks[1u + len1 + pi] = ng_alt[pi];
          }
        } else if (Step39SamGraftEnabled() && !sampled_tree) {
          const std::uint32_t min_uniq_mlen =
              SampleUintFile("/tmp/hy4-step39-sam-graft-min-mlen", 5u);
          if (ng_cont.size() >= 2u &&
              ((ng_alt.empty() && ng_mlen >= min_uniq_mlen) ||
               ng_mlen >= std::max<std::uint32_t>(6u, min_uniq_mlen + 1u))) {
            r0_pld_mode = 1u;
          }
        } else if (ng_mlen >= 6u) {
          r0_pld_mode = 1u;
        }
        if (r0_pld_mode != 0u && r0_pld_mode != 3u) {
          r0_pld_mlen = ng_mlen;
          r0_pld_alt_tok = !ng_alt.empty() ? ng_alt[0] : -1;
          const std::uint32_t pld_cap =
              Step26PldEnabled() ? kMaxPldChain : 7u;
          r0_pld_len = std::min<std::uint32_t>(
              pld_cap, static_cast<std::uint32_t>(ng_cont.size()));
          for (std::uint32_t pi = 0u; pi < r0_pld_len; ++pi) {
            r0_pld_toks[pi] = ng_cont[pi];
          }
        }
      }
    };
    bool pld_already_probed = false;
    if (r0_local_full) {
      // Mode 2 Rank 0: zero-RDMA local PLD pre-bypass probe; Rank 1 already
      // returned above, so no collective packet is exchanged.
      if (step15_tree_pld) {
        probe_r0_pld();
        pld_already_probed = true;
        if (allow_pld_bypass && Step36PldPreBypassEnabled() &&
            !Hy4FileExists("/tmp/hy4-force-tree-verify") &&
            BuildPldBypassTree(anchor, r0_pld_mode, r0_pld_len, r0_pld_toks,
                               tree)) {
          if (out_pld_bypass != nullptr) *out_pld_bypass = true;
          if (out_tp_synced != nullptr) *out_tp_synced = false;
          if (std::getenv("HY4_DFLY_TIMING") != nullptr ||
              Hy4FileExists("/tmp/hy4-dfly-timing")) {
            std::fprintf(stderr,
                         "[dfly-tree] fuse=0.0 layers=0.0 slots=0.0 "
                         "pre_pld=1 tokens=%u\n",
                         static_cast<unsigned>(tree->tokens.size()));
          }
          return true;
        }
      }
    } else {
    const bool tp2_pld_collective = comm_ && comm_->world_size() == 2;
    bool do_pld_pre_bypass = false;
    if (tp2_pld_collective) {
      do_pld_pre_bypass =
          allow_pld_pre_sync && allow_pld &&
          Step36PldPreBypassCollectiveEnvEnabled();
      if (do_pld_pre_bypass && Step36PldSelfGateCollectiveEnvEnabled()) {
        do_pld_pre_bypass =
            HasRankSymmetricSelfPld6(state, anchor, /*collective_env_only=*/true);
      }
    } else {
      do_pld_pre_bypass =
          allow_pld_pre_sync && allow_pld && !NoStep15() && !NoStep15Pld() &&
          step13_tree_sync && Step36PldPreBypassEnabled() &&
          !Hy4FileExists("/tmp/hy4-force-tree-verify");
      if (do_pld_pre_bypass && Step36PldSelfGateEnabled()) {
        do_pld_pre_bypass = HasRankSymmetricSelfPld6(state, anchor);
      }
    }
    if (do_pld_pre_bypass) {
      if (rank_ == 0u) {
        probe_r0_pld();
      }
      pld_already_probed = true;
      if (!comm_ || comm_->world_size() <= 1) {
        if (BuildPldBypassTree(anchor, r0_pld_mode, r0_pld_len, r0_pld_toks,
                               tree)) {
          if (out_pld_bypass != nullptr) *out_pld_bypass = true;
          if (std::getenv("HY4_DFLY_TIMING") != nullptr ||
              Hy4FileExists("/tmp/hy4-dfly-timing")) {
            std::fprintf(stderr,
                         "[dfly-tree] fuse=0.0 layers=0.0 slots=0.0 "
                         "pre_pld=1 tokens=%u\n",
                         static_cast<unsigned>(tree->tokens.size()));
          }
          return true;
        }
      } else if (comm_->world_size() == 2) {
        EnsureTreeScratch();
        EnsureHeadTpScratch(4u);
        constexpr std::uint32_t kPldPreFloats = 4u + kMaxPldChain;
        float* pin = dfly_tree_pinned_;
        for (std::uint32_t pi = 0u; pi < kPldPreFloats; ++pi) {
          pin[pi] = 0.0F;
        }
        if (rank_ == 0u) {
          const bool r0_pre_bypass_allowed =
              Step36PldPreBypassEnabled() &&
              !Hy4FileExists("/tmp/hy4-force-tree-verify") &&
              (!Step36PldSelfGateEnabled() ||
               HasRankSymmetricSelfPld6(state, anchor));
          const std::uint32_t desired_next_mode =
              QueryRank0DesiredLocalDflyMode();
          const std::uint32_t wire_mode =
              (r0_pre_bypass_allowed ? r0_pld_mode : 0u) |
              (cur_local_mode <= 1u
                   ? ((desired_next_mode + 1u) << 2u)
                   : 0u);
          pin[0] = static_cast<float>(anchor);
          pin[1] = 0.0F;
          pin[2] = static_cast<float>(wire_mode);
          pin[3] = r0_pre_bypass_allowed
                       ? static_cast<float>(r0_pld_len)
                       : 0.0F;
          for (std::uint32_t pi = 0u; pi < kMaxPldChain; ++pi) {
            pin[4u + pi] = static_cast<float>(r0_pld_toks[pi]);
          }
        } else {
          pin[0] = 0.0F;
          pin[1] = static_cast<float>(anchor);
        }
        AllReduceHostSpan(pin, kPldPreFloats, kArLogits, head_tp_buf_,
                          "dfly pld pre packet upload",
                          "dfly pld pre packet download");
        const int a0 =
            pin[0] >= 0.0F ? static_cast<int>(pin[0] + 0.5F) : -1;
        const int a1 =
            pin[1] >= 0.0F ? static_cast<int>(pin[1] + 0.5F) : -1;
        const bool pre_anchor_ok = (a0 == a1 && a0 >= 0);
        const std::uint32_t raw_mode =
            pin[2] >= 0.0F ? static_cast<std::uint32_t>(pin[2] + 0.5F) : 0u;
        const std::uint32_t sync_mode = raw_mode & 3u;
        if ((raw_mode >> 2u) != 0u && out_next_local_mode != nullptr) {
          *out_next_local_mode =
              std::min<std::uint32_t>(2u, (raw_mode >> 2u) - 1u);
        }
        const std::uint32_t sync_len =
            pin[3] >= 0.0F
                ? std::min<std::uint32_t>(
                      kMaxPldChain, static_cast<std::uint32_t>(pin[3] + 0.5F))
                : 0u;
        if (pre_anchor_ok && sync_len >= 4u) {
          int sync_toks[kMaxPldChain] = {0, 0, 0, 0, 0, 0, 0, 0,
                                         0, 0, 0, 0, 0, 0, 0};
          for (std::uint32_t pi = 0u; pi < sync_len; ++pi) {
            sync_toks[pi] = pin[4u + pi] >= 0.0F
                                ? static_cast<int>(pin[4u + pi] + 0.5F)
                                : 0;
          }
          if (BuildPldBypassTree(anchor, sync_mode, sync_len, sync_toks,
                                 tree)) {
            if (out_pld_bypass != nullptr) *out_pld_bypass = true;
            if (out_tp_synced != nullptr) *out_tp_synced = true;
            if (std::getenv("HY4_DFLY_TIMING") != nullptr ||
                Hy4FileExists("/tmp/hy4-dfly-timing")) {
              std::fprintf(stderr,
                           "[dfly-tree] fuse=0.0 layers=0.0 slots=0.0 "
                           "pre_pld=1 tokens=%u\n",
                           static_cast<unsigned>(tree->tokens.size()));
            }
            return true;
          }
        }
      }
    }
    }
    DflySingleCtx ctx{};
    if (!PrepareDflyBlock(state, anchor, count, false, &ctx,
                          /*force_tp_off=*/r0_local_full)) {
      return false;
    }
    count = ctx.count;
    if (count == 0u) return false;
    if (cur_local_mode == 1u && rank_ != 0u) {
      if (out_tp_synced != nullptr) *out_tp_synced = false;
      return true;
    }
    const bool use_lc = UseDfly21Lc();
    const DeviceTensor& lc_out = DflyLcOutProj();
    const bool lc_conf = use_lc && dfly_conf_enabled_ && dfly_conf_with_lc_;
    const bool legacy_conf = dfly_conf_enabled_ && !lc_conf &&
                             (!dfly_logit_corr_ || use_lc);
    const bool conf_active = lc_conf || legacy_conf;
    if (use_lc) {
      const std::uint32_t base_rows_begin =
          dfly_sample_from_anchor_ ? 0u : 1u;
      DflyComputeBaseLogits(
          head, head_rows, tp_dfly_head,
          dfly_xn_ + static_cast<std::size_t>(base_rows_begin) * hidden,
          count);
    }

    // Step 30 Track 2: 512-expert Top-8 MoE reads ~1.22 GB (~5.5 ms) of unique
    // routed experts per extra verify row, so a sampled branch breaks even only
    // when its marginal hit probability exceeds ~0.18. Keeping max_nodes=5 with
    // tight logit gaps (root<=1.0, branch<=1.2, min_accept=0.32) preserves the
    // T=2..3 fast path on confident tokens and fans out to Top-4 only when mass
    // is genuinely split (+1.7% at t=0.7, +1.0% at t=0.9 in same-boot ABBA).
    const bool step42_greedy_tree =
        !sampled_tree && Step42GreedyTreeEnabled() &&
        config_.num_experts >= 256u;
    std::uint32_t max_tree_nodes =
        sampled_tree
            ? SampleUintFile("/tmp/hy4-sampled-max-nodes", 5u)
            : (step42_greedy_tree ? 7u
                                  : (Step26WideTreeEnabled() ? 16u : 12u));
    if (const char* v = std::getenv("HY4_TREE_MAX_NODES")) {
      const int parsed = std::atoi(v);
      if (parsed >= 2) max_tree_nodes = static_cast<std::uint32_t>(parsed);
    }
    if (std::FILE* f = std::fopen("/tmp/hy4-tree-max-nodes", "r")) {
      unsigned v = 0;
      if (std::fscanf(f, "%u", &v) == 1 && v >= 2u) max_tree_nodes = v;
      std::fclose(f);
    }
    max_tree_nodes = std::max<std::uint32_t>(
        2u, std::min<std::uint32_t>(max_tree_nodes, kMaxTreeNodes));

    std::uint32_t max_frontier =
        sampled_tree
            ? SampleUintFile("/tmp/hy4-sampled-max-frontier", 4u)
            : (step42_greedy_tree ? 3u
                                  : (Step26WideTreeEnabled() ? 6u : 4u));
    if (const char* v = std::getenv("HY4_TREE_MAX_FRONTIER")) {
      const int parsed = std::atoi(v);
      if (parsed >= 1) max_frontier = static_cast<std::uint32_t>(parsed);
    }
    if (std::FILE* f = std::fopen("/tmp/hy4-tree-max-frontier", "r")) {
      unsigned v = 0;
      if (std::fscanf(f, "%u", &v) == 1 && v >= 1u) max_frontier = v;
      std::fclose(f);
    }
    max_frontier = std::min<std::uint32_t>(max_frontier, kMaxTreeFrontier);

    float branch_max_gap =
        sampled_tree
            ? SampleFloatFile("/tmp/hy4-sampled-branch-gap", 1.2F)
            : (step42_greedy_tree ? 1.4F : 2.2F);
    if (const char* v = std::getenv("HY4_TREE_BRANCH_GAP")) {
      branch_max_gap = std::strtof(v, nullptr);
    }
    if (std::FILE* f = std::fopen("/tmp/hy4-tree-branch-gap", "r")) {
      float v = 0.0F;
      if (std::fscanf(f, "%f", &v) == 1) branch_max_gap = v;
      std::fclose(f);
    }
    if (branch_max_gap < 0.0F) branch_max_gap = 0.0F;

    float branch_min_accept = sampled_tree ? 0.22F : 0.28F;
    if (const char* v = std::getenv("HY4_TREE_MIN_ACCEPT")) {
      branch_min_accept = std::strtof(v, nullptr);
    }
    if (std::FILE* f = std::fopen("/tmp/hy4-tree-min-accept", "r")) {
      float v = 0.0F;
      if (std::fscanf(f, "%f", &v) == 1) branch_min_accept = v;
      std::fclose(f);
    }
    branch_min_accept = std::max(0.0F, std::min(1.0F, branch_min_accept));

    // Step 39 Track 2A: MoE marginal-expert-cost-aware dynamic tree pruning.
    const bool explicit_max_nodes =
        (std::getenv("HY4_TREE_MAX_NODES") != nullptr) ||
        Hy4FileExists("/tmp/hy4-tree-max-nodes");
    const std::uint32_t ema = state.spec_acc_ema_milli;
    const std::uint32_t low_ema =
        SampleUintFile("/tmp/hy4-step39-moe-low-ema", 2200u);
    const std::uint32_t high_ema =
        SampleUintFile("/tmp/hy4-step39-moe-high-ema", 3300u);
    const float min_ev = std::max(
        0.0F, std::min(1.0F,
                       SampleFloatFile("/tmp/hy4-step39-moe-min-ev", 0.16F)));
    bool moe_prune_on = !sampled_tree && Step39MoeTreePruneEnabled();
    bool sam_graft_on = !sampled_tree && Step39SamGraftEnabled();
    if (moe_prune_on && !explicit_max_nodes) {
      if (ema < low_ema) {
        max_tree_nodes = std::min(max_tree_nodes, 8u);
        max_frontier = std::min(max_frontier, 3u);
        branch_max_gap = std::min(branch_max_gap, 1.4F);
      } else if (ema < high_ema) {
        max_tree_nodes = std::min(max_tree_nodes, 12u);
        max_frontier = std::min(max_frontier, 4u);
        branch_max_gap = std::min(branch_max_gap, 1.8F);
      }
    }

    // How far the third/fourth-best root token may sit below the best one
    // before the sampled fanout drops it (natural-logit gap). Synced from
    // rank 0 in the k == 1 control packet so a rank-0-only /tmp edit can never
    // desynchronize TP2 frontier sizes.
    float root_max_gap =
        std::max(0.0F, SampleFloatFile("/tmp/hy4-sampled-root-gap", 1.0F));

    bool no_conf =
        min_accept <= 0.0F || Hy4FileExists("/tmp/hy4-dfly-no-conf");

    struct FrontierNode {
      std::uint32_t node_idx;
      int token;
      float path_accept;
    };
    std::vector<FrontierNode> frontier = {{0u, anchor, 1.0F}};
    std::vector<std::int32_t> prev_host(kMaxTreeFrontier);
    std::vector<float> conf_host(8u, 0.0F);
    std::vector<std::int32_t> idx1(kMaxTreeFrontier, -1);
    std::vector<std::int32_t> idx2(kMaxTreeFrontier, -1);
    std::vector<float> val1(kMaxTreeFrontier, 0.0F);
    std::vector<float> val2(kMaxTreeFrontier, 0.0F);
    // Step 30 Track 2: the third and fourth root candidates of a sampled
    // fanout. Only the k == 1 row of a sampled cycle fills these.
    std::vector<std::int32_t> idx3(kMaxTreeFrontier, -1);
    std::vector<std::int32_t> idx4(kMaxTreeFrontier, -1);
    std::vector<float> val3(kMaxTreeFrontier, 0.0F);
    std::vector<float> val4(kMaxTreeFrontier, 0.0F);

    EnsureTreeScratch();
    if (comm_ && comm_->world_size() == 2) {
      EnsureHeadTpScratch(kMaxTreeFrontier + 4u);
    }
    const bool step9_dfly_sync =
        !NoStep9() && !NoStep9Dfly() && dfly_tree_pinned_ != nullptr;
    if (!pld_already_probed) {
      probe_r0_pld();
    }
    const float k1_tok_sig = static_cast<float>(anchor);
    bool all_steps_tp = tp_dfly_head && comm_ && comm_->world_size() == 2;
    bool k1_anchor_verified = false;
    std::uint32_t sync_pld_mode = 0u;
    std::uint32_t sync_pld_len = 0u;
    int sync_pld_toks[kMaxPldChain] = {0, 0, 0, 0, 0, 0, 0, 0,
                                       0, 0, 0, 0, 0, 0, 0};
    if (r0_local_slots && rank_ == 0u) {
      k1_anchor_verified = true;
      sync_pld_mode = r0_pld_mode;
      sync_pld_len = r0_pld_len;
      for (std::uint32_t pi = 0u; pi < sync_pld_len; ++pi) {
        sync_pld_toks[pi] = r0_pld_toks[pi];
      }
    }
    std::vector<std::uint8_t> node_primary(1u, 1u);
    std::vector<float> node_score(1u, 1.0F);

    for (std::uint32_t k = 1u; k <= count; ++k) {
      const std::uint32_t na = static_cast<std::uint32_t>(frontier.size());
      if (na == 0u || tree->tokens.size() >= max_tree_nodes) break;
      if (!tp_dfly_head) all_steps_tp = false;
      const std::uint32_t slot_k =
          dfly_sample_from_anchor_ ? (k - 1u) : k;
      for (std::uint32_t j = 0u; j < na; ++j) {
        prev_host[j] = frontier[j].token;
        if (dfly_prev_pinned_ != nullptr) {
          dfly_prev_pinned_[j] = frontier[j].token;
        }
      }
      float max_f_accept = 0.0F;
      for (std::uint32_t j = 0u; j < na; ++j) {
        max_f_accept = std::max(max_f_accept, frontier[j].path_accept);
      }
      const DeviceTensor& corr_gate = DflyCorrGate();
      const DeviceTensor& corr_up = DflyCorrUp();
      const DeviceTensor& corr_down = DflyCorrDown();
      const float s_scale =
          (use_lc && (k - 1u) < dfly_lc_slot_scale_.size())
              ? dfly_lc_slot_scale_[k - 1u]
              : 1.0F;
      const bool swiglu_ok =
          std::getenv("HY4_NO_GEMV_DENSE") == nullptr &&
          !Hy4FileExists("/tmp/hy4-no-gemv-dense") &&
          corr_gate.type == corr_up.type &&
          (corr_gate.type == GgmlType::kQ8_0 ||
           corr_gate.type == GgmlType::kQ4_K);
      const bool add_ok =
          ctx.step6_dfly && ctx.dfly_gemv &&
          (corr_down.type == GgmlType::kQ8_0 ||
           corr_down.type == GgmlType::kQ4_K);
      const bool lc_head_ok =
          use_lc && !lc_out.empty() &&
          (lc_out.type == GgmlType::kBF16 ||
           lc_out.type == GgmlType::kQ8_0) &&
          dfly_lc_rank_ == 128u && na >= 1u && na <= 16u;
      const bool lc_down_ok =
          use_lc && ctx.step6_dfly && ctx.dfly_gemv &&
          (dfly_lc_down_.type == GgmlType::kQ8_0 ||
           dfly_lc_down_.type == GgmlType::kQ4_K);
      struct Survivor {
        std::uint32_t fidx;
        float accept;
      };
      std::vector<Survivor> surv;
      surv.reserve(na);
      const bool fuse_slot =
          step9_dfly_sync && tp_dfly_head && comm_ &&
          comm_->world_size() == 2 && (head_rows % 2 == 0) &&
          (use_lc ? lc_head_ok
                  : HeadTop2Supports(head.type, head_rows / 2u, na, hidden)) &&
          !Hy4FileExists("/tmp/hy4-no-tp-head") &&
          (k == 1u || no_conf || !conf_active ||
           (!NoStep14() && !NoStep14Head()) ||
           max_f_accept >= min_accept * 1.35F);
      const bool local_fast_slot =
          r0_local_slots && rank_ == 0u && step9_dfly_sync &&
          dfly_tree_pinned_ != nullptr &&
          (use_lc ? lc_head_ok
                  : HeadTop2Supports(head.type, head_rows, na, hidden));
      auto run_slot_corr = [&](hipStream_t s) -> bool {
        if (dfly_prev_pinned_ != nullptr) {
          if (hipMemcpyAsync(dfly_prev_tokens_, dfly_prev_pinned_,
                             na * sizeof(std::int32_t),
                             hipMemcpyHostToDevice, s) != hipSuccess) {
            return false;
          }
        } else {
          if (s != nullptr) return false;
          Check(hipMemcpy(dfly_prev_tokens_, prev_host.data(),
                          na * sizeof(std::int32_t), hipMemcpyHostToDevice),
                "dfly tree prev tokens");
        }
        CheckKernel(hy4_dfly_slot_prep_batch(
                        dfly_xn_, token_embd_.data, TypeCode(token_embd_.type),
                        config_.vocab_size, dfly_corr_hnorm_.as<float>(),
                        dfly_corr_enorm_.as<float>(), dfly_prev_tokens_,
                        nullptr, na, dfly_block_, slot_k, hidden,
                        config_.rms_eps, dfly_hs_batch_, dfly_cat_batch_, s),
                    "dfly tree slot prep");
        bool swiglu_done = false;
        if (swiglu_ok) {
          swiglu_done =
              hy4_gemv_swiglu(static_cast<int>(corr_gate.type), corr_gate.data,
                              corr_up.data, dfly_cat_batch_, dfly_ffc_, hidden,
                              2u * hidden, 0.0F, na, gemv_scratch_, s) == 0;
        }
        if (!swiglu_done) {
          if (s != nullptr) return false;
          DenseMatmulN(corr_gate, dfly_cat_batch_, dfly_ffa_, hidden, na,
                       2u * hidden);
          DenseMatmulN(corr_up, dfly_cat_batch_, dfly_ffb_, hidden, na,
                       2u * hidden);
          CheckKernel(hy4_swiglu_clamp(
                          dfly_ffa_, dfly_ffb_, dfly_ffc_,
                          static_cast<std::uint64_t>(na) * hidden,
                          std::numeric_limits<float>::infinity()),
                      "dfly tree corr swiglu");
        }
        if (use_lc) {
          bool down_done = false;
          if (lc_down_ok) {
            down_done =
                hy4_gemv(static_cast<int>(dfly_lc_down_.type),
                         dfly_lc_down_.data, dfly_ffc_, dfly_lc_low_,
                         dfly_lc_rank_, hidden, na, gemv_scratch_, s) == 0;
          }
          if (!down_done) {
            if (s != nullptr) return false;
            DenseMatmulN(dfly_lc_down_, dfly_ffc_, dfly_lc_low_, dfly_lc_rank_,
                         na, hidden);
          }
        } else if (dfly_logit_corr_) {
          if (hipMemcpyAsync(
                  dfly_hk_batch_, dfly_hs_batch_,
                  static_cast<std::size_t>(na) * hidden * sizeof(float),
                  hipMemcpyDeviceToDevice, s) != hipSuccess) {
            return false;
          }
        } else {
          bool add_done = false;
          if (add_ok) {
            add_done =
                hy4_gemv_add(static_cast<int>(corr_down.type), corr_down.data,
                             dfly_ffc_, dfly_hs_batch_, dfly_hk_batch_, hidden,
                             hidden, na, gemv_scratch_, s) == 0;
          }
          if (!add_done) {
            if (s != nullptr) return false;
            DenseMatmulN(corr_down, dfly_ffc_, dfly_hk_batch_, hidden, na,
                         hidden);
            CheckKernel(hy4_add_rows(dfly_hk_batch_, dfly_hs_batch_,
                                     static_cast<std::uint64_t>(na) * hidden),
                        "dfly tree corr add");
          }
        }
        return true;
      };
      if (!fuse_slot && !local_fast_slot) {
        if (!run_slot_corr(nullptr)) {
          throw std::runtime_error("dfly tree slot prep failed");
        }
      }
      if (local_fast_slot) {
        // Step 39 Track 1: Rank-0 local single-D2H head slot. No AllReduce.
        EnsureTreeScratch();
        EnsureHeadTpScratch(na + 4u);
        const bool top4_root =
            sampled_tree && k == 1u && na == 1u &&
            (use_lc ? lc_head_ok
                    : HeadTop2Supports(head.type, head_rows, na, hidden));
        const std::uint32_t head_floats = top4_root ? 16u : 8u;
        const std::uint32_t conf_words =
            (conf_active && (k == 1u || !no_conf)) ? na : 0u;
        float* tail = head_tp_buf_ + head_floats * na;
        const DeviceTensor lc_local =
            use_lc ? DflyLcOutLocal(lc_out, head_rows, false) : DeviceTensor{};
        const int lc_type = use_lc ? DflyLcOutTypeCode(lc_out.type) : 0;
        auto run_slot_local = [&](hipStream_t s) -> bool {
          if (!run_slot_corr(s)) return false;
          if (use_lc) {
            if (!DflyLcScaleAndConf(
                    s_scale, dfly_hs_batch_, tail,
                    (lc_conf && conf_words > 0u) ? 1 : 0, na, s)) {
              return false;
            }
            if (!lc_conf && legacy_conf && conf_words > 0u) {
              DenseMatmulN(dfly_conf_w_, dfly_hs_batch_, tail, 1u, na, hidden,
                           nullptr, nullptr, s);
            }
            if (top4_root) {
              if (hy4_dfly21_lc_top4(
                      lc_type, lc_local.data, dfly_lc_low_,
                      dfly_lc_base_logits_, static_cast<std::uint32_t>(k - 1u),
                      nullptr, head_rows, na, dfly_lc_rank_, nullptr, nullptr,
                      head_tp_buf_, 0u, s) != 0) {
                if (s != nullptr) return false;
                throw std::runtime_error("hy4_dfly21_lc_top4 local failed");
              }
            } else if (hy4_dfly21_lc_top2(
                           lc_type, lc_local.data, dfly_lc_low_,
                           dfly_lc_base_logits_,
                           static_cast<std::uint32_t>(k - 1u), nullptr,
                           head_rows, na, dfly_lc_rank_, nullptr, nullptr,
                           nullptr, nullptr, head_tp_buf_, 0u, s) != 0) {
              if (s != nullptr) return false;
              throw std::runtime_error("hy4_dfly21_lc_top2 local failed");
            }
          } else {
            if (top4_root) {
              if (hy4_head_top4(static_cast<int>(head.type), head.data,
                                dfly_hk_batch_, head_rows, na, hidden, nullptr,
                                nullptr, head_tp_buf_, 0u, s) != 0) {
                if (s != nullptr) return false;
                throw std::runtime_error("hy4_head_top4 local failed");
              }
            } else {
              if (hy4_head_top2(static_cast<int>(head.type), head.data,
                                dfly_hk_batch_, head_rows, na, hidden, nullptr,
                                nullptr, nullptr, nullptr, head_tp_buf_, 0u,
                                s) != 0) {
                if (s != nullptr) return false;
                throw std::runtime_error("hy4_head_top2 local failed");
              }
            }
            if (legacy_conf && conf_words > 0u) {
              DenseMatmulN(dfly_conf_w_, dfly_hk_batch_, tail, 1u, na, hidden,
                           nullptr, nullptr, s);
            }
          }
          return true;
        };
        const bool graph_slot_local =
            Step36DflyGraphEnabled() && dfly_prev_pinned_ != nullptr &&
            ctx.step6_dfly && ctx.dfly_gemv && swiglu_ok &&
            (use_lc ? lc_down_ok : add_ok) && na <= kMaxTreeFrontier &&
            (lc_conf || !conf_active ||
             dfly_conf_w_.type == GgmlType::kQ8_0 ||
             dfly_conf_w_.type == GgmlType::kQ4_K ||
             dfly_conf_w_.type == GgmlType::kQ6_K);
        bool slot_done = false;
        if (graph_slot_local) {
          auto mix = [](std::uint64_t h, std::uint64_t v) {
            return h ^ (v + 0x9e3779b97f4a7c15ULL + (h << 6u) + (h >> 2u));
          };
          std::uint32_t scale_bits = 0u;
          std::memcpy(&scale_bits, &s_scale, sizeof(scale_bits));
          std::uint64_t slot_key = 0x53394c4f545f4b32ULL;
          slot_key = mix(slot_key, r0_local_slots ? 1u : 0u);
          slot_key = mix(slot_key, k);
          slot_key = mix(slot_key, slot_k);
          slot_key = mix(slot_key, na);
          slot_key = mix(slot_key, top4_root ? 1u : 0u);
          slot_key = mix(slot_key, head_floats);
          slot_key = mix(slot_key, conf_words);
          slot_key = mix(slot_key, use_lc ? 1u : 0u);
          slot_key = mix(slot_key, lc_conf ? 1u : 0u);
          slot_key = mix(slot_key, legacy_conf ? 1u : 0u);
          slot_key = mix(slot_key, conf_active ? 1u : 0u);
          slot_key = mix(slot_key, scale_bits);
          slot_key = mix(slot_key, head_rows);
          slot_key = mix(slot_key, static_cast<std::uint32_t>(corr_gate.type));
          slot_key = mix(
              slot_key, static_cast<std::uint32_t>(use_lc ? dfly_lc_down_.type
                                                          : corr_down.type));
          slot_key = mix(slot_key,
                         static_cast<std::uint32_t>(use_lc ? lc_out.type
                                                           : head.type));
          slot_key = mix(slot_key,
                         reinterpret_cast<std::uintptr_t>(use_lc ? lc_out.data
                                                                 : head.data));
          slot_key = mix(slot_key,
                         reinterpret_cast<std::uintptr_t>(corr_gate.data));
          slot_key = mix(slot_key, reinterpret_cast<std::uintptr_t>(
                                       use_lc ? dfly_lc_down_.data
                                              : corr_down.data));
          slot_key = mix(
              slot_key, reinterpret_cast<std::uintptr_t>(dfly_lc_base_logits_));
          slot_key = mix(slot_key,
                         reinterpret_cast<std::uintptr_t>(dfly_lc_low_));
          slot_key = mix(slot_key,
                         reinterpret_cast<std::uintptr_t>(dfly_conf_w_.data));
          slot_key = mix(slot_key,
                         reinterpret_cast<std::uintptr_t>(token_embd_.data));
          slot_key = mix(slot_key,
                         reinterpret_cast<std::uintptr_t>(head_tp_buf_));
          slot_key = mix(slot_key,
                         reinterpret_cast<std::uintptr_t>(dfly_tree_pinned_));
          slot_key = mix(slot_key,
                         reinterpret_cast<std::uintptr_t>(dfly_prev_pinned_));
          slot_done = RunOrCaptureDflyGraph(slot_key, run_slot_local);
        } else {
          slot_done = run_slot_local(nullptr);
        }
        if (!slot_done) {
          throw std::runtime_error("dfly tree local slot chain failed");
        }
        Check(hipMemcpy(dfly_tree_pinned_, head_tp_buf_,
                        (head_floats * na + conf_words) * sizeof(float),
                        hipMemcpyDeviceToHost),
              "dfly tree local host");
        const float* tail_host = dfly_tree_pinned_ + head_floats * na;
        for (std::uint32_t j = 0u; j < conf_words && j < na; ++j) {
          conf_host[j] = tail_host[j];
        }
        auto dec = [](float f, std::int32_t off) -> std::int32_t {
          return f >= 0.0F ? static_cast<std::int32_t>(f + 0.5F) + off : -1;
        };
        const float* tp = dfly_tree_pinned_;
        if (top4_root) {
          for (std::uint32_t t = 0u; t < na; ++t) {
            val1[t] = tp[0u * na + t];
            idx1[t] = dec(tp[1u * na + t], 0);
            val2[t] = tp[2u * na + t];
            idx2[t] = dec(tp[3u * na + t], 0);
            val3[t] = tp[4u * na + t];
            idx3[t] = dec(tp[5u * na + t], 0);
            val4[t] = tp[6u * na + t];
            idx4[t] = dec(tp[7u * na + t], 0);
          }
        } else {
          for (std::uint32_t t = 0u; t < na; ++t) {
            val1[t] = tp[0u * na + t];
            idx1[t] = dec(tp[1u * na + t], 0);
            val2[t] = tp[2u * na + t];
            idx2[t] = dec(tp[3u * na + t], 0);
          }
        }
        if (k == 1u) {
          k1_anchor_verified = true;
          sync_pld_mode = r0_pld_mode;
          sync_pld_len = r0_pld_len;
          for (std::uint32_t pi = 0u; pi < sync_pld_len; ++pi) {
            sync_pld_toks[pi] = r0_pld_toks[pi];
          }
          if (BuildPldBypassTree(anchor, sync_pld_mode, sync_pld_len,
                                 sync_pld_toks, tree)) {
            if (out_pld_bypass != nullptr) *out_pld_bypass = true;
            break;
          }
        }
        for (std::uint32_t j = 0u; j < na; ++j) {
          float a = frontier[j].path_accept;
          if (!no_conf && conf_active) {
            a *= 1.0F / (1.0F + std::exp(-(conf_host[j] + dfly_conf_b_)));
            if (a < min_accept) continue;
          }
          surv.push_back({j, a});
        }
        if (surv.empty()) break;
      } else if (fuse_slot) {
        // Step 26 + Step 30 fix: 27 control words when syncing the tree
        // (26 legacy words + trailing root_max_gap), or 8 words when
        // !step13_tree_sync, so rank 0 authoritatively broadcasts
        // `/tmp/hy4-sampled-root-gap`.
        const std::uint32_t k1_extra = step13_tree_sync ? 27u : 8u;
        const std::uint32_t extra =
            (k == 1u) ? k1_extra : ((!no_conf && conf_active) ? na : 0u);
        EnsureHeadTpScratch(na + 4u);
        const std::uint32_t local_rows = head_rows / 2u;
        const std::size_t row_bytes = RowBytes(head.type, hidden);
        DeviceTensor local = head;
        local.data = static_cast<char*>(head.data) +
                     static_cast<std::size_t>(rank_) * local_rows * row_bytes;
        local.rows = local_rows;
        // Step 30 Track 2: a sampled root takes hy4_head_top4 on both shards
        // (16 floats of (value, id) pairs) instead of hy4_head_top2 (8). The
        // shape is a collective size, so it is decided by `sampled_tree`, which
        // the runner agreed with SyncRank0Flag before this cycle: an asymmetric
        // `/tmp/hy4-no-step30-sampled-tree` can never desync the two ranks.
        const bool top4_root =
            sampled_tree && k == 1u && na == 1u &&
            (use_lc ? lc_head_ok
                    : HeadTop2Supports(local.type, local_rows, na, hidden));
        const std::uint32_t head_floats = top4_root ? 16u : 8u;
        float* tail = head_tp_buf_ + head_floats * na;
        float* ctrl_pin =
            dfly_tree_pinned_ + 8u * kMaxTreeFrontier + kMaxTreeFrontier;
        if (k == 1u) {
          if (rank_ == 0u) {
            const std::uint32_t desired_next_mode =
                QueryRank0DesiredLocalDflyMode();
            const std::uint32_t ctrl_flags =
                (no_conf ? 1u : 0u) | (moe_prune_on ? 2u : 0u) |
                (sam_graft_on ? 16u : 0u) |
                ((desired_next_mode + 1u) << 2u);
            ctrl_pin[0] = min_accept;
            ctrl_pin[1] = static_cast<float>(ctrl_flags);
            ctrl_pin[2] = static_cast<float>(max_tree_nodes);
            ctrl_pin[3] = static_cast<float>(max_frontier);
            ctrl_pin[4] = branch_max_gap;
            ctrl_pin[5] = branch_min_accept;
            if (step13_tree_sync) {
              ctrl_pin[6] = k1_tok_sig;
              ctrl_pin[7] = 0.0F;
              ctrl_pin[8] = static_cast<float>(r0_pld_mode);
              ctrl_pin[9] = static_cast<float>(r0_pld_len);
              for (std::uint32_t pi = 0u; pi < kMaxPldChain; ++pi) {
                ctrl_pin[10u + pi] = static_cast<float>(r0_pld_toks[pi]);
              }
              ctrl_pin[10u + kMaxPldChain] = root_max_gap;
            } else {
              ctrl_pin[6] = root_max_gap;
            }
          } else if (step13_tree_sync) {
            for (std::uint32_t c = 0u; c < k1_extra; ++c) ctrl_pin[c] = 0.0F;
            ctrl_pin[8] = k1_tok_sig;
          }
        }
        const bool step_conf =
            k == 1u ? conf_active : (!no_conf && conf_active);
        const DeviceTensor lc_local =
            use_lc ? DflyLcOutLocal(lc_out, head_rows, true) : DeviceTensor{};
        const int lc_type = use_lc ? DflyLcOutTypeCode(lc_out.type) : 0;
        auto run_slot = [&](hipStream_t s) -> bool {
          if (!run_slot_corr(s)) return false;
          if (use_lc) {
            if (!DflyLcScaleAndConf(
                    s_scale, dfly_hs_batch_, tail,
                    (lc_conf && step_conf) ? (rank_ == 0u ? 1 : 2) : 0, na,
                    s)) {
              return false;
            }
            if (!lc_conf) {
              if (legacy_conf && step_conf) {
                if (rank_ == 0u) {
                  DenseMatmulN(dfly_conf_w_, dfly_hs_batch_, tail, 1u, na,
                               hidden, nullptr, nullptr, s);
                } else if (hipMemsetAsync(tail, 0, na * sizeof(float), s) !=
                           hipSuccess) {
                  return false;
                }
              } else if (k == 1u && rank_ == 0u) {
                if (hipMemsetAsync(tail, 0, sizeof(float), s) != hipSuccess) {
                  return false;
                }
              }
            }
            if (top4_root) {
              if (hy4_dfly21_lc_top4(
                      lc_type, lc_local.data, dfly_lc_low_,
                      dfly_lc_base_logits_, static_cast<std::uint32_t>(k - 1u),
                      nullptr, local_rows, na, dfly_lc_rank_, nullptr, nullptr,
                      head_tp_buf_, rank_, s) != 0) {
                if (s != nullptr) return false;
                throw std::runtime_error("hy4_dfly21_lc_top4 tp failed");
              }
            } else if (hy4_dfly21_lc_top2(
                           lc_type, lc_local.data, dfly_lc_low_,
                           dfly_lc_base_logits_,
                           static_cast<std::uint32_t>(k - 1u), nullptr,
                           local_rows, na, dfly_lc_rank_, nullptr, nullptr,
                           nullptr, nullptr, head_tp_buf_, rank_, s) != 0) {
              if (s != nullptr) return false;
              throw std::runtime_error("hy4_dfly21_lc_top2 tp failed");
            }
          } else {
            if (top4_root) {
              if (hy4_head_top4(static_cast<int>(local.type), local.data,
                                dfly_hk_batch_, local_rows, na, hidden, nullptr,
                                nullptr, head_tp_buf_, rank_, s) != 0) {
                if (s != nullptr) return false;
                throw std::runtime_error("hy4_head_top4 tp failed");
              }
            } else {
              if (hy4_head_top2(static_cast<int>(local.type), local.data,
                                dfly_hk_batch_, local_rows, na, hidden, nullptr,
                                nullptr, nullptr, nullptr, head_tp_buf_, rank_,
                                s) != 0) {
                if (s != nullptr) return false;
                throw std::runtime_error("hy4_head_top2 tp failed");
              }
            }
            if (k == 1u) {
              if (legacy_conf && rank_ == 0u) {
                DenseMatmulN(dfly_conf_w_, dfly_hk_batch_, tail, 1u, 1u, hidden,
                             nullptr, nullptr, s);
              } else if (rank_ == 0u) {
                if (hipMemsetAsync(tail, 0, sizeof(float), s) != hipSuccess) {
                  return false;
                }
              }
            } else if (extra > 0u) {
              if (legacy_conf && rank_ == 0u) {
                DenseMatmulN(dfly_conf_w_, dfly_hk_batch_, tail, 1u, na, hidden,
                             nullptr, nullptr, s);
              } else if (hipMemsetAsync(tail, 0, na * sizeof(float), s) !=
                         hipSuccess) {
                return false;
              }
            }
          }
          if (k == 1u) {
            if (rank_ == 0u) {
              if (hipMemcpyAsync(tail + 1, ctrl_pin,
                                 (k1_extra - 1u) * sizeof(float),
                                 hipMemcpyHostToDevice, s) != hipSuccess) {
                return false;
              }
            } else if (step13_tree_sync) {
              if (hipMemcpyAsync(tail, ctrl_pin, k1_extra * sizeof(float),
                                 hipMemcpyHostToDevice, s) != hipSuccess) {
                return false;
              }
            } else if (hipMemsetAsync(tail, 0, k1_extra * sizeof(float), s) !=
                       hipSuccess) {
              return false;
            }
          }
          return true;
        };
        const bool graph_slot =
            Step36DflyGraphEnabled() && dfly_prev_pinned_ != nullptr &&
            ctx.step6_dfly && ctx.dfly_gemv && swiglu_ok &&
            (use_lc ? lc_down_ok : add_ok) && na <= kMaxTreeFrontier &&
            (lc_conf || !conf_active ||
             dfly_conf_w_.type == GgmlType::kQ8_0 ||
             dfly_conf_w_.type == GgmlType::kQ4_K ||
             dfly_conf_w_.type == GgmlType::kQ6_K);
        bool slot_done = false;
        hipStream_t slot_exec_stream = nullptr;
        if (graph_slot) {
          auto mix = [](std::uint64_t h, std::uint64_t v) {
            return h ^ (v + 0x9e3779b97f4a7c15ULL + (h << 6u) + (h >> 2u));
          };
          std::uint32_t scale_bits = 0u;
          std::memcpy(&scale_bits, &s_scale, sizeof(scale_bits));
          std::uint64_t slot_key = 0x53364c4f545f4b32ULL;
          slot_key = mix(slot_key, k);
          slot_key = mix(slot_key, slot_k);
          slot_key = mix(slot_key, na);
          slot_key = mix(slot_key, top4_root ? 1u : 0u);
          slot_key = mix(slot_key, extra);
          slot_key = mix(slot_key, step13_tree_sync ? 1u : 0u);
          slot_key = mix(slot_key, use_lc ? 1u : 0u);
          slot_key = mix(slot_key, lc_conf ? 1u : 0u);
          slot_key = mix(slot_key, conf_active ? 1u : 0u);
          slot_key = mix(slot_key, scale_bits);
          slot_key = mix(slot_key, rank_);
          slot_key = mix(slot_key, local_rows);
          slot_key = mix(slot_key, static_cast<std::uint32_t>(corr_gate.type));
          slot_key = mix(
              slot_key, static_cast<std::uint32_t>(use_lc ? dfly_lc_down_.type
                                                          : corr_down.type));
          slot_key = mix(slot_key,
                         static_cast<std::uint32_t>(use_lc ? lc_out.type
                                                           : head.type));
          slot_key = mix(slot_key,
                         reinterpret_cast<std::uintptr_t>(use_lc ? lc_out.data
                                                                 : head.data));
          slot_key = mix(slot_key,
                         reinterpret_cast<std::uintptr_t>(corr_gate.data));
          slot_key = mix(slot_key, reinterpret_cast<std::uintptr_t>(
                                       use_lc ? dfly_lc_down_.data
                                              : corr_down.data));
          slot_key = mix(
              slot_key, reinterpret_cast<std::uintptr_t>(dfly_lc_base_logits_));
          slot_key = mix(slot_key,
                         reinterpret_cast<std::uintptr_t>(dfly_lc_low_));
          slot_key = mix(slot_key,
                         reinterpret_cast<std::uintptr_t>(dfly_conf_w_.data));
          slot_key = mix(slot_key,
                         reinterpret_cast<std::uintptr_t>(token_embd_.data));
          slot_key = mix(slot_key,
                         reinterpret_cast<std::uintptr_t>(head_tp_buf_));
          slot_key = mix(slot_key,
                         reinterpret_cast<std::uintptr_t>(dfly_tree_pinned_));
          slot_key = mix(slot_key,
                         reinterpret_cast<std::uintptr_t>(dfly_prev_pinned_));
          slot_done =
              RunOrCaptureDflyGraph(slot_key, run_slot, &slot_exec_stream);
        } else {
          slot_done = run_slot(nullptr);
        }
        if (!slot_done) {
          throw std::runtime_error("dfly tree slot chain failed");
        }
        AllReduceDeviceToPinnedHost(head_tp_buf_, dfly_tree_pinned_,
                                    head_floats * na + extra, kArLogits,
                                    slot_exec_stream,
                                    "dfly tree fused host");
        const float* tail_host = dfly_tree_pinned_ + head_floats * na;
        if (k == 1u) {
          conf_host[0] = tail_host[0];
          min_accept = tail_host[1];
          {
            const std::uint32_t cf =
                tail_host[2] >= 0.0F
                    ? static_cast<std::uint32_t>(tail_host[2] + 0.5F)
                    : 0u;
            no_conf = (cf & 1u) != 0u;
            moe_prune_on = (cf & 2u) != 0u;
            sam_graft_on = (cf & 16u) != 0u;
            const std::uint32_t dm = (cf >> 2u) & 3u;
            if (dm != 0u && out_next_local_mode != nullptr) {
              *out_next_local_mode =
                  std::min<std::uint32_t>(2u, dm - 1u);
            }
          }
          max_tree_nodes = std::max<std::uint32_t>(
              2u,
              std::min<std::uint32_t>(
                  kMaxTreeNodes, static_cast<std::uint32_t>(tail_host[3] + 0.5F)));
          max_frontier = std::max<std::uint32_t>(
              1u,
              std::min<std::uint32_t>(
                  kMaxTreeFrontier,
                  static_cast<std::uint32_t>(tail_host[4] + 0.5F)));
          branch_max_gap = std::max(0.0F, tail_host[5]);
          branch_min_accept = std::max(0.0F, std::min(1.0F, tail_host[6]));
          root_max_gap = std::max(
              0.0F, tail_host[step13_tree_sync ? (11u + kMaxPldChain) : 7u]);
          if (step13_tree_sync) {
            const int a0 =
                tail_host[7] >= 0.0F ? static_cast<int>(tail_host[7] + 0.5F) : -1;
            const int a1 =
                tail_host[8] >= 0.0F ? static_cast<int>(tail_host[8] + 0.5F) : -2;
            k1_anchor_verified = (a0 == a1 && a0 >= 0);
            sync_pld_mode = tail_host[9] >= 0.0F
                                ? static_cast<std::uint32_t>(tail_host[9] + 0.5F)
                                : 0u;
            sync_pld_len = std::min<std::uint32_t>(
                kMaxPldChain, tail_host[10] >= 0.0F
                                  ? static_cast<std::uint32_t>(
                                        tail_host[10] + 0.5F)
                                  : 0u);
            for (std::uint32_t pi = 0u; pi < sync_pld_len; ++pi) {
              sync_pld_toks[pi] =
                  tail_host[11u + pi] >= 0.0F
                      ? static_cast<int>(tail_host[11u + pi] + 0.5F)
                      : 0;
            }
            if (k1_anchor_verified &&
                BuildPldBypassTree(anchor, sync_pld_mode, sync_pld_len,
                                   sync_pld_toks, tree)) {
              if (out_pld_bypass != nullptr) *out_pld_bypass = true;
              break;
            }
          }
        } else if (extra > 0u) {
          for (std::uint32_t j = 0u; j < na; ++j) conf_host[j] = tail_host[j];
        }
        for (std::uint32_t j = 0u; j < na; ++j) {
          float a = frontier[j].path_accept;
          if (!no_conf && conf_active) {
            a *= 1.0F / (1.0F + std::exp(-(conf_host[j] + dfly_conf_b_)));
            if (a < min_accept) continue;
          }
          surv.push_back({j, a});
        }
        if (surv.empty()) break;
        auto dec = [](float f, std::int32_t off) -> std::int32_t {
          return f >= 0.0F ? static_cast<std::int32_t>(f + 0.5F) + off : -1;
        };
        const float* tp = dfly_tree_pinned_;
        if (top4_root) {
          // Step 30 Track 2: merge the two Top-4 shards into one exact Top-4.
          // Rank 0's ids live in [0, local_rows), rank 1's in
          // [local_rows, head_rows), so an id can never collide across shards;
          // duplicates inside a shard are dropped and ties break on the lower
          // id, which keeps the merge deterministic on both ranks.
          for (std::uint32_t t = 0u; t < na; ++t) {
            std::vector<std::pair<float, std::int32_t>> cand;
            cand.reserve(8u);
            for (std::uint32_t s = 0u; s < 4u; ++s) {
              const float v0 = tp[(2u * s) * na + t];
              const float i0f = tp[(2u * s + 1u) * na + t];
              if (i0f >= 0.0F) {
                cand.emplace_back(v0, static_cast<std::int32_t>(i0f + 0.5F));
              }
              const float v1 = tp[(8u + 2u * s) * na + t];
              const float i1f = tp[(8u + 2u * s + 1u) * na + t];
              if (i1f >= 0.0F) {
                cand.emplace_back(
                    v1, static_cast<std::int32_t>(i1f + 0.5F) +
                            static_cast<std::int32_t>(local_rows));
              }
            }
            std::sort(cand.begin(), cand.end(),
                      [](const std::pair<float, std::int32_t>& a,
                         const std::pair<float, std::int32_t>& b) {
                        if (a.first != b.first) return a.first > b.first;
                        return a.second < b.second;
                      });
            std::vector<std::pair<float, std::int32_t>> top;
            top.reserve(4u);
            for (const auto& c : cand) {
              bool dup = false;
              for (const auto& q : top) {
                if (q.second == c.second) {
                  dup = true;
                  break;
                }
              }
              if (dup) continue;
              top.push_back(c);
              if (top.size() == 4u) break;
            }
            const auto slot_idx = [&](std::uint32_t s) -> std::int32_t {
              return s < top.size() ? top[s].second : -1;
            };
            const auto slot_val = [&](std::uint32_t s) -> float {
              return s < top.size()
                         ? top[s].first
                         : -std::numeric_limits<float>::infinity();
            };
            idx1[t] = slot_idx(0u);
            val1[t] = slot_val(0u);
            idx2[t] = slot_idx(1u);
            val2[t] = slot_val(1u);
            idx3[t] = slot_idx(2u);
            val3[t] = slot_val(2u);
            idx4[t] = slot_idx(3u);
            val4[t] = slot_val(3u);
          }
        } else {
          for (std::uint32_t t = 0u; t < na; ++t) {
            float v1 = -std::numeric_limits<float>::infinity();
            float v2 = -std::numeric_limits<float>::infinity();
            std::int32_t i1 = -1;
            std::int32_t i2 = -1;
            Top2HostMerge(v1, i1, v2, i2, tp[0u * na + t],
                          dec(tp[1u * na + t], 0));
            Top2HostMerge(v1, i1, v2, i2, tp[2u * na + t],
                          dec(tp[3u * na + t], 0));
            Top2HostMerge(v1, i1, v2, i2, tp[4u * na + t],
                          dec(tp[5u * na + t],
                              static_cast<std::int32_t>(local_rows)));
            Top2HostMerge(v1, i1, v2, i2, tp[6u * na + t],
                          dec(tp[7u * na + t],
                              static_cast<std::int32_t>(local_rows)));
            idx1[t] = i1;
            val1[t] = v1;
            idx2[t] = i2;
            val2[t] = v2;
          }
        }
      } else {
        const bool need_conf = (k == 1u && tp_dfly_head)
                                   ? conf_active
                                   : (!no_conf && conf_active);
        if (use_lc) {
          if (lc_conf && need_conf) {
            DflyLcScaleAndConf(s_scale, dfly_hs_batch_, dfly_conf_batch_,
                               (tp_dfly_head && rank_ != 0u) ? 2 : 1, na);
          } else {
            DflyLcScaleAndConf(s_scale, dfly_hs_batch_, dfly_conf_batch_, 0,
                               na);
          }
        }
        if (k == 1u && tp_dfly_head) {
          if (!lc_conf || !need_conf) {
            if (legacy_conf && rank_ == 0u) {
              DenseMatmulN(dfly_conf_w_,
                           use_lc ? dfly_hs_batch_ : dfly_hk_batch_,
                           dfly_conf_batch_, 1u, 1u, hidden);
            } else if (rank_ == 0u) {
              Check(hipMemsetAsync(dfly_conf_batch_, 0, sizeof(float), nullptr),
                    "dfly tree conf0 zero");
            }
          }
          if (rank_ == 0u) {
            const std::uint32_t desired_next_mode =
                QueryRank0DesiredLocalDflyMode();
            const std::uint32_t ctrl_flags =
                (no_conf ? 1u : 0u) | (moe_prune_on ? 2u : 0u) |
                (sam_graft_on ? 16u : 0u) |
                ((desired_next_mode + 1u) << 2u);
            const float ctrl[7] = {
                min_accept,
                static_cast<float>(ctrl_flags),
                static_cast<float>(max_tree_nodes),
                static_cast<float>(max_frontier),
                branch_max_gap,
                branch_min_accept,
                root_max_gap};
            Check(hipMemcpy(dfly_conf_batch_ + 1, ctrl, sizeof(ctrl),
                            hipMemcpyHostToDevice),
                  "dfly tree ctrl upload");
          } else {
            Check(hipMemsetAsync(dfly_conf_batch_, 0, 8u * sizeof(float),
                                 nullptr),
                  "dfly tree ctrl clear");
          }
          AllReduce(dfly_conf_batch_, 8u, kArSync);
          Check(hipMemcpy(conf_host.data(), dfly_conf_batch_, 8u * sizeof(float),
                          hipMemcpyDeviceToHost),
                "dfly tree ctrl host");
          min_accept = conf_host[1];
          {
            const std::uint32_t cf =
                conf_host[2] >= 0.0F
                    ? static_cast<std::uint32_t>(conf_host[2] + 0.5F)
                    : 0u;
            no_conf = (cf & 1u) != 0u;
            moe_prune_on = (cf & 2u) != 0u;
            sam_graft_on = (cf & 16u) != 0u;
            const std::uint32_t dm = (cf >> 2u) & 3u;
            if (dm != 0u && out_next_local_mode != nullptr) {
              *out_next_local_mode =
                  std::min<std::uint32_t>(2u, dm - 1u);
            }
          }
          max_tree_nodes = std::max<std::uint32_t>(
              2u, std::min<std::uint32_t>(
                      kMaxTreeNodes, static_cast<std::uint32_t>(conf_host[3] + 0.5F)));
          max_frontier = std::max<std::uint32_t>(
              1u, std::min<std::uint32_t>(
                      kMaxTreeFrontier,
                      static_cast<std::uint32_t>(conf_host[4] + 0.5F)));
          branch_max_gap = std::max(0.0F, conf_host[5]);
          branch_min_accept = std::max(0.0F, std::min(1.0F, conf_host[6]));
          root_max_gap = std::max(0.0F, conf_host[7]);
        } else if (!no_conf && conf_active) {
          if (!lc_conf) {
            if (!tp_dfly_head || rank_ == 0u) {
              DenseMatmulN(dfly_conf_w_,
                           use_lc ? dfly_hs_batch_ : dfly_hk_batch_,
                           dfly_conf_batch_, 1u, na, hidden);
            } else {
              Check(hipMemsetAsync(dfly_conf_batch_, 0, na * sizeof(float),
                                   nullptr),
                    "dfly tree conf clear");
            }
          }
          if (tp_dfly_head) AllReduce(dfly_conf_batch_, na, kArSync);
          Check(hipMemcpy(conf_host.data(), dfly_conf_batch_, na * sizeof(float),
                          hipMemcpyDeviceToHost),
                "dfly tree conf host");
        }

        if (k == 1u && r0_local_slots && k1_anchor_verified &&
            BuildPldBypassTree(anchor, sync_pld_mode, sync_pld_len,
                               sync_pld_toks, tree)) {
          if (out_pld_bypass != nullptr) *out_pld_bypass = true;
          break;
        }
        for (std::uint32_t j = 0u; j < na; ++j) {
          float a = frontier[j].path_accept;
          if (!no_conf && conf_active) {
            a *= 1.0F / (1.0F + std::exp(-(conf_host[j] + dfly_conf_b_)));
            if (a < min_accept) continue;
          }
          surv.push_back({j, a});
        }
        if (surv.empty()) break;

        if (use_lc) {
          if (sampled_tree && k == 1u && !tp_dfly_head) {
            std::vector<std::int32_t> t4_idx(4u * kMaxTreeNodes, -1);
            std::vector<float> t4_val(4u * kMaxTreeNodes, 0.0F);
            if (DflyLcTop4Rows(lc_out, head_rows, na,
                               static_cast<std::uint32_t>(k - 1u), nullptr,
                               &t4_idx, &t4_val)) {
              for (std::uint32_t t = 0u; t < na; ++t) {
                idx1[t] = t4_idx[0u * na + t];
                val1[t] = t4_val[0u * na + t];
                idx2[t] = t4_idx[1u * na + t];
                val2[t] = t4_val[1u * na + t];
                idx3[t] = t4_idx[2u * na + t];
                val3[t] = t4_val[2u * na + t];
                idx4[t] = t4_idx[3u * na + t];
                val4[t] = t4_val[3u * na + t];
              }
            } else {
              DflyLcTop2Rows(lc_out, head_rows, tp_dfly_head, na,
                             static_cast<std::uint32_t>(k - 1u), nullptr,
                             idx1.data(), val1.data(), idx2.data(),
                             val2.data());
            }
          } else {
            DflyLcTop2Rows(lc_out, head_rows, tp_dfly_head, na,
                           static_cast<std::uint32_t>(k - 1u), nullptr,
                           idx1.data(), val1.data(), idx2.data(),
                           val2.data());
          }
        } else if (sampled_tree && k == 1u && !tp_dfly_head) {
          // Step 30 Track 2 single-GPU sampled root: the drafter head is
          // replicated on every rank, so a full-head Top-4 needs no
          // collective. If the kernel cannot take this shape the Top-2 rows
          // below stand in unchanged.
          std::vector<std::int32_t> t4_idx(4u * kMaxTreeNodes, -1);
          std::vector<float> t4_val(4u * kMaxTreeNodes, 0.0F);
          if (HeadTop4Rows(head, dfly_hk_batch_, head_rows, na, hidden, &t4_idx,
                           &t4_val)) {
            for (std::uint32_t t = 0u; t < na; ++t) {
              idx1[t] = t4_idx[0u * na + t];
              val1[t] = t4_val[0u * na + t];
              idx2[t] = t4_idx[1u * na + t];
              val2[t] = t4_val[1u * na + t];
              idx3[t] = t4_idx[2u * na + t];
              val3[t] = t4_val[2u * na + t];
              idx4[t] = t4_idx[3u * na + t];
              val4[t] = t4_val[3u * na + t];
            }
          } else {
            HeadTop2Rows(head, dfly_hk_batch_, dfly_logits_batch_, head_rows,
                         na, hidden, idx1.data(), val1.data(), idx2.data(),
                         val2.data(), tp_dfly_head);
          }
        } else {
          HeadTop2Rows(head, dfly_hk_batch_, dfly_logits_batch_, head_rows, na,
                       hidden, idx1.data(), val1.data(), idx2.data(),
                       val2.data(), tp_dfly_head);
        }
      }

      std::sort(surv.begin(), surv.end(), [](const Survivor& a, const Survivor& b) {
        if (a.accept != b.accept) return a.accept > b.accept;
        return a.fidx < b.fidx;
      });
      std::vector<FrontierNode> next_frontier;
      next_frontier.reserve(max_frontier);
      struct SecCand {
        std::uint32_t parent_node;
        int tok2;
        float gap;
        float branch_accept;
        std::uint32_t fidx;
      };
      std::vector<SecCand> secs;
      for (const auto& sv : surv) {
        if (tree->tokens.size() >= max_tree_nodes) break;
        const std::uint32_t j = sv.fidx;
        const std::uint32_t parent = frontier[j].node_idx;
        const int t1 = idx1[j];
        if (t1 < 0) continue;
        const std::uint32_t c1 =
            static_cast<std::uint32_t>(tree->tokens.size());
        tree->tokens.push_back(t1);
        tree->parents.push_back(static_cast<std::int32_t>(parent));
        node_primary.push_back(1u);
        node_score.push_back(sv.accept);
        if (next_frontier.size() < max_frontier) {
          next_frontier.push_back({c1, t1, sv.accept});
        }
        const int t2 = idx2[j];
        const float gap = val1[j] - val2[j];
        if (t2 >= 0 && t2 != t1 && gap <= branch_max_gap &&
            sv.accept >= branch_min_accept) {
          if (moe_prune_on) {
            const float p2 =
                1.0F / (1.0F + std::exp(std::max(0.0F, gap)));
            const float br_acc = sv.accept * p2;
            const float ev_thr = min_ev + (k >= 3u ? 0.04F : 0.0F);
            if (br_acc >= ev_thr) {
              secs.push_back({parent, t2, gap, br_acc, j});
            }
          } else {
            const float w2 = std::exp(-std::max(0.0F, gap));
            secs.push_back({parent, t2, gap, sv.accept * w2, j});
          }
        }
        // Step 30 Track 2: the sampled root fans out to up to four distinct
        // children when root confidence passes `branch_min_accept` (matching
        // `t2` so a low custom `min_accept` can never drop `t2` while keeping
        // `t3`/`t4`). Deeper levels stay Top-2.
        if (sampled_tree && k == 1u && sv.accept >= branch_min_accept) {
          const std::int32_t more_idx[2] = {idx3[j], idx4[j]};
          const float more_val[2] = {val3[j], val4[j]};
          for (std::uint32_t c = 0u; c < 2u; ++c) {
            const int tx = more_idx[c];
            if (tx < 0 || tx == t1 || tx == t2) continue;
            if (c == 1u && tx == more_idx[0]) continue;
            const float g = val1[j] - more_val[c];
            if (!(g <= root_max_gap)) continue;
            secs.push_back(
                {parent, tx, g + 1.0e-4F * static_cast<float>(c),
                 sv.accept * std::exp(-std::max(0.0F, g)), j});
          }
        }
      }
      std::sort(secs.begin(), secs.end(),
                [](const SecCand& a, const SecCand& b) {
                  if (a.gap != b.gap) return a.gap < b.gap;
                  if (a.branch_accept != b.branch_accept) {
                    return a.branch_accept > b.branch_accept;
                  }
                  return a.fidx < b.fidx;
                });
      for (const auto& sc : secs) {
        if (tree->tokens.size() >= max_tree_nodes ||
            next_frontier.size() >= max_frontier) {
          break;
        }
        if (!sampled_tree && moe_prune_on && tree->tokens.size() == 8u) {
          if (!(sc.branch_accept >= (ema >= high_ema ? 0.20F : 0.25F) &&
                sc.gap <= 1.2F)) {
            continue;
          }
        }
        const std::uint32_t c2 =
            static_cast<std::uint32_t>(tree->tokens.size());
        tree->tokens.push_back(sc.tok2);
        tree->parents.push_back(static_cast<std::int32_t>(sc.parent_node));
        node_primary.push_back(0u);
        node_score.push_back(sc.branch_accept);
        next_frontier.push_back({c2, sc.tok2, sc.branch_accept});
      }
      frontier.swap(next_frontier);
    }
    if (k1_anchor_verified && sync_pld_mode == 1u && sync_pld_len > 0u) {
      if (sam_graft_on && !sampled_tree) {
        // Step 39 Track 2B: multi-slot hybrid tree grafting. DFly2.1 keeps its
        // primary chain, and the SAM continuation can branch from root 0 even
        // when DFly2.1 disagrees at the root.
        const std::uint32_t graft_budget = 3u;
        const std::uint32_t graft_mlen =
            r0_local_slots ? r0_pld_mlen : 5u;
        const int graft_alt_tok =
            r0_local_slots ? r0_pld_alt_tok : -1;
        const std::uint32_t graft_cap =
            r0_local_slots
                ? SampleUintFile("/tmp/hy4-step39-sam-graft-cap", 8u)
                : 8u;
        const std::uint32_t graft_max_nodes =
            std::min<std::uint32_t>(graft_cap, max_tree_nodes);
        if (node_primary.size() != tree->tokens.size()) {
          node_primary.resize(tree->tokens.size(), 1u);
          node_score.resize(tree->tokens.size(), 1.0F);
        }
        const std::uint32_t min_free =
            std::min<std::uint32_t>(2u, sync_pld_len);
        if (tree->tokens.size() >= graft_max_nodes ||
            tree->tokens.size() + min_free > graft_max_nodes) {
          const std::uint32_t evict_cap =
              std::min<std::uint32_t>(2u, graft_budget);
          for (std::uint32_t ev = 0u; ev < evict_cap; ++ev) {
            const std::uint32_t m =
                static_cast<std::uint32_t>(tree->tokens.size());
            if (m <= 1u) break;
            std::vector<std::uint32_t> depth(m, 0u);
            std::vector<std::uint8_t> has_child(m, 0u);
            for (std::uint32_t u = 1u; u < m; ++u) {
              const std::uint32_t p =
                  static_cast<std::uint32_t>(tree->parents[u]);
              depth[u] = depth[p] + 1u;
              if (p < m) has_child[p] = 1u;
            }
            std::int32_t best = -1;
            float best_score = 0.0F;
            std::uint32_t best_depth = 0u;
            for (std::uint32_t u = 1u; u < m; ++u) {
              if (node_primary[u] != 0u || has_child[u] != 0u) continue;
              const float sc = node_score[u];
              if (sc >= 0.42F) continue;
              if (best < 0 || sc < best_score ||
                  (sc == best_score &&
                   (depth[u] > best_depth ||
                    (depth[u] == best_depth &&
                     u > static_cast<std::uint32_t>(best))))) {
                best = static_cast<std::int32_t>(u);
                best_score = sc;
                best_depth = depth[u];
              }
            }
            if (best < 0) break;
            const std::uint32_t drop = static_cast<std::uint32_t>(best);
            std::vector<int> new_tokens;
            std::vector<std::int32_t> new_parents;
            std::vector<std::uint8_t> new_primary;
            std::vector<float> new_score;
            new_tokens.reserve(m - 1u);
            new_parents.reserve(m - 1u);
            new_primary.reserve(m - 1u);
            new_score.reserve(m - 1u);
            std::vector<std::uint32_t> remap(m, 0u);
            for (std::uint32_t u = 0u; u < m; ++u) {
              if (u == drop) continue;
              const std::uint32_t nu =
                  static_cast<std::uint32_t>(new_tokens.size());
              remap[u] = nu;
              new_tokens.push_back(tree->tokens[u]);
              if (u == 0u) {
                new_parents.push_back(-1);
              } else {
                const std::uint32_t old_p =
                    static_cast<std::uint32_t>(tree->parents[u]);
                new_parents.push_back(
                    static_cast<std::int32_t>(remap[old_p]));
              }
              new_primary.push_back(node_primary[u]);
              new_score.push_back(node_score[u]);
            }
            tree->tokens.swap(new_tokens);
            tree->parents.swap(new_parents);
            node_primary.swap(new_primary);
            node_score.swap(new_score);
          }
        }
        std::uint32_t cur_p = 0u;
        std::uint32_t grafted = 0u;
        const std::uint32_t lim =
            std::min<std::uint32_t>(count, sync_pld_len);
        for (std::uint32_t d = 0u; d < lim; ++d) {
          const int want_tok = sync_pld_toks[d];
          std::int32_t found = -1;
          for (std::uint32_t u = 1u; u < tree->tokens.size(); ++u) {
            if (tree->parents[u] == static_cast<std::int32_t>(cur_p) &&
                tree->tokens[u] == want_tok) {
              found = static_cast<std::int32_t>(u);
              break;
            }
          }
          if (found >= 0) {
            cur_p = static_cast<std::uint32_t>(found);
            continue;
          }
          if (tree->tokens.size() >= graft_max_nodes ||
              grafted >= graft_budget) {
            break;
          }
          const std::uint32_t nu =
              static_cast<std::uint32_t>(tree->tokens.size());
          tree->tokens.push_back(want_tok);
          tree->parents.push_back(static_cast<std::int32_t>(cur_p));
          node_primary.push_back(0u);
          node_score.push_back(0.0F);
          ++grafted;
          cur_p = nu;
        }
        if (graft_alt_tok >= 0 && graft_mlen >= 6u &&
            tree->tokens.size() < graft_max_nodes) {
          bool exists = false;
          for (std::uint32_t u = 1u; u < tree->tokens.size(); ++u) {
            if (tree->parents[u] == 0 && tree->tokens[u] == graft_alt_tok) {
              exists = true;
              break;
            }
          }
          if (!exists) {
            tree->tokens.push_back(graft_alt_tok);
            tree->parents.push_back(0);
            node_primary.push_back(0u);
            node_score.push_back(0.0F);
          }
        }
      } else {
        const std::uint32_t graft_cap =
            std::min<std::uint32_t>(8u, max_tree_nodes);
        if (tree->tokens.size() < graft_cap) {
          bool dfly_agrees_root = false;
          for (std::uint32_t u = 1u; u < tree->tokens.size(); ++u) {
            if (tree->parents[u] == 0 && tree->tokens[u] == sync_pld_toks[0]) {
              dfly_agrees_root = true;
              break;
            }
          }
          if (dfly_agrees_root) {
            std::uint32_t cur_p = 0u;
            const std::uint32_t lim =
                std::min<std::uint32_t>(count, sync_pld_len);
            for (std::uint32_t d = 0u; d < lim; ++d) {
              const int want_tok = sync_pld_toks[d];
              std::int32_t found = -1;
              for (std::uint32_t u = cur_p + 1u; u < tree->tokens.size(); ++u) {
                if (tree->parents[u] == static_cast<std::int32_t>(cur_p) &&
                    tree->tokens[u] == want_tok) {
                  found = static_cast<std::int32_t>(u);
                  break;
                }
              }
              if (found >= 0) {
                cur_p = static_cast<std::uint32_t>(found);
                continue;
              }
              if (tree->tokens.size() >= graft_cap) break;
              const std::uint32_t nu =
                  static_cast<std::uint32_t>(tree->tokens.size());
              tree->tokens.push_back(want_tok);
              tree->parents.push_back(static_cast<std::int32_t>(cur_p));
              cur_p = nu;
            }
          }
        }
      }
    }
    RebuildDraftTreeMeta(tree);
    if (out_tp_synced != nullptr) {
      *out_tp_synced = step13_tree_sync && all_steps_tp && k1_anchor_verified;
    }
    if (ctx.timing) {
      const auto t3 = std::chrono::steady_clock::now();
      const auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
      };
      std::fprintf(stderr,
                   "[dfly-tree] fuse=%.1f layers=%.1f slots=%.1f total=%.1fms "
                   "nodes=%zu depth=%u branch=%d\n",
                   ms(ctx.t0, ctx.t1), ms(ctx.t1, ctx.t2), ms(ctx.t2, t3),
                   ms(ctx.t0, t3), tree->tokens.size(), tree->max_depth,
                   tree->has_branch ? 1 : 0);
    }
    return true;
  }

bool Hy4Engine::Impl::DflyDraftBatch(std::span<State*> states, std::span<const int> anchors,
                      std::span<const std::uint32_t> counts,
                      std::span<std::vector<int>> drafts, float min_accept,
                      bool* out_tp_synced,
                      std::span<DraftTree>* out_trees,
                      bool sampled_micro_tree) {
    if (out_tp_synced != nullptr) *out_tp_synced = false;
    const std::uint32_t ns = static_cast<std::uint32_t>(states.size());
    const bool tree_out = out_trees != nullptr;
    if (!dfly_loaded_ || ns == 0 ||
        ns > (tree_out ? kMaxBatchTreeSessions : kDflyMaxSessions) ||
        anchors.size() != ns || counts.size() != ns ||
        (tree_out ? (out_trees->size() != ns || dfly_corr_attn_)
                  : (drafts.size() != ns))) {
      return false;
    }
    if (tree_out) {
      for (std::uint32_t s = 0; s < ns; ++s) {
        (*out_trees)[s].tokens = {anchors[s]};
        (*out_trees)[s].parents = {-1};
        RebuildDraftTreeMeta(&(*out_trees)[s]);
      }
    } else {
      for (auto& d : drafts) d.clear();
    }
    const auto why = [&](const char* reason) {
      if (std::FILE* f = std::fopen("/tmp/hy4-dfly-batch-fail", "r")) {
        std::fclose(f);
        std::fprintf(stderr, "[dfly-batch-fail] reason=%s ns=%u\n", reason, ns);
      }
      return false;
    };
    // The caller's width is a policy number (HY4_BATCH_SPEC_K, tuned for the
    // 5-layer block-8 drafter); a drafter with a smaller block is served by
    // fewer drafts rather than by none at all.
    std::vector<std::uint32_t> capped(ns);
    std::uint32_t max_count = 0;
    for (std::uint32_t s = 0; s < ns; ++s) {
      if (states[s]->spec_h == nullptr || !states[s]->spec_valid)
        return why(states[s]->spec_h == nullptr ? "no_spec_h" : "not_valid");
      capped[s] = std::min<std::uint32_t>(counts[s], DflyMaxDrafts());
      max_count = std::max(max_count, capped[s]);
    }
    if (max_count == 0) return true;
    const bool timing = std::getenv("HY4_DFLY_TIMING") != nullptr ||
                        Hy4FileExists("/tmp/hy4-dfly-timing");
    const auto t0 = std::chrono::steady_clock::now();
    constexpr std::uint32_t hidden = 3072, heads = 32, q_lora = 1024,
                           kv_lora = 512, head_v = 256, nope = 192, rot = 64,
                           latent = 576, inter = 9216, mask_token = 120009;
    const float base = config_.RopeThetaFor(0);
    const std::uint32_t N = ns * dfly_block_;
    const float scale = 1.0F / std::sqrt(static_cast<float>(256));
    const bool dfly_causal = UseDflyCausalAttn();

    const bool no_step15 = NoStep15();
    const bool no_step15_dfly = NoStep15Dfly();
    const bool dfly_gemv = std::getenv("HY4_NO_GEMV_DENSE") == nullptr &&
                           !Hy4FileExists("/tmp/hy4-no-gemv-dense");
    // Step 26 Track 1B: both FP16 (`Hy4DflyMlaMeta`) and Q8
    // (`Hy4DflyMlaMeta12`) block readers plus `hy4_dfly_slot_prep_batch`
    // (`Hy4DflySlotMeta`) now serve up to 12 sessions fused.
    const bool step6_dfly =
        !NoStep6() && std::getenv("HY4_NO_DFLY_FAST") == nullptr &&
        !Hy4FileExists("/tmp/hy4-no-dfly-fast") && dfly_block_ == 8u &&
        ns <= kMaxBatchSessions &&
        dfly_q_abs_f16_ != nullptr && dfly_block_kv_f16_ != nullptr &&
        dfly_rope_pos_ != nullptr;
    const bool step15_batch_h2d =
        !no_step15 && !no_step15_dfly && ns <= kDflyMaxSessions &&
        N <= kDflyBatchRows && (hidden % 4u) == 0u && hidden <= 4096u;
    const bool step13_batch_norm =
        !NoStep13() && !NoStep13Dfly() && (hidden % 4u) == 0u &&
        hidden <= 4096u;
    bool batch_fuse_l0_done = false;
    if (step15_batch_h2d) {
      EnsureDflyH2dScratch();
      for (std::uint32_t i = 0u; i < N; ++i) {
        dfly_h2d_pinned_->tokens[i] = mask_token;
      }
      for (std::uint32_t s = 0u; s < ns; ++s) {
        dfly_h2d_pinned_->tokens[s * dfly_block_] = anchors[s];
        dfly_h2d_pinned_->spec_h_ptrs[s] = states[s]->spec_h;
      }
      if (step6_dfly) {
        for (std::uint32_t s = 0u; s < ns; ++s) {
          const std::uint32_t a =
              static_cast<std::uint32_t>(states[s]->tokens.size());
          const std::uint32_t rope_a = states[s]->TextRopePos(a);
          for (std::uint32_t b = 0u; b < dfly_block_; ++b) {
            dfly_h2d_pinned_->rope_pos[s * dfly_block_ + b] = rope_a + b;
          }
        }
      }
      const DflyLayer* l0 =
          DflyLayerCount() > 0u ? &dfly_layers_[0] : nullptr;
      if (Step38BatchDflyGraphEnabled() && step6_dfly && l0 != nullptr &&
          DflyLayerCount() > 0u && N >= 9u && N <= 128u &&
          step13_batch_norm && up16_enabled_ && (hidden % 256u) == 0u &&
          (q_lora % 256u) == 0u && !l0->moe &&
          l0->q_a.type == l0->kv_a.type &&
          (l0->q_a.type == GgmlType::kQ8_0 ||
           l0->q_a.type == GgmlType::kQ4_K ||
           l0->q_a.type == GgmlType::kQ6_K) &&
          l0->q_b.type == GgmlType::kQ8_0 &&
          l0->wk_b.type == GgmlType::kQ8_0 &&
          l0->wv_b.type == GgmlType::kQ8_0 &&
          l0->gate.type == GgmlType::kQ8_0 &&
          l0->o.type == GgmlType::kQ8_0 &&
          l0->ffn_gate.type == GgmlType::kQ8_0 &&
          l0->ffn_up.type == GgmlType::kQ8_0 &&
          l0->ffn_down.type == GgmlType::kQ8_0 &&
          (dfly_fuse_eh_.type == GgmlType::kQ8_0 ||
           dfly_fuse_eh_.type == GgmlType::kQ4_K ||
           dfly_fuse_eh_.type == GgmlType::kQ6_K) &&
          std::getenv("HY4_NO_F16_DENSE") == nullptr &&
          !Hy4FileExists("/tmp/hy4-no-f16-dense-mid")) {
        const bool tp_dfly =
            std::getenv("HY4_NO_TP_DFLY") == nullptr &&
            !Hy4FileExists("/tmp/hy4-no-tp-dfly") && comm_ &&
            comm_->world_size() == 2 && !l0->o_tp.empty() &&
            !l0->ffn_down_tp.empty();
        const std::uint32_t cur_heads = tp_dfly ? (heads / 2u) : heads;
        const std::uint32_t head_begin = tp_dfly ? (rank_ * cur_heads) : 0u;
        DeviceTensor q_b_cur = l0->q_b;
        q_b_cur.rows = cur_heads * 256u;
        q_b_cur.data = static_cast<char*>(l0->q_b.data) +
                       static_cast<std::size_t>(head_begin) * 256u *
                           RowBytes(l0->q_b.type, q_lora);
        const void* wk_b_ptr =
            static_cast<const char*>(l0->wk_b.data) +
            static_cast<std::size_t>(head_begin) * kv_lora *
                RowBytes(l0->wk_b.type, nope);
        if (q_b_cur.type == GgmlType::kQ8_0 ||
            q_b_cur.type == GgmlType::kQ4_K ||
            q_b_cur.type == GgmlType::kQ6_K) {
          EnsureFp16Buf(&b_norm_f16_, &b_norm_f16_cap_,
                        static_cast<std::size_t>(N) * hidden);
          EnsureFp16Buf(&b_qr_norm_f16_, &b_qr_norm_f16_cap_,
                        static_cast<std::size_t>(N) * q_lora);
          auto mix_key = [](std::uint64_t h, std::uint64_t v) {
            return h ^ (v + 0x9e3779b97f4a7c15ULL + (h << 6u) + (h >> 2u));
          };
          std::uint64_t batch_fuse_l0_key = 0x53333842314c3055ULL;
          batch_fuse_l0_key = mix_key(batch_fuse_l0_key, ns);
          batch_fuse_l0_key = mix_key(batch_fuse_l0_key, N);
          batch_fuse_l0_key = mix_key(batch_fuse_l0_key, hidden);
          batch_fuse_l0_key = mix_key(batch_fuse_l0_key, dfly_block_);
          batch_fuse_l0_key = mix_key(batch_fuse_l0_key, q_lora);
          batch_fuse_l0_key = mix_key(batch_fuse_l0_key, latent);
          batch_fuse_l0_key = mix_key(batch_fuse_l0_key, cur_heads);
          batch_fuse_l0_key = mix_key(batch_fuse_l0_key, tp_dfly ? 1u : 0u);
          batch_fuse_l0_key = mix_key(batch_fuse_l0_key, rank_);
          batch_fuse_l0_key = mix_key(batch_fuse_l0_key, dfly_fuse012_ ? 1u : 0u);
          batch_fuse_l0_key =
              mix_key(batch_fuse_l0_key, Step30DflyQ4KEnabled() ? 1u : 0u);
          batch_fuse_l0_key = mix_key(
              batch_fuse_l0_key,
              reinterpret_cast<std::uintptr_t>(token_embd_.data));
          batch_fuse_l0_key = mix_key(
              batch_fuse_l0_key,
              reinterpret_cast<std::uintptr_t>(dfly_fuse_eh_.data));
          batch_fuse_l0_key = mix_key(
              batch_fuse_l0_key,
              reinterpret_cast<std::uintptr_t>(dfly_fuse_gate_.data));
          batch_fuse_l0_key = mix_key(
              batch_fuse_l0_key,
              reinterpret_cast<std::uintptr_t>(dfly_fuse_gate1_.data));
          batch_fuse_l0_key = mix_key(
              batch_fuse_l0_key,
              reinterpret_cast<std::uintptr_t>(dfly_fuse_gate2_.data));
          batch_fuse_l0_key = mix_key(
              batch_fuse_l0_key,
              reinterpret_cast<std::uintptr_t>(l0->q_a.data));
          batch_fuse_l0_key = mix_key(
              batch_fuse_l0_key,
              reinterpret_cast<std::uintptr_t>(l0->kv_a.data));
          batch_fuse_l0_key = mix_key(
              batch_fuse_l0_key,
              reinterpret_cast<std::uintptr_t>(q_b_cur.data));
          batch_fuse_l0_key = mix_key(
              batch_fuse_l0_key,
              reinterpret_cast<std::uintptr_t>(wk_b_ptr));
          batch_fuse_l0_key = mix_key(
              batch_fuse_l0_key,
              reinterpret_cast<std::uintptr_t>(dfly_h2d_pinned_));
          batch_fuse_l0_key = mix_key(
              batch_fuse_l0_key,
              reinterpret_cast<std::uintptr_t>(dfly_spec_h_ptrs_dev_));
          batch_fuse_l0_key = mix_key(
              batch_fuse_l0_key,
              reinterpret_cast<std::uintptr_t>(b_norm_f16_));
          batch_fuse_l0_key = mix_key(
              batch_fuse_l0_key,
              reinterpret_cast<std::uintptr_t>(b_qr_norm_f16_));
          auto run_b1 = [&](hipStream_t s) -> bool {
            if (hipMemcpyAsync(
                    dfly_tokens_, dfly_h2d_pinned_->tokens,
                    static_cast<std::size_t>(N) * sizeof(std::int32_t),
                    hipMemcpyHostToDevice, s) != hipSuccess) {
              return false;
            }
            if (hipMemcpyAsync(
                    dfly_spec_h_ptrs_dev_, dfly_h2d_pinned_->spec_h_ptrs,
                    static_cast<std::size_t>(ns) * sizeof(const float*),
                    hipMemcpyHostToDevice, s) != hipSuccess) {
              return false;
            }
            if (hipMemcpyAsync(
                    dfly_rope_pos_, dfly_h2d_pinned_->rope_pos,
                    static_cast<std::size_t>(N) * sizeof(std::uint32_t),
                    hipMemcpyHostToDevice, s) != hipSuccess) {
              return false;
            }
            if (hy4_embedding_batch(token_embd_.data,
                                    TypeCode(token_embd_.type), dfly_tokens_,
                                    N, config_.vocab_size, hidden, 1, dfly_x_,
                                    s) == 0) {
              return false;
            }
            if (hy4_dfly_fuse_prep_batch(
                    dfly_x_, dfly_spec_h_ptrs_dev_, nullptr,
                    dfly_fuse_enorm_.as<float>(),
                    dfly_fuse_hnorm_.as<float>(), dfly_cat_batch_, ns,
                    dfly_block_, hidden, config_.rms_eps, s) == 0) {
              return false;
            }
            try {
              DenseMatmulN(dfly_fuse_eh_, dfly_cat_batch_, dfly_f_batch_,
                           hidden, ns, 2u * hidden, nullptr, nullptr, s);
            } catch (...) {
              if (s == nullptr) throw;
              return false;
            }
            if (dfly_fuse012_) {
              if (hy4_dfly_fuse012_gate_batch(
                      dfly_x_, dfly_f_batch_, dfly_fuse_gate_.as<float>(),
                      dfly_fuse_gate1_.as<float>(),
                      dfly_fuse_gate2_.as<float>(), ns, dfly_block_, hidden,
                      s) == 0) {
                return false;
              }
            } else if (hy4_dfly_fuse_gate_batch(
                           dfly_x_, dfly_f_batch_,
                           dfly_fuse_gate_.as<float>(), ns, dfly_block_,
                           hidden, s) == 0) {
              return false;
            }
            if (hy4_rms_norm_f16(dfly_x_, l0->attn_norm.as<float>(),
                                 dfly_xn_, b_norm_f16_, N, hidden,
                                 config_.rms_eps, s) == 0) {
              return false;
            }
            if (hy4_f16_dense_pair(
                    static_cast<int>(l0->q_a.type), l0->q_a.data, dfly_qr_,
                    q_lora, l0->kv_a.data, dfly_kva_, latent, b_norm_f16_, N,
                    hidden, 1u, s) != 0) {
              return false;
            }
            if (hy4_rms_norm_f16(dfly_qr_, l0->q_a_norm.as<float>(), dfly_qr_,
                                 b_qr_norm_f16_, N, q_lora, config_.rms_eps,
                                 s) == 0) {
              return false;
            }
            try {
              DenseMatmulN(q_b_cur, dfly_qr_, dfly_q_, cur_heads * 256u, N,
                           q_lora, nullptr, b_qr_norm_f16_, s);
            } catch (...) {
              if (s == nullptr) throw;
              return false;
            }
            if (hy4_dfly_kv_store_f16(
                    dfly_kva_, l0->kv_a_norm.as<float>(), dfly_rope_pos_,
                    dfly_block_kv_f16_, N, latent, kv_lora, rot, base,
                    config_.rms_eps, s) == 0) {
              return false;
            }
            if (hy4_f16_absorb_q_packed_f16(
                    dfly_q_, wk_b_ptr, N, cur_heads, nope, kv_lora, rot,
                    dfly_rope_pos_, base, dfly_q_abs_f16_, s) != 0) {
              return false;
            }
            return true;
          };
          if (RunOrCaptureDflyGraph(batch_fuse_l0_key, run_b1)) {
            batch_fuse_l0_done = true;
            Check(hipEventRecord(dfly_h2d_ev_, nullptr),
                  "record dfly batch h2d ev");
          }
        }
      }
      if (!batch_fuse_l0_done) {
        Check(hipMemcpyAsync(dfly_tokens_, dfly_h2d_pinned_->tokens,
                             static_cast<std::size_t>(N) * sizeof(std::int32_t),
                             hipMemcpyHostToDevice, nullptr),
              "dfly batch tokens async");
        Check(hipMemcpyAsync(dfly_spec_h_ptrs_dev_,
                             dfly_h2d_pinned_->spec_h_ptrs,
                             static_cast<std::size_t>(ns) * sizeof(const float*),
                             hipMemcpyHostToDevice, nullptr),
              "dfly batch spec_h ptrs async");
        if (step6_dfly) {
          Check(hipMemcpyAsync(
                    dfly_rope_pos_, dfly_h2d_pinned_->rope_pos,
                    static_cast<std::size_t>(N) * sizeof(std::uint32_t),
                    hipMemcpyHostToDevice, nullptr),
                "dfly batch rope pos async");
        }
        Check(hipEventRecord(dfly_h2d_ev_, nullptr), "record dfly batch h2d ev");
        CheckKernel(hy4_embedding_batch(
                        token_embd_.data, TypeCode(token_embd_.type),
                        dfly_tokens_, N, config_.vocab_size, hidden, 1, dfly_x_),
                    "dfly batch embed");
        CheckKernel(hy4_dfly_fuse_prep_batch(
                        dfly_x_, dfly_spec_h_ptrs_dev_, nullptr,
                        dfly_fuse_enorm_.as<float>(),
                        dfly_fuse_hnorm_.as<float>(), dfly_cat_batch_, ns,
                        dfly_block_, hidden, config_.rms_eps, nullptr),
                    "dfly batch fuse prep step15");
        DenseMatmulN(dfly_fuse_eh_, dfly_cat_batch_, dfly_f_batch_, hidden, ns,
                     2 * hidden);
        if (dfly_fuse012_) {
          CheckKernel(hy4_dfly_fuse012_gate_batch(
                          dfly_x_, dfly_f_batch_, dfly_fuse_gate_.as<float>(),
                          dfly_fuse_gate1_.as<float>(),
                          dfly_fuse_gate2_.as<float>(), ns, dfly_block_, hidden,
                          nullptr),
                      "dfly batch fuse012 gate step15");
        } else {
          CheckKernel(hy4_dfly_fuse_gate_batch(
                          dfly_x_, dfly_f_batch_, dfly_fuse_gate_.as<float>(),
                          ns, dfly_block_, hidden, nullptr),
                      "dfly batch fuse gate step15");
        }
      }
    } else {
      std::vector<std::int32_t> tokens(N, mask_token);
      for (std::uint32_t s = 0; s < ns; ++s) {
        tokens[s * dfly_block_] = anchors[s];
      }
      Check(hipMemcpy(dfly_tokens_, tokens.data(),
                      tokens.size() * sizeof(std::int32_t),
                      hipMemcpyHostToDevice),
            "dfly batch tokens");
      CheckKernel(hy4_embedding_batch(
                      token_embd_.data, TypeCode(token_embd_.type),
                      dfly_tokens_, N, config_.vocab_size, hidden, 1, dfly_x_),
                  "dfly batch embed");
      for (std::uint32_t s = 0; s < ns; ++s) {
        CheckKernel(hy4_rms_norm(dfly_x_ + static_cast<std::size_t>(s) *
                                                  dfly_block_ * hidden,
                                 dfly_fuse_enorm_.as<float>(),
                                 dfly_cat_batch_ +
                                     static_cast<std::size_t>(s) * 2 * hidden,
                                 1, hidden, config_.rms_eps),
                    "dfly batch fuse enorm");
        CheckKernel(hy4_rms_norm(
                        states[s]->spec_h, dfly_fuse_hnorm_.as<float>(),
                        dfly_cat_batch_ +
                            static_cast<std::size_t>(s) * 2 * hidden + hidden,
                        1, hidden, config_.rms_eps),
                    "dfly batch fuse hnorm");
      }
      DenseMatmulN(dfly_fuse_eh_, dfly_cat_batch_, dfly_f_batch_, hidden, ns,
                   2 * hidden);
      if (dfly_fuse012_) {
        CheckKernel(hy4_dfly_fuse012_gate_batch(
                        dfly_x_, dfly_f_batch_, dfly_fuse_gate_.as<float>(),
                        dfly_fuse_gate1_.as<float>(),
                        dfly_fuse_gate2_.as<float>(), ns, dfly_block_, hidden,
                        nullptr),
                    "dfly batch fuse012 gate");
      } else {
        for (std::uint32_t s = 0; s < ns; ++s) {
          CheckKernel(
              hy4_mul_add(dfly_x_ + static_cast<std::size_t>(s) * dfly_block_ *
                                        hidden,
                          dfly_f_batch_ + static_cast<std::size_t>(s) * hidden,
                          dfly_fuse_gate_.as<float>(), hidden, hidden),
              "dfly batch fuse gate");
        }
      }
      if (step6_dfly) {
        std::uint32_t rope_host[kDflyBatchRows];
        for (std::uint32_t s = 0; s < ns; ++s) {
          const std::uint32_t a =
              static_cast<std::uint32_t>(states[s]->tokens.size());
          const std::uint32_t rope_a = states[s]->TextRopePos(a);
          for (std::uint32_t b = 0; b < dfly_block_; ++b) {
            rope_host[s * dfly_block_ + b] = rope_a + b;
          }
        }
        Check(hipMemcpy(dfly_rope_pos_, rope_host,
                        static_cast<std::size_t>(N) * sizeof(std::uint32_t),
                        hipMemcpyHostToDevice),
              "dfly batch rope pos");
      }
    }
    const auto t1 = std::chrono::steady_clock::now();

    const auto& target_layers = dfly_taps_;
    const std::uint32_t max_sel = config_.indexer_top_k;
    // The attentive correction reads the last draft layer's context, once per
    // session and slot.
    const DflyLayer* corr_layer = nullptr;
    std::vector<const std::int32_t*> corr_sel_ptr(kDflyMaxSessions, nullptr);
    std::vector<std::uint32_t> corr_sel_n(kDflyMaxSessions, 0);
    std::vector<std::uint32_t> corr_sel_pos(kDflyMaxSessions, 0);
    std::uint32_t corr_kv_layer = 0;
    bool dfly_batch_xn_ready = false;
    bool dfly_batch_xn_f16_ready = false;
    bool dfly_batch_final_ready = false;
    for (std::uint32_t li = 0; li < DflyLayerCount(); ++li) {
      const DflyLayer& l = dfly_layers_[li];
      const std::uint32_t tl = target_layers[li];
      const int tap_slot = DflyTapSlot(tl);
      if (step6_dfly && !l.moe && l.q_b.type == GgmlType::kQ8_0 &&
          l.wk_b.type == GgmlType::kQ8_0 && l.wv_b.type == GgmlType::kQ8_0 &&
          l.gate.type == GgmlType::kQ8_0 && l.o.type == GgmlType::kQ8_0 &&
          l.ffn_gate.type == GgmlType::kQ8_0 &&
          l.ffn_up.type == GgmlType::kQ8_0 &&
          l.ffn_down.type == GgmlType::kQ8_0) {
        const bool tp_dfly =
            std::getenv("HY4_NO_TP_DFLY") == nullptr &&
            !Hy4FileExists("/tmp/hy4-no-tp-dfly") && comm_ &&
            comm_->world_size() == 2 && !l.o_tp.empty() &&
            !l.ffn_down_tp.empty();
        const std::uint32_t cur_heads = tp_dfly ? (heads / 2u) : heads;
        const std::uint32_t head_begin = tp_dfly ? (rank_ * cur_heads) : 0u;
        const std::uint32_t cur_inter = tp_dfly ? (dfly_inter_ / 2u) : dfly_inter_;
        const std::uint32_t inter_begin = tp_dfly ? (rank_ * cur_inter) : 0u;

        DeviceTensor q_b_cur = l.q_b;
        q_b_cur.rows = cur_heads * 256u;
        q_b_cur.data = static_cast<char*>(l.q_b.data) +
                       static_cast<std::size_t>(head_begin) * 256u *
                           RowBytes(l.q_b.type, q_lora);
        const void* wk_b_ptr = static_cast<const char*>(l.wk_b.data) +
                               static_cast<std::size_t>(head_begin) * kv_lora *
                                   RowBytes(l.wk_b.type, nope);
        const void* wv_b_ptr = static_cast<const char*>(l.wv_b.data) +
                               static_cast<std::size_t>(head_begin) * head_v *
                                   RowBytes(l.wv_b.type, kv_lora);
        const float* sinks_ptr = l.sinks.as<float>() + head_begin;
        const DflyBackboneViews dfly_bb =
            DflyBackbone(l, tp_dfly, head_begin, cur_heads, head_v,
                         inter_begin, cur_inter);
        const DeviceTensor& gate_cur = dfly_bb.gate;
        const DeviceTensor& o_cur = dfly_bb.o;
        const DeviceTensor& ffn_gate_cur = dfly_bb.ffn_gate;
        const DeviceTensor& ffn_up_cur = dfly_bb.ffn_up;
        const DeviceTensor& ffn_down_cur = dfly_bb.ffn_down;

        const void* dfly_xn_f16 = nullptr;
        bool pre_mla_done = false;
        if (li == 0u && batch_fuse_l0_done) {
          dfly_xn_f16 = b_norm_f16_;
          pre_mla_done = true;
        } else if (li > 0u && Step38BatchDflyGraphEnabled() &&
                   dfly_batch_xn_ready && dfly_batch_xn_f16_ready &&
                   N >= 9u && N <= 128u && step13_batch_norm &&
                   up16_enabled_ && (q_lora % 256u) == 0u &&
                   l.q_a.type == l.kv_a.type &&
                   (l.q_a.type == GgmlType::kQ8_0 ||
                    l.q_a.type == GgmlType::kQ4_K ||
                    l.q_a.type == GgmlType::kQ6_K) &&
                   std::getenv("HY4_NO_F16_DENSE") == nullptr &&
                   !Hy4FileExists("/tmp/hy4-no-f16-dense-mid")) {
          EnsureFp16Buf(&b_qr_norm_f16_, &b_qr_norm_f16_cap_,
                        static_cast<std::size_t>(N) * q_lora);
          auto mix_key = [](std::uint64_t h, std::uint64_t v) {
            return h ^ (v + 0x9e3779b97f4a7c15ULL + (h << 6u) + (h >> 2u));
          };
          std::uint64_t batch_pre_mla_key = 0x53333842504d4c41ULL;
          batch_pre_mla_key = mix_key(batch_pre_mla_key, li);
          batch_pre_mla_key = mix_key(batch_pre_mla_key, ns);
          batch_pre_mla_key = mix_key(batch_pre_mla_key, N);
          batch_pre_mla_key = mix_key(batch_pre_mla_key, tp_dfly ? 1u : 0u);
          batch_pre_mla_key = mix_key(batch_pre_mla_key, rank_);
          batch_pre_mla_key = mix_key(
              batch_pre_mla_key, static_cast<std::uint32_t>(l.q_a.type));
          batch_pre_mla_key = mix_key(
              batch_pre_mla_key,
              reinterpret_cast<std::uintptr_t>(l.q_a.data));
          batch_pre_mla_key = mix_key(
              batch_pre_mla_key,
              reinterpret_cast<std::uintptr_t>(l.kv_a.data));
          batch_pre_mla_key = mix_key(
              batch_pre_mla_key,
              reinterpret_cast<std::uintptr_t>(q_b_cur.data));
          batch_pre_mla_key = mix_key(
              batch_pre_mla_key,
              reinterpret_cast<std::uintptr_t>(wk_b_ptr));
          batch_pre_mla_key = mix_key(
              batch_pre_mla_key,
              reinterpret_cast<std::uintptr_t>(b_norm_f16_));
          batch_pre_mla_key = mix_key(
              batch_pre_mla_key,
              reinterpret_cast<std::uintptr_t>(b_qr_norm_f16_));
          batch_pre_mla_key = mix_key(
              batch_pre_mla_key,
              reinterpret_cast<std::uintptr_t>(dfly_q_abs_f16_));
          batch_pre_mla_key = mix_key(
              batch_pre_mla_key,
              reinterpret_cast<std::uintptr_t>(dfly_block_kv_f16_));
          auto run_b2 = [&](hipStream_t s) -> bool {
            if (hy4_f16_dense_pair(
                    static_cast<int>(l.q_a.type), l.q_a.data, dfly_qr_,
                    q_lora, l.kv_a.data, dfly_kva_, latent, b_norm_f16_, N,
                    hidden, 1u, s) != 0) {
              return false;
            }
            if (hy4_rms_norm_f16(dfly_qr_, l.q_a_norm.as<float>(), dfly_qr_,
                                 b_qr_norm_f16_, N, q_lora, config_.rms_eps,
                                 s) == 0) {
              return false;
            }
            try {
              DenseMatmulN(q_b_cur, dfly_qr_, dfly_q_, cur_heads * 256u, N,
                           q_lora, nullptr, b_qr_norm_f16_, s);
            } catch (...) {
              if (s == nullptr) throw;
              return false;
            }
            if (hy4_dfly_kv_store_f16(
                    dfly_kva_, l.kv_a_norm.as<float>(), dfly_rope_pos_,
                    dfly_block_kv_f16_, N, latent, kv_lora, rot, base,
                    config_.rms_eps, s) == 0) {
              return false;
            }
            if (hy4_f16_absorb_q_packed_f16(
                    dfly_q_, wk_b_ptr, N, cur_heads, nope, kv_lora, rot,
                    dfly_rope_pos_, base, dfly_q_abs_f16_, s) != 0) {
              return false;
            }
            return true;
          };
          if (RunOrCaptureDflyGraph(batch_pre_mla_key, run_b2)) {
            dfly_batch_xn_ready = false;
            dfly_batch_xn_f16_ready = false;
            dfly_xn_f16 = b_norm_f16_;
            pre_mla_done = true;
          }
        }
        if (!pre_mla_done) {
          if (dfly_batch_xn_ready) {
            dfly_xn_f16 = dfly_batch_xn_f16_ready
                              ? b_norm_f16_
                              : ConvertFp16Once(dfly_xn_, &b_norm_f16_,
                                                &b_norm_f16_cap_, N, hidden);
            dfly_batch_xn_ready = false;
            dfly_batch_xn_f16_ready = false;
          } else if (step13_batch_norm && N >= 9u && up16_enabled_ &&
                     hidden % 256u == 0u) {
            dfly_xn_f16 = EnsureFp16Buf(&b_norm_f16_, &b_norm_f16_cap_,
                                        static_cast<std::size_t>(N) * hidden);
            CheckKernel(hy4_rms_norm_f16(dfly_x_, l.attn_norm.as<float>(),
                                         dfly_xn_, b_norm_f16_, N, hidden,
                                         config_.rms_eps),
                        "dfly batch attn norm f16");
          } else {
            CheckKernel(hy4_rms_norm(dfly_x_, l.attn_norm.as<float>(), dfly_xn_, N,
                                     hidden, config_.rms_eps),
                        "dfly batch attn norm");
            dfly_xn_f16 =
                ConvertFp16Once(dfly_xn_, &b_norm_f16_, &b_norm_f16_cap_, N, hidden);
          }
          const bool qk_gemv =
              N <= 8u && dfly_gemv && l.q_a.type == GgmlType::kQ8_0 &&
              l.kv_a.type == GgmlType::kQ8_0 &&
              hy4_gemv_pair(static_cast<int>(l.q_a.type), l.q_a.data, dfly_qr_,
                            q_lora, l.kv_a.data, dfly_kva_, latent, dfly_xn_,
                            hidden, N, gemv_scratch_, nullptr) == 0;
          const bool qk_f16 =
              !qk_gemv && N >= 9u && N <= 128u && dfly_xn_f16 != nullptr &&
              l.q_a.type == l.kv_a.type &&
              (l.q_a.type == GgmlType::kQ8_0 || l.q_a.type == GgmlType::kQ4_K ||
               l.q_a.type == GgmlType::kQ6_K) &&
              std::getenv("HY4_NO_F16_DENSE") == nullptr &&
              !Hy4FileExists("/tmp/hy4-no-f16-dense-mid") &&
              hy4_f16_dense_pair(static_cast<int>(l.q_a.type), l.q_a.data,
                                 dfly_qr_, q_lora, l.kv_a.data, dfly_kva_, latent,
                                 dfly_xn_f16, N, hidden, 1u, nullptr) == 0;
          if (!qk_gemv && !qk_f16) {
            DenseMatmulN(l.q_a, dfly_xn_, dfly_qr_, q_lora, N, hidden, nullptr,
                         dfly_xn_f16);
            DenseMatmulN(l.kv_a, dfly_xn_, dfly_kva_, latent, N, hidden, nullptr,
                         dfly_xn_f16);
          }
          const void* qr_f16 = nullptr;
          if (step13_batch_norm && N >= 9u && up16_enabled_ &&
              (q_lora % 256u) == 0u) {
            qr_f16 = EnsureFp16Buf(&b_qr_norm_f16_, &b_qr_norm_f16_cap_,
                                   static_cast<std::size_t>(N) * q_lora);
            CheckKernel(hy4_rms_norm_f16(dfly_qr_, l.q_a_norm.as<float>(),
                                         dfly_qr_, b_qr_norm_f16_, N, q_lora,
                                         config_.rms_eps),
                        "dfly batch q norm f16");
          } else {
            CheckKernel(hy4_rms_norm(dfly_qr_, l.q_a_norm.as<float>(), dfly_qr_, N,
                                     q_lora, config_.rms_eps),
                        "dfly batch q norm");
            qr_f16 = ConvertFp16Once(dfly_qr_, &b_qr_norm_f16_, &b_qr_norm_f16_cap_,
                                     N, q_lora);
          }
          DenseMatmulN(q_b_cur, dfly_qr_, dfly_q_, cur_heads * 256u, N, q_lora,
                       nullptr, qr_f16);
          CheckKernel(hy4_dfly_kv_store_f16(
                          dfly_kva_, l.kv_a_norm.as<float>(), dfly_rope_pos_,
                          dfly_block_kv_f16_, N, latent, kv_lora, rot, base,
                          config_.rms_eps),
                      "dfly batch kv store f16");
          if (hy4_f16_absorb_q_packed_f16(
                  dfly_q_, wk_b_ptr, N, cur_heads, nope, kv_lora, rot,
                  dfly_rope_pos_, base, dfly_q_abs_f16_, nullptr) != 0) {
            throw std::runtime_error("dfly batch f16 absorb q failed");
          }
        }
        const bool q8_target = LayerUsesQ8Kv(tl);
        Hy4DflyMlaMeta mla_meta{};
        Hy4DflyMlaMeta12 mla_meta12{};
        for (std::uint32_t s = 0; s < ns; ++s) {
          State& state = *states[s];
          const std::uint32_t a =
              static_cast<std::uint32_t>(state.tokens.size());
          const bool has_sel =
              tap_slot >= 0 && !state.dfly_tap_has_sel.empty() &&
              state.dfly_tap_row < state.dfly_tap_rows &&
              state.dfly_tap_has_sel[static_cast<std::size_t>(tap_slot) *
                                         kHy4DflyTapRows +
                                     state.dfly_tap_row] != 0;
          const std::uint32_t n_sel =
              has_sel ? std::min<std::uint32_t>(max_sel, kDflyMaxKeys)
                      : std::min<std::uint32_t>(a, kDflyMaxKeys);
          const std::int32_t* sel =
              has_sel ? state.dfly_taps[tap_slot] +
                            static_cast<std::size_t>(state.dfly_tap_row) *
                                state.dfly_tap_stride
                      : nullptr;
          if (li + 1 == DflyLayerCount()) {
            corr_layer = &l;
            corr_sel_ptr[s] = sel;
            corr_sel_n[s] = n_sel;
            corr_sel_pos[s] = static_cast<std::uint32_t>(state.TextRopePos(a));
            corr_kv_layer = tl;
          }
          if (q8_target) {
            mla_meta12.kv_by_session[s] = state.kv_cache[tl];
            mla_meta12.sel_by_session[s] = has_sel ? sel : nullptr;
            mla_meta12.n_sel[s] = n_sel;
          } else {
            mla_meta.kv_by_session[s] = state.kv_cache[tl];
            mla_meta.sel_by_session[s] = has_sel ? sel : nullptr;
            mla_meta.n_sel[s] = n_sel;
          }
        }
        if (q8_target) {
          CheckKernel(dfly_causal
                          ? hy4_dfly_mla_q8kv_causal(
                                dfly_q_abs_f16_, dfly_block_kv_f16_,
                                &mla_meta12, ns, dfly_block_,
                                static_cast<std::uint32_t>(context_), sinks_ptr,
                                scale, dfly_att_, cur_heads, latent, kv_lora)
                          : hy4_dfly_mla_q8kv(
                                dfly_q_abs_f16_, dfly_block_kv_f16_,
                                &mla_meta12, ns, dfly_block_,
                                static_cast<std::uint32_t>(context_), sinks_ptr,
                                scale, dfly_att_, cur_heads, latent, kv_lora),
                      "dfly batch wmma mla q8");
        } else {
          CheckKernel(dfly_causal
                          ? hy4_dfly_mla_f16_causal(
                                dfly_q_abs_f16_, dfly_block_kv_f16_, &mla_meta,
                                ns, dfly_block_,
                                static_cast<std::uint32_t>(context_), sinks_ptr,
                                scale, dfly_att_, cur_heads, latent, kv_lora)
                          : hy4_dfly_mla_f16(
                                dfly_q_abs_f16_, dfly_block_kv_f16_, &mla_meta,
                                ns, dfly_block_,
                                static_cast<std::uint32_t>(context_), sinks_ptr,
                                scale, dfly_att_, cur_heads, latent, kv_lora),
                      "dfly batch wmma mla");
        }
        bool wv_done = false;
        if (N >= 17u &&
            hy4_f32_to_f16_flat(
                dfly_att_, dfly_q_abs_f16_,
                static_cast<std::uint64_t>(N) * cur_heads * kv_lora) != 0) {
          wv_done = hy4_f16_dense(static_cast<int>(l.wv_b.type), wv_b_ptr,
                                  dfly_q_abs_f16_, dfly_attv_, head_v, N,
                                  kv_lora, cur_heads, 1u, nullptr) == 0;
        }
        if (!wv_done) {
          wv_done = hy4_f16_dense(static_cast<int>(l.wv_b.type), wv_b_ptr,
                                  dfly_att_, dfly_attv_, head_v, N, kv_lora,
                                  cur_heads, 0u, nullptr) == 0;
        }
        if (!wv_done) {
          CheckKernel(hy4_apply_wv(dfly_att_, wv_b_ptr, N, cur_heads, kv_lora,
                                   head_v, dfly_attv_),
                      "dfly batch apply wv");
        }
        const bool fused_go =
            N >= 9u && N <= 127u && dfly_xn_f16 != nullptr &&
            std::getenv("HY4_NO_F16_DENSE") == nullptr &&
            !Hy4FileExists("/tmp/hy4-no-f16-dense-mid") &&
            !Hy4FileExists("/tmp/hy4-no-f16-attn-gate") &&
            hy4_f16_dense_attn_gate(
                static_cast<int>(gate_cur.type), gate_cur.data, dfly_xn_f16,
                dfly_gate_, cur_heads * head_v, N, hidden, 1u, 3u, dfly_attv_,
                nullptr) == 0 &&
            hy4_f16_dense(static_cast<int>(o_cur.type), o_cur.data, dfly_gate_,
                          dfly_y_, hidden, N, cur_heads * head_v, 1u, 1u,
                          nullptr) == 0;
        if (!fused_go) {
          if (!(N <= 8u && dfly_gemv &&
                hy4_gemv_gate(static_cast<int>(gate_cur.type), gate_cur.data,
                              dfly_xn_, dfly_attv_, cur_heads * head_v, hidden,
                              N, gemv_scratch_, nullptr) == 0)) {
            DenseMatmulN(gate_cur, dfly_xn_, dfly_gate_, cur_heads * head_v, N,
                         hidden, nullptr, dfly_xn_f16);
            CheckKernel(hy4_sigmoid_mul(dfly_attv_, dfly_gate_,
                                        static_cast<std::uint64_t>(N) *
                                            cur_heads * head_v),
                        "dfly batch attn gate");
          }
          DenseMatmulN(o_cur, dfly_attv_, dfly_y_, hidden, N,
                       cur_heads * head_v);
        }
        bool batch_ffn_f16_ready = false;
        if (step13_batch_norm) {
          const void* peer_attn = nullptr;
          int peer_attn_mode = 0;
          if (tp_dfly &&
              !AllReduceDeferAdd(dfly_y_, N * hidden, kArAttnOut, &peer_attn,
                                 &peer_attn_mode)) {
            AllReduce(dfly_y_, N * hidden, kArAttnOut);
          }
          void* ffn_f16_out =
              (N >= 9u && up16_enabled_ && hidden % 256u == 0u)
                  ? EnsureFp16Buf(&b_norm_f16_, &b_norm_f16_cap_,
                                  static_cast<std::size_t>(N) * hidden)
                  : nullptr;
          CheckKernel(
              hy4_dfly_residual_norm_f16(
                  dfly_x_, dfly_y_, peer_attn, peer_attn_mode,
                  l.post_proj_norm.as<float>(), l.ffn_norm.as<float>(),
                  dfly_xn_, ffn_f16_out, N, hidden, config_.rms_eps),
              "dfly batch attn->ffn step13");
          batch_ffn_f16_ready = (ffn_f16_out != nullptr);
        } else {
          if (tp_dfly) {
            AllReduce(dfly_y_, N * hidden, kArAttnOut);
          }
          CheckKernel(hy4_rms_norm(dfly_y_, l.post_proj_norm.as<float>(),
                                   dfly_y_, N, hidden, config_.rms_eps),
                      "dfly batch post proj norm");
          CheckKernel(hy4_add_rows(dfly_x_, dfly_y_,
                                   static_cast<std::uint64_t>(N) * hidden),
                      "dfly batch attn add");
          CheckKernel(hy4_rms_norm(dfly_x_, l.ffn_norm.as<float>(), dfly_xn_, N,
                                   hidden, config_.rms_eps),
                      "dfly batch ffn norm");
        }
        if (N <= 8u && dfly_gemv &&
            hy4_gemv_swiglu(static_cast<int>(ffn_gate_cur.type),
                            ffn_gate_cur.data, ffn_up_cur.data, dfly_xn_,
                            dfly_ffc_, cur_inter, hidden, 0.0F, N,
                            gemv_scratch_, nullptr) == 0) {
          DenseMatmulN(ffn_down_cur, dfly_ffc_, dfly_y_, hidden, N, cur_inter);
        } else {
          const void* dfly_ffn_f16 =
              batch_ffn_f16_ready
                  ? b_norm_f16_
                  : ConvertFp16Once(dfly_xn_, &b_norm_f16_, &b_norm_f16_cap_, N,
                                    hidden);
          if (!NoStep9() && !NoStep9Swiglu() && N >= 9u &&
              N <= (Step31SwigluMidEnabled() ? 96u : 48u) &&
              dfly_ffn_f16 != nullptr && cur_inter % 256u == 0u &&
              hidden % 256u == 0u &&
              ffn_gate_cur.type == ffn_up_cur.type &&
              (ffn_down_cur.type == GgmlType::kQ8_0 ||
               ffn_down_cur.type == GgmlType::kQ4_K ||
               ffn_down_cur.type == GgmlType::kQ6_K) &&
              std::getenv("HY4_NO_F16_DENSE") == nullptr &&
              !Hy4FileExists("/tmp/hy4-no-f16-dense-mid") &&
              hy4_f16_dense_swiglu(static_cast<int>(ffn_gate_cur.type),
                                   ffn_gate_cur.data, ffn_up_cur.data,
                                   dfly_ffn_f16, dfly_ffc_, cur_inter, N,
                                   hidden, 3u, 0.0F, nullptr) == 0 &&
              hy4_f16_dense(static_cast<int>(ffn_down_cur.type),
                            ffn_down_cur.data, dfly_ffc_, dfly_y_, hidden, N,
                            cur_inter, 1u, 1u, nullptr) == 0) {
          } else {
            if (!(N >= 9u && N <= 128u && dfly_ffn_f16 != nullptr &&
                  std::getenv("HY4_NO_F16_DENSE") == nullptr &&
                  !Hy4FileExists("/tmp/hy4-no-f16-dense-mid") &&
                  hy4_f16_dense_pair(
                      static_cast<int>(ffn_gate_cur.type), ffn_gate_cur.data,
                      dfly_ffa_, cur_inter, ffn_up_cur.data, dfly_ffb_, cur_inter,
                      dfly_ffn_f16, N, hidden, 1u, nullptr) == 0)) {
              DenseMatmulN(ffn_gate_cur, dfly_xn_, dfly_ffa_, cur_inter, N,
                           hidden, nullptr, dfly_ffn_f16);
              DenseMatmulN(ffn_up_cur, dfly_xn_, dfly_ffb_, cur_inter, N, hidden,
                           nullptr, dfly_ffn_f16);
            }
            CheckKernel(hy4_swiglu_clamp(dfly_ffa_, dfly_ffb_, dfly_ffc_,
                                         static_cast<std::uint64_t>(N) * cur_inter,
                                         std::numeric_limits<float>::infinity()),
                        "dfly batch swiglu");
            const void* ffc_f16 = ConvertFp16Once(
                dfly_ffc_, &b_qr_norm_f16_, &b_qr_norm_f16_cap_, N, cur_inter);
            DenseMatmulN(ffn_down_cur, dfly_ffc_, dfly_y_, hidden, N, cur_inter,
                         nullptr, ffc_f16);
          }
        }
        if (step13_batch_norm) {
          const void* peer_ffn = nullptr;
          int peer_ffn_mode = 0;
          if (tp_dfly &&
              !AllReduceDeferAdd(dfly_y_, N * hidden, kArAttnOut, &peer_ffn,
                                 &peer_ffn_mode)) {
            AllReduce(dfly_y_, N * hidden, kArAttnOut);
          }
          const bool is_last_dl = (li + 1u == DflyLayerCount());
          const bool next_is_fast =
              !is_last_dl && !dfly_layers_[li + 1u].moe &&
              dfly_layers_[li + 1u].q_b.type == GgmlType::kQ8_0 &&
              dfly_layers_[li + 1u].wk_b.type == GgmlType::kQ8_0 &&
              dfly_layers_[li + 1u].wv_b.type == GgmlType::kQ8_0 &&
              dfly_layers_[li + 1u].gate.type == GgmlType::kQ8_0 &&
              dfly_layers_[li + 1u].o.type == GgmlType::kQ8_0 &&
              dfly_layers_[li + 1u].ffn_gate.type == GgmlType::kQ8_0 &&
              dfly_layers_[li + 1u].ffn_up.type == GgmlType::kQ8_0 &&
              dfly_layers_[li + 1u].ffn_down.type == GgmlType::kQ8_0;
          const float* next_w =
              is_last_dl ? dfly_final_norm_.as<float>()
                         : (next_is_fast
                                ? dfly_layers_[li + 1u].attn_norm.as<float>()
                                : nullptr);
          void* next_f16 =
              (!is_last_dl && next_is_fast && N >= 9u && up16_enabled_ &&
               hidden % 256u == 0u)
                  ? EnsureFp16Buf(&b_norm_f16_, &b_norm_f16_cap_,
                                  static_cast<std::size_t>(N) * hidden)
                  : nullptr;
          CheckKernel(
              hy4_dfly_residual_norm_f16(
                  dfly_x_, dfly_y_, peer_ffn, peer_ffn_mode, nullptr, next_w,
                  next_w != nullptr ? dfly_xn_ : nullptr, next_f16, N, hidden,
                  config_.rms_eps),
              "dfly batch ffn->next step13");
          if (is_last_dl) {
            dfly_batch_final_ready = true;
          } else if (next_is_fast) {
            dfly_batch_xn_ready = true;
            dfly_batch_xn_f16_ready = (next_f16 != nullptr);
          }
          continue;
        }
        if (tp_dfly) {
          AllReduce(dfly_y_, N * hidden, kArAttnOut);
        }
        CheckKernel(hy4_add_rows(dfly_x_, dfly_y_,
                                 static_cast<std::uint64_t>(N) * hidden),
                    "dfly batch ffn add");
        continue;
      }
      CheckKernel(hy4_rms_norm(dfly_x_, l.attn_norm.as<float>(), dfly_xn_, N,
                               hidden, config_.rms_eps),
                  "dfly batch attn norm");
      const void* dfly_xn_f16 =
          ConvertFp16Once(dfly_xn_, &b_norm_f16_, &b_norm_f16_cap_, N, hidden);
      const bool fused_qkv =
          N >= 9 && N <= 128 && dfly_xn_f16 != nullptr &&
          l.q_a.type == l.kv_a.type &&
          (l.q_a.type == GgmlType::kQ8_0 ||
           l.q_a.type == GgmlType::kQ4_K ||
           l.q_a.type == GgmlType::kQ6_K) &&
          q_lora % 16 == 0 && latent % 16 == 0 && hidden % 256 == 0 &&
          std::getenv("HY4_NO_F16_DENSE") == nullptr &&
          !Hy4FileExists("/tmp/hy4-no-f16-dense-mid") &&
          hy4_f16_dense_pair(static_cast<int>(l.q_a.type), l.q_a.data,
                             dfly_qr_, q_lora, l.kv_a.data, dfly_kva_, latent,
                             dfly_xn_f16, N, hidden, 1u, nullptr) == 0;
      if (!fused_qkv) {
        DenseMatmulN(l.q_a, dfly_xn_, dfly_qr_, q_lora, N, hidden, nullptr,
                     dfly_xn_f16);
      }
      CheckKernel(hy4_rms_norm(dfly_qr_, l.q_a_norm.as<float>(), dfly_qr_, N,
                               q_lora, config_.rms_eps),
                  "dfly batch q norm");
      DenseMatmulN(l.q_b, dfly_qr_, dfly_q_, heads * 256, N, q_lora);
      if (!fused_qkv) {
        DenseMatmulN(l.kv_a, dfly_xn_, dfly_kva_, latent, N, hidden, nullptr,
                     dfly_xn_f16);
      }
      CheckKernel(hy4_rms_norm_strided(dfly_kva_, l.kv_a_norm.as<float>(),
                                       dfly_kva_, N, kv_lora, latent,
                                       config_.rms_eps),
                  "dfly batch kv norm");
      for (std::uint32_t s = 0; s < ns; ++s) {
        const std::uint32_t a =
            static_cast<std::uint32_t>(states[s]->tokens.size());
        const std::uint32_t rope_a = states[s]->TextRopePos(a);
        CheckKernel(hy4_rope_tail_tokens(
                        dfly_kva_ + static_cast<std::size_t>(s) * dfly_block_ *
                                        latent,
                        dfly_block_, 1, latent, rot, rope_a, base),
                    "dfly batch kv rope");
        CheckKernel(hy4_rope_tail_tokens(
                        dfly_q_ + static_cast<std::size_t>(s) * dfly_block_ *
                                      heads * 256,
                        dfly_block_, heads, 256, rot, rope_a, base),
                    "dfly batch q rope");
      }
      CheckKernel(hy4_split_q(dfly_q_, dfly_q_nope_, dfly_q_pe_, N, heads, 256,
                              nope, rot),
                  "dfly batch split q");
      CheckKernel(hy4_absorb_q(dfly_q_nope_, dfly_q_pe_, l.wk_b.data, N, heads,
                               nope, kv_lora, rot, dfly_qfull_),
                  "dfly batch absorb q");

      for (std::uint32_t s = 0; s < ns; ++s) {
        State& state = *states[s];
        const std::uint32_t a =
            static_cast<std::uint32_t>(state.tokens.size());
        const bool has_sel =
            tap_slot >= 0 && !state.dfly_tap_has_sel.empty() &&
            state.dfly_tap_row < state.dfly_tap_rows &&
            state.dfly_tap_has_sel[static_cast<std::size_t>(tap_slot) *
                                       kHy4DflyTapRows +
                                   state.dfly_tap_row] != 0;
        const std::uint32_t n_sel =
            has_sel ? std::min<std::uint32_t>(max_sel, kDflyMaxKeys)
                    : std::min<std::uint32_t>(a, kDflyMaxKeys);
        const std::uint32_t key_stride = n_sel + dfly_block_;
        const std::int32_t* sel =
            has_sel ? state.dfly_taps[tap_slot] +
                          static_cast<std::size_t>(state.dfly_tap_row) *
                              state.dfly_tap_stride
                    : nullptr;
        if (li + 1 == DflyLayerCount()) {
          corr_layer = &l;
          corr_sel_ptr[s] = sel;
          corr_sel_n[s] = n_sel;
          corr_sel_pos[s] = static_cast<std::uint32_t>(state.TextRopePos(a));
          corr_kv_layer = tl;
        }
        CheckKernel(dfly_causal
                        ? hy4_dfly_cells_causal(sel, n_sel, dfly_block_,
                                                dfly_cells_, key_stride)
                        : hy4_dfly_cells(sel, n_sel, dfly_block_, dfly_cells_,
                                         key_stride),
                    "dfly batch cells");
        if (n_sel > 0) {
          DflyGatherTargetKeys(state.kv_cache[tl], tl, sel, n_sel, latent,
                               "dfly batch target keys");
        }
        CheckKernel(hy4_f32_to_f16_flat(
                        dfly_kva_ + static_cast<std::size_t>(s) * dfly_block_ *
                                        latent,
                        dfly_keys_ + static_cast<std::size_t>(n_sel) * latent,
                        static_cast<std::uint64_t>(dfly_block_) * latent),
                    "dfly batch block keys");
        CheckKernel(
            hy4_mla_attention_cells_f16_buf(
                dfly_qfull_ + static_cast<std::size_t>(s) * dfly_block_ *
                                  heads * latent,
                dfly_keys_, l.sinks.as<float>(), dfly_block_, key_stride,
                dfly_cells_, heads, latent, kv_lora, scale,
                dfly_att_ + static_cast<std::size_t>(s) * dfly_block_ * heads *
                                kv_lora,
                dfly_scores_),
            "dfly batch attention");
      }
      CheckKernel(hy4_apply_wv(dfly_att_, l.wv_b.data, N, heads, kv_lora,
                               head_v, dfly_attv_),
                  "dfly batch apply wv");
      DenseMatmulN(l.gate, dfly_xn_, dfly_gate_, heads * head_v, N, hidden,
                   nullptr, dfly_xn_f16);
      CheckKernel(hy4_sigmoid_mul(dfly_attv_, dfly_gate_,
                                  static_cast<std::uint64_t>(N) * heads *
                                      head_v),
                  "dfly batch attn gate");
      DenseMatmulN(l.o, dfly_attv_, dfly_y_, hidden, N, heads * head_v);
      CheckKernel(hy4_rms_norm(dfly_y_, l.post_proj_norm.as<float>(),
                               dfly_y_, N, hidden, config_.rms_eps),
                  "dfly batch post proj norm");
      CheckKernel(hy4_add_rows(dfly_x_, dfly_y_,
                               static_cast<std::uint64_t>(N) * hidden),
                  "dfly batch attn add");
      CheckKernel(hy4_rms_norm(dfly_x_, l.ffn_norm.as<float>(), dfly_xn_, N,
                               hidden, config_.rms_eps),
                  "dfly batch ffn norm");
      const void* dfly_ffn_f16 =
          ConvertFp16Once(dfly_xn_, &b_norm_f16_, &b_norm_f16_cap_, N, hidden);
      const bool paired_dfly_f16 =
          N >= 9 && N <= 128 && dfly_ffn_f16 != nullptr &&
          l.ffn_gate.type == l.ffn_up.type &&
          (l.ffn_gate.type == GgmlType::kQ8_0 ||
           l.ffn_gate.type == GgmlType::kQ4_K ||
           l.ffn_gate.type == GgmlType::kQ6_K) &&
          inter % 16 == 0 && hidden % 256 == 0 &&
          std::getenv("HY4_NO_F16_DENSE") == nullptr &&
          !Hy4FileExists("/tmp/hy4-no-f16-dense-mid") &&
          hy4_f16_dense_pair(static_cast<int>(l.ffn_gate.type),
                             l.ffn_gate.data, dfly_ffa_, inter, l.ffn_up.data,
                             dfly_ffb_, inter, dfly_ffn_f16, N, hidden, 1u,
                             nullptr) == 0;
      if (l.moe) {
        DflyMoeRows(l, dfly_xn_, dfly_y_, N);
      } else {
        if (!paired_dfly_f16) {
          DenseMatmulN(l.ffn_gate, dfly_xn_, dfly_ffa_, inter, N, hidden,
                       nullptr, dfly_ffn_f16);
          DenseMatmulN(l.ffn_up, dfly_xn_, dfly_ffb_, inter, N, hidden, nullptr,
                       dfly_ffn_f16);
        }
        CheckKernel(hy4_swiglu_clamp(dfly_ffa_, dfly_ffb_, dfly_ffc_,
                                     static_cast<std::uint64_t>(N) * inter,
                                     std::numeric_limits<float>::infinity()),
                    "dfly batch swiglu");
        DenseMatmulN(l.ffn_down, dfly_ffc_, dfly_y_, hidden, N, inter);
      }
      CheckKernel(hy4_add_rows(dfly_x_, dfly_y_,
                               static_cast<std::uint64_t>(N) * hidden),
                  "dfly batch ffn add");
    }
    if (!dfly_batch_final_ready) {
      CheckKernel(hy4_rms_norm(dfly_x_, dfly_final_norm_.as<float>(), dfly_xn_,
                               N, hidden, config_.rms_eps),
                  "dfly batch final norm");
    }
    const auto t2 = std::chrono::steady_clock::now();

    if (dfly_corr_attn_ && corr_layer != nullptr) {
      std::vector<std::int32_t> slot0_tokens(ns, mask_token);
      for (std::uint32_t s = 0; s < ns; ++s) {
        if (!states[s]->tokens.empty()) {
          slot0_tokens[s] = states[s]->tokens.back();
        } else {
          slot0_tokens[s] = anchors[s];
        }
      }
      Check(hipMemcpy(dfly_prev_tokens_, slot0_tokens.data(),
                      slot0_tokens.size() * sizeof(std::int32_t),
                      hipMemcpyHostToDevice),
            "dfly batch block slot0 tokens");
      CheckKernel(hy4_embedding_batch(
                      token_embd_.data, TypeCode(token_embd_.type),
                      dfly_prev_tokens_, ns, config_.vocab_size, hidden, 1,
                      dfly_prev_embed_),
                  "dfly batch block slot0 embed");
      for (std::uint32_t s = 0; s < ns; ++s) {
        CheckKernel(hy4_rms_norm(
                        dfly_xn_ + static_cast<std::size_t>(s) * dfly_block_ *
                                        hidden,
                        dfly_corr_hnorm_.as<float>(),
                        dfly_cat_batch_ +
                            static_cast<std::size_t>(s) * 2 * hidden,
                        1, hidden, config_.rms_eps),
                    "dfly batch block slot0 hnorm");
        CheckKernel(hy4_rms_norm(
                        dfly_prev_embed_ +
                            static_cast<std::size_t>(s) * hidden,
                        dfly_corr_enorm_.as<float>(),
                        dfly_cat_batch_ +
                            static_cast<std::size_t>(s) * 2 * hidden + hidden,
                        1, hidden, config_.rms_eps),
                    "dfly batch block slot0 enorm");
        Check(hipMemcpyAsync(
                  dfly_corr_in_ + static_cast<std::size_t>(s) * dfly_block_ *
                                      2 * hidden,
                  dfly_cat_batch_ + static_cast<std::size_t>(s) * 2 * hidden,
                  static_cast<std::size_t>(2 * hidden) * sizeof(float),
                  hipMemcpyDeviceToDevice, nullptr),
              "dfly batch block slot0 in");
      }
    }

    if (tree_out) {
      EnsureBatchDflyPinned();
      EnsureTreeScratch();
      DeviceTensor head = DflyHead();
      const std::uint32_t head_rows = head.rows;
      const bool tp_dfly_head = comm_ && comm_->world_size() == 2 &&
                                (head_rows % 2 == 0) &&
                                !Hy4FileExists("/tmp/hy4-no-tp-head");
      const bool use_lc = UseDfly21Lc();
      const DeviceTensor& lc_out = DflyLcOutProj();
      const bool lc_conf = use_lc && dfly_conf_enabled_ && dfly_conf_with_lc_;
      const bool legacy_conf = dfly_conf_enabled_ && !lc_conf &&
                               (!dfly_logit_corr_ || use_lc);
      const bool conf_active = lc_conf || legacy_conf;
      std::uint32_t sess_base_off[kDflyMaxSessions] = {};
      if (use_lc) {
        DflyComputeBatchBaseLogits(head, head_rows, tp_dfly_head, ns, capped,
                                   sess_base_off);
      }
      const bool step13_batch_dfly =
          !NoStep13() && !NoStep13Dfly() && dfly_batch_pinned_ != nullptr &&
          !Hy4FileExists("/tmp/hy4-no-head-argmax-wmma") &&
          std::getenv("HY4_NO_HEAD_ARGMAX_WMMA") == nullptr;
      const std::uint32_t max_nodes_structural =
          std::min<std::uint32_t>(kMaxTreeNodes, 64u / ns);
      const std::uint32_t max_frontier_structural =
          std::min<std::uint32_t>(kMaxTreeFrontier, kMaxBatchSessions / ns);
      std::uint32_t max_nodes_per_sess =
          sampled_micro_tree
              ? std::min<std::uint32_t>(max_nodes_structural, 5u)
              : max_nodes_structural;
      std::uint32_t max_frontier_per_sess =
          sampled_micro_tree
              ? std::min<std::uint32_t>(max_frontier_structural, 2u)
              : max_frontier_structural;
      float branch_max_gap = sampled_micro_tree ? 1.0F : 2.2F;
      float branch_min_accept = sampled_micro_tree ? 0.22F : 0.28F;
      if (sampled_micro_tree) {
        if (std::FILE* f = std::fopen("/tmp/hy4-step33-bst-nodes", "r")) {
          unsigned v = 0;
          if (std::fscanf(f, "%u", &v) == 1) {
            const std::uint32_t clamped = std::min<std::uint32_t>(
                16u, std::max<std::uint32_t>(2u, v));
            max_nodes_per_sess =
                std::min<std::uint32_t>(max_nodes_structural, clamped);
          }
          std::fclose(f);
        }
        if (std::FILE* f = std::fopen("/tmp/hy4-step33-bst-frontier", "r")) {
          unsigned v = 0;
          if (std::fscanf(f, "%u", &v) == 1) {
            const std::uint32_t clamped = std::min<std::uint32_t>(
                4u, std::max<std::uint32_t>(1u, v));
            max_frontier_per_sess =
                std::min<std::uint32_t>(max_frontier_structural, clamped);
          }
          std::fclose(f);
        }
        if (std::FILE* f = std::fopen("/tmp/hy4-step33-bst-gap", "r")) {
          float v = 0.0F;
          if (std::fscanf(f, "%f", &v) == 1) branch_max_gap = v;
          std::fclose(f);
        }
        if (std::FILE* f = std::fopen("/tmp/hy4-step33-bst-accept", "r")) {
          float v = 0.0F;
          if (std::fscanf(f, "%f", &v) == 1) branch_min_accept = v;
          std::fclose(f);
        }
      }
      if (const char* v = std::getenv("HY4_BATCH_TREE_MAX_NODES")) {
        const int parsed = std::atoi(v);
        if (parsed >= 2) {
          max_nodes_per_sess = std::min<std::uint32_t>(
              max_nodes_per_sess, static_cast<std::uint32_t>(parsed));
        }
      }
      if (std::FILE* f = std::fopen("/tmp/hy4-batch-tree-max-nodes", "r")) {
        unsigned v = 0;
        if (std::fscanf(f, "%u", &v) == 1 && v >= 2u) {
          max_nodes_per_sess = std::min<std::uint32_t>(max_nodes_per_sess, v);
        }
        std::fclose(f);
      }
      if (const char* v = std::getenv("HY4_BATCH_TREE_MAX_FRONTIER")) {
        const int parsed = std::atoi(v);
        if (parsed >= 1) {
          max_frontier_per_sess = std::min<std::uint32_t>(
              max_frontier_per_sess, static_cast<std::uint32_t>(parsed));
        }
      }
      if (std::FILE* f = std::fopen("/tmp/hy4-batch-tree-max-frontier", "r")) {
        unsigned v = 0;
        if (std::fscanf(f, "%u", &v) == 1 && v >= 1u) {
          max_frontier_per_sess =
              std::min<std::uint32_t>(max_frontier_per_sess, v);
        }
        std::fclose(f);
      }
      if (const char* v = std::getenv("HY4_TREE_BRANCH_GAP")) {
        branch_max_gap = std::strtof(v, nullptr);
      }
      if (std::FILE* f = std::fopen("/tmp/hy4-tree-branch-gap", "r")) {
        float v = 0.0F;
        if (std::fscanf(f, "%f", &v) == 1) branch_max_gap = v;
        std::fclose(f);
      }
      if (branch_max_gap < 0.0F) branch_max_gap = 0.0F;
      if (const char* v = std::getenv("HY4_TREE_MIN_ACCEPT")) {
        branch_min_accept = std::strtof(v, nullptr);
      }
      if (std::FILE* f = std::fopen("/tmp/hy4-tree-min-accept", "r")) {
        float v = 0.0F;
        if (std::fscanf(f, "%f", &v) == 1) branch_min_accept = v;
        std::fclose(f);
      }
      branch_min_accept = std::max(0.0F, std::min(1.0F, branch_min_accept));
      bool no_conf =
          min_accept <= 0.0F || Hy4FileExists("/tmp/hy4-dfly-no-conf");

      struct BatchFrontierNode {
        std::uint32_t sess;
        std::uint32_t node_idx;
        int token;
        float path_accept;
      };
      std::vector<BatchFrontierNode> frontier;
      frontier.reserve(kMaxBatchSessions);
      for (std::uint32_t s = 0u; s < ns; ++s) {
        if (capped[s] > 0u) frontier.push_back({s, 0u, anchors[s], 1.0F});
      }
      bool batch_all_tp =
          step13_batch_dfly && comm_ && comm_->world_size() == 2;
      bool batch_k1_verified = false;
      std::vector<float> host_conf(kMaxBatchSessions, 0.0F);
      std::vector<std::int32_t> idx1(kMaxBatchSessions, -1);
      std::vector<std::int32_t> idx2(kMaxBatchSessions, -1);
      std::vector<float> val1(kMaxBatchSessions, 0.0F);
      std::vector<float> val2(kMaxBatchSessions, 0.0F);
      std::vector<std::int32_t> prev_tokens(kMaxBatchSessions, 0);

      for (std::uint32_t k = 1u; k <= max_count; ++k) {
        std::vector<BatchFrontierNode> active_nodes;
        active_nodes.reserve(kMaxBatchSessions);
        for (const auto& fn : frontier) {
          if (k <= capped[fn.sess] &&
              (*out_trees)[fn.sess].tokens.size() < max_nodes_per_sess &&
              active_nodes.size() < kMaxBatchSessions) {
            active_nodes.push_back(fn);
          }
        }
        const std::uint32_t na =
            static_cast<std::uint32_t>(active_nodes.size());
        if (na == 0u) break;
        const std::uint32_t slot_k =
            dfly_sample_from_anchor_ ? (k - 1u) : k;
        if (!tp_dfly_head) batch_all_tp = false;
        const bool fuse_tree_slot =
            step13_batch_dfly && tp_dfly_head &&
            (use_lc ? (!lc_out.empty() &&
                       (lc_out.type == GgmlType::kBF16 ||
                        lc_out.type == GgmlType::kQ8_0) &&
                       dfly_lc_rank_ == 128u && na >= 1u && na <= 16u)
                    : HeadTop2Supports(head.type, head_rows / 2u, na, hidden)) &&
            !NoStep6();
        const std::uint32_t conf_len =
            (conf_active && (k == 1u || !no_conf)) ? na : 0u;
        const std::uint32_t meta_len = (k == 1u) ? (6u + 4u * ns) : 0u;
        const std::uint32_t total_tp = 8u * na + conf_len + meta_len;
        static_assert(8u * kMaxBatchSessions + kMaxBatchSessions + 6u +
                          4u * kMaxBatchTreeSessions <=
                      kDflyBatchTreeMetaPinOff);
        static_assert(kDflyBatchTreeMetaPinOff + 6u +
                          4u * kMaxBatchTreeSessions <=
                      kDflyBatchPinnedWords);
        const DeviceTensor& corr_gate = DflyCorrGate();
        const DeviceTensor& corr_up = DflyCorrUp();
        const DeviceTensor& corr_down = DflyCorrDown();
        const float s_scale =
            (use_lc && (k - 1u) < dfly_lc_slot_scale_.size())
                ? dfly_lc_slot_scale_[k - 1u]
                : 1.0F;
        const bool swiglu_ok =
            std::getenv("HY4_NO_GEMV_DENSE") == nullptr &&
            !Hy4FileExists("/tmp/hy4-no-gemv-dense") &&
            corr_gate.type == corr_up.type &&
            (corr_gate.type == GgmlType::kQ8_0 ||
             corr_gate.type == GgmlType::kQ4_K);
        const bool batch_slot_graph =
            Step38BatchDflyGraphEnabled() && fuse_tree_slot && use_lc &&
            step6_dfly && dfly_batch_slot_pinned_ != nullptr &&
            dfly_batch_slot_dev_ != nullptr && dfly_slot_h2d_ev_ != nullptr &&
            na >= 1u && na <= kMaxBatchSessions &&
            !dfly_corr_attn_ && (lc_conf || conf_len == 0u) && swiglu_ok &&
            (dfly_lc_down_.type == GgmlType::kQ8_0 ||
             dfly_lc_down_.type == GgmlType::kQ4_K ||
             dfly_lc_down_.type == GgmlType::kQ6_K);
        const auto run_eager_slot_corr = [&]() {
          if (step6_dfly && na <= kMaxBatchSessions) {
            Hy4DflySlotMeta slot_meta{};
            for (std::uint32_t j = 0u; j < na; ++j) {
              slot_meta.active[j] = active_nodes[j].sess;
              slot_meta.prev_tokens[j] = active_nodes[j].token;
            }
            CheckKernel(
                hy4_dfly_slot_prep_batch(
                    dfly_xn_, token_embd_.data, TypeCode(token_embd_.type),
                    config_.vocab_size, dfly_corr_hnorm_.as<float>(),
                    dfly_corr_enorm_.as<float>(), nullptr, &slot_meta, na,
                    dfly_block_, slot_k, hidden, config_.rms_eps,
                    dfly_hs_batch_, dfly_cat_batch_),
                "dfly batch tree slot prep");
          } else {
            for (std::uint32_t j = 0u; j < na; ++j) {
              const std::uint32_t s = active_nodes[j].sess;
              Check(hipMemcpyAsync(
                        dfly_hs_batch_ + static_cast<std::size_t>(j) * hidden,
                        dfly_xn_ +
                            (static_cast<std::size_t>(s) * dfly_block_ + slot_k) *
                                hidden,
                        static_cast<std::size_t>(hidden) * sizeof(float),
                        hipMemcpyDeviceToDevice, nullptr),
                    "dfly batch tree gather hs");
              prev_tokens[j] = active_nodes[j].token;
            }
            Check(hipMemcpy(dfly_prev_tokens_, prev_tokens.data(),
                            static_cast<std::size_t>(na) * sizeof(std::int32_t),
                            hipMemcpyHostToDevice),
                  "dfly batch tree prev tokens");
            CheckKernel(hy4_embedding_batch(
                            token_embd_.data, TypeCode(token_embd_.type),
                            dfly_prev_tokens_, na, config_.vocab_size, hidden, 1,
                            dfly_prev_embed_),
                        "dfly batch tree prev embed");
            for (std::uint32_t j = 0u; j < na; ++j) {
              Check(hipMemcpyAsync(
                        dfly_cat_batch_ +
                            static_cast<std::size_t>(j) * 2 * hidden,
                        dfly_hs_batch_ + static_cast<std::size_t>(j) * hidden,
                        static_cast<std::size_t>(hidden) * sizeof(float),
                        hipMemcpyDeviceToDevice, nullptr),
                    "dfly batch tree cat hs");
              Check(hipMemcpyAsync(
                        dfly_cat_batch_ +
                            static_cast<std::size_t>(j) * 2 * hidden + hidden,
                        dfly_prev_embed_ + static_cast<std::size_t>(j) * hidden,
                        static_cast<std::size_t>(hidden) * sizeof(float),
                        hipMemcpyDeviceToDevice, nullptr),
                    "dfly batch tree cat embed");
            }
            CheckKernel(hy4_rms_norm_strided(dfly_cat_batch_,
                                             dfly_corr_hnorm_.as<float>(),
                                             dfly_cat_batch_, na, hidden,
                                             2 * hidden, config_.rms_eps),
                        "dfly batch tree corr hnorm");
            CheckKernel(hy4_rms_norm_strided(
                            dfly_cat_batch_ + hidden,
                            dfly_corr_enorm_.as<float>(),
                            dfly_cat_batch_ + hidden, na, hidden, 2 * hidden,
                            config_.rms_eps),
                        "dfly batch tree corr enorm");
          }
          if (swiglu_ok &&
              hy4_gemv_swiglu(static_cast<int>(corr_gate.type), corr_gate.data,
                              corr_up.data, dfly_cat_batch_, dfly_ffc_, hidden,
                              2 * hidden, 0.0F, na, gemv_scratch_,
                              nullptr) == 0) {
          } else {
            DenseMatmulN(corr_gate, dfly_cat_batch_, dfly_ffa_, hidden, na,
                         2 * hidden);
            DenseMatmulN(corr_up, dfly_cat_batch_, dfly_ffb_, hidden, na,
                         2 * hidden);
            CheckKernel(hy4_swiglu_clamp(
                            dfly_ffa_, dfly_ffb_, dfly_ffc_,
                            static_cast<std::uint64_t>(na) * hidden,
                            std::numeric_limits<float>::infinity()),
                        "dfly batch tree corr swiglu");
          }
          if (use_lc) {
            bool lc_down_done = false;
            if (step6_dfly && dfly_gemv && na <= 8u &&
                (dfly_lc_down_.type == GgmlType::kQ8_0 ||
                 dfly_lc_down_.type == GgmlType::kQ4_K)) {
              lc_down_done =
                  hy4_gemv(static_cast<int>(dfly_lc_down_.type),
                           dfly_lc_down_.data, dfly_ffc_, dfly_lc_low_,
                           dfly_lc_rank_, hidden, na, gemv_scratch_, nullptr) == 0;
            }
            if (!lc_down_done) {
              DenseMatmulN(dfly_lc_down_, dfly_ffc_, dfly_lc_low_, dfly_lc_rank_,
                           na, hidden);
            }
          } else if (dfly_logit_corr_) {
            Check(hipMemcpyAsync(
                      dfly_hk_batch_, dfly_hs_batch_,
                      static_cast<std::size_t>(na) * hidden * sizeof(float),
                      hipMemcpyDeviceToDevice, nullptr),
                  "dfly batch tree lc skip hs");
          } else {
            const bool dfly_corr_dense_add =
                Step31DflyCorrEnabled() && step6_dfly && na >= 9u &&
                na <= kMaxBatchSessions &&
                (corr_down.type == GgmlType::kQ8_0 ||
                 corr_down.type == GgmlType::kQ4_K ||
                 corr_down.type == GgmlType::kQ6_K) &&
                hidden % 16u == 0u && hidden % 256u == 0u &&
                std::getenv("HY4_NO_F16_DENSE") == nullptr &&
                !Hy4FileExists("/tmp/hy4-no-f16-dense-mid") &&
                !Hy4FileExists("/tmp/hy4-no-f16-add") &&
                hy4_f16_dense_add(static_cast<int>(corr_down.type), corr_down.data,
                                  dfly_ffc_, dfly_hk_batch_, hidden, na, hidden,
                                  1u, 0u, dfly_hs_batch_, nullptr) == 0;
            if (!(step6_dfly && dfly_gemv && na <= 8u &&
                  (corr_down.type == GgmlType::kQ8_0 ||
                   corr_down.type == GgmlType::kQ4_K) &&
                  hy4_gemv_add(static_cast<int>(corr_down.type), corr_down.data,
                               dfly_ffc_, dfly_hs_batch_, dfly_hk_batch_, hidden,
                               hidden, na, gemv_scratch_, nullptr) == 0) &&
                !dfly_corr_dense_add) {
              DenseMatmulN(corr_down, dfly_ffc_, dfly_hk_batch_, hidden, na,
                           hidden);
              CheckKernel(hy4_add_rows(dfly_hk_batch_, dfly_hs_batch_,
                                       static_cast<std::uint64_t>(na) * hidden),
                          "dfly batch tree corr add");
            }
          }
        };
        if (!batch_slot_graph) run_eager_slot_corr();
        Hy4Dfly21BaseMap lc_base_map{};
        if (use_lc) {
          for (std::uint32_t j = 0u; j < na; ++j) {
            lc_base_map.row[j] =
                sess_base_off[active_nodes[j].sess] + (k - 1u);
          }
        }

        bool slot_handled = false;
        bool lc_scaled = false;
        if (fuse_tree_slot) {
          EnsureHeadTpScratch(
              std::max<std::uint32_t>(na + 16u, (total_tp + 7u) / 8u));
          const std::uint32_t local_rows = head_rows / 2u;
          const std::size_t row_bytes = RowBytes(head.type, hidden);
          DeviceTensor local = head;
          local.data = static_cast<char*>(head.data) +
                       static_cast<std::size_t>(rank_) * local_rows * row_bytes;
          local.rows = local_rows;
          float* conf_dst = head_tp_buf_ + 8u * na;
          float* meta_pin = dfly_batch_pinned_ + kDflyBatchTreeMetaPinOff;
          const auto fill_meta_pin = [&]() {
            for (std::uint32_t mi = 0u; mi < meta_len; ++mi) {
              meta_pin[mi] = 0.0F;
            }
            if (rank_ == 0u) {
              meta_pin[0] = min_accept;
              meta_pin[1] = no_conf ? 1.0F : 0.0F;
              meta_pin[2] = static_cast<float>(max_nodes_per_sess);
              meta_pin[3] = static_cast<float>(max_frontier_per_sess);
              meta_pin[4] = branch_max_gap;
              meta_pin[5] = branch_min_accept;
              for (std::uint32_t s = 0u; s < ns; ++s) {
                meta_pin[6u + s] = static_cast<float>(anchors[s]);
                meta_pin[6u + ns + s] = static_cast<float>(
                    ((static_cast<std::uint32_t>(states[s]->tokens.size()) &
                      0xFFFFu)
                     << 4) |
                    (capped[s] & 0xFu));
              }
            } else {
              for (std::uint32_t s = 0u; s < ns; ++s) {
                meta_pin[6u + 2u * ns + s] = static_cast<float>(anchors[s]);
                meta_pin[6u + 3u * ns + s] = static_cast<float>(
                    ((static_cast<std::uint32_t>(states[s]->tokens.size()) &
                      0xFFFFu)
                     << 4) |
                    (capped[s] & 0xFu));
              }
            }
          };
          bool lc_top_ok = true;
          bool b3_done = false;
          hipStream_t b3_exec_stream = nullptr;
          if (batch_slot_graph) {
            if (dfly_slot_h2d_ev_recorded_) {
              Check(hipEventSynchronize(dfly_slot_h2d_ev_),
                    "sync dfly slot h2d ev");
            }
            DflyBatchSlotPinned saved_slot = *dfly_batch_slot_pinned_;
            for (std::uint32_t j = 0u; j < na; ++j) {
              dfly_batch_slot_pinned_->slot_meta.active[j] =
                  active_nodes[j].sess;
              dfly_batch_slot_pinned_->slot_meta.prev_tokens[j] =
                  active_nodes[j].token;
              dfly_batch_slot_pinned_->base_rows[j] =
                  sess_base_off[active_nodes[j].sess] + (k - 1u);
            }
            if (k == 1u) fill_meta_pin();
            const int conf_mode =
                (lc_conf && conf_len > 0u) ? (rank_ == 0u ? 1 : 2) : 0;
            DeviceTensor lc_local = DflyLcOutLocal(lc_out, head_rows, true);
            const int lc_type = DflyLcOutTypeCode(lc_out.type);
            auto mix = [](std::uint64_t h, std::uint64_t v) {
              return h ^ (v + 0x9e3779b97f4a7c15ULL + (h << 6u) + (h >> 2u));
            };
            std::uint32_t scale_bits = 0u;
            std::memcpy(&scale_bits, &s_scale, sizeof(scale_bits));
            std::uint64_t batch_slot_key = 0x53333842544c4f54ULL;
            batch_slot_key = mix(batch_slot_key, 1u);
            batch_slot_key = mix(batch_slot_key, k);
            batch_slot_key = mix(batch_slot_key, slot_k);
            batch_slot_key = mix(batch_slot_key, na);
            batch_slot_key = mix(batch_slot_key, ns);
            batch_slot_key = mix(batch_slot_key, conf_len);
            batch_slot_key = mix(batch_slot_key, meta_len);
            batch_slot_key = mix(
                batch_slot_key, static_cast<std::uint32_t>(conf_mode));
            batch_slot_key = mix(batch_slot_key, scale_bits);
            batch_slot_key = mix(batch_slot_key, rank_);
            batch_slot_key = mix(batch_slot_key, local_rows);
            batch_slot_key = mix(
                batch_slot_key, static_cast<std::uint32_t>(lc_type));
            batch_slot_key = mix(
                batch_slot_key,
                reinterpret_cast<std::uintptr_t>(lc_local.data));
            batch_slot_key = mix(
                batch_slot_key,
                static_cast<std::uint32_t>(corr_gate.type));
            batch_slot_key = mix(
                batch_slot_key,
                reinterpret_cast<std::uintptr_t>(corr_gate.data));
            batch_slot_key = mix(
                batch_slot_key,
                reinterpret_cast<std::uintptr_t>(corr_up.data));
            batch_slot_key = mix(
                batch_slot_key,
                static_cast<std::uint32_t>(dfly_lc_down_.type));
            batch_slot_key = mix(
                batch_slot_key,
                reinterpret_cast<std::uintptr_t>(dfly_lc_down_.data));
            batch_slot_key = mix(
                batch_slot_key,
                reinterpret_cast<std::uintptr_t>(dfly_lc_base_logits_));
            batch_slot_key = mix(
                batch_slot_key,
                reinterpret_cast<std::uintptr_t>(dfly_lc_low_));
            batch_slot_key = mix(
                batch_slot_key,
                reinterpret_cast<std::uintptr_t>(dfly_conf_w_.data));
            batch_slot_key = mix(
                batch_slot_key,
                reinterpret_cast<std::uintptr_t>(head_tp_buf_));
            batch_slot_key = mix(
                batch_slot_key,
                reinterpret_cast<std::uintptr_t>(dfly_batch_pinned_));
            batch_slot_key = mix(
                batch_slot_key,
                reinterpret_cast<std::uintptr_t>(dfly_batch_slot_dev_));
            batch_slot_key = mix(
                batch_slot_key,
                reinterpret_cast<std::uintptr_t>(token_embd_.data));
            batch_slot_key = mix(
                batch_slot_key,
                reinterpret_cast<std::uintptr_t>(dfly_xn_));
            batch_slot_key = mix(
                batch_slot_key,
                reinterpret_cast<std::uintptr_t>(dfly_hs_batch_));
            batch_slot_key = mix(
                batch_slot_key,
                reinterpret_cast<std::uintptr_t>(dfly_cat_batch_));
            batch_slot_key = mix(
                batch_slot_key,
                reinterpret_cast<std::uintptr_t>(dfly_ffc_));
            auto run_b3 = [&](hipStream_t s) -> bool {
              if (hy4_dfly_slot_prep_batch_dev(
                      dfly_xn_, token_embd_.data, TypeCode(token_embd_.type),
                      config_.vocab_size, dfly_corr_hnorm_.as<float>(),
                      dfly_corr_enorm_.as<float>(),
                      &dfly_batch_slot_dev_->slot_meta, na, dfly_block_,
                      slot_k, hidden, config_.rms_eps, dfly_hs_batch_,
                      dfly_cat_batch_, s) == 0) {
                return false;
              }
              if (hy4_gemv_swiglu(static_cast<int>(corr_gate.type),
                                  corr_gate.data, corr_up.data,
                                  dfly_cat_batch_, dfly_ffc_, hidden,
                                  2u * hidden, 0.0F, na, gemv_scratch_,
                                  s) != 0) {
                return false;
              }
              if ((na <= 8u ||
                   (!NoStep9() && !NoStep9Idx() && dfly_lc_rank_ <= 256u &&
                    na <= 16u)) &&
                  (dfly_lc_down_.type == GgmlType::kQ8_0 ||
                   dfly_lc_down_.type == GgmlType::kQ4_K ||
                   dfly_lc_down_.type == GgmlType::kQ6_K)) {
                if (hy4_gemv(static_cast<int>(dfly_lc_down_.type),
                             dfly_lc_down_.data, dfly_ffc_, dfly_lc_low_,
                             dfly_lc_rank_, hidden, na, gemv_scratch_,
                             s) != 0) {
                  return false;
                }
              } else {
                try {
                  DenseMatmulN(dfly_lc_down_, dfly_ffc_, dfly_lc_low_,
                               dfly_lc_rank_, na, hidden, nullptr, nullptr, s);
                } catch (...) {
                  if (s == nullptr) throw;
                  return false;
                }
              }
              if (!DflyLcScaleAndConf(s_scale, dfly_hs_batch_, conf_dst,
                                      conf_mode, na, s)) {
                return false;
              }
              if (hy4_dfly21_lc_top2_dev(
                      lc_type, lc_local.data, dfly_lc_low_,
                      dfly_lc_base_logits_,
                      &dfly_batch_slot_dev_->base_rows[0], local_rows, na,
                      dfly_lc_rank_, nullptr, nullptr, nullptr, nullptr,
                      head_tp_buf_, rank_, s) != 0) {
                return false;
              }
              if (k == 1u &&
                  hipMemcpyAsync(conf_dst + conf_len, meta_pin,
                                 static_cast<std::size_t>(meta_len) *
                                     sizeof(float),
                                 hipMemcpyHostToDevice, s) != hipSuccess) {
                return false;
              }
              return true;
            };
            if (RunOrCaptureDflyGraph(batch_slot_key, run_b3,
                                      &b3_exec_stream)) {
              Check(hipEventRecord(dfly_slot_h2d_ev_, b3_exec_stream),
                    "record dfly slot h2d ev");
              dfly_slot_h2d_ev_recorded_ = true;
              slot_handled = true;
              lc_scaled = true;
              b3_done = true;
            } else {
              (void)hipStreamSynchronize(nullptr);
              (void)hipGetLastError();
              *dfly_batch_slot_pinned_ = saved_slot;
              run_eager_slot_corr();
            }
          }
          if (!b3_done) {
            if (use_lc) {
              const int conf_mode =
                  (lc_conf && conf_len > 0u) ? (rank_ == 0u ? 1 : 2) : 0;
              DflyLcScaleAndConf(s_scale, dfly_hs_batch_, conf_dst, conf_mode,
                                 na);
              lc_scaled = true;
              if (conf_len > 0u && !lc_conf) {
                if (rank_ == 0u) {
                  DenseMatmulN(dfly_conf_w_, dfly_hs_batch_, conf_dst, 1u, na,
                               hidden);
                } else {
                  Check(hipMemsetAsync(conf_dst, 0, conf_len * sizeof(float),
                                       nullptr),
                        "dfly batch tree conf clear");
                }
              }
              DeviceTensor lc_local = DflyLcOutLocal(lc_out, head_rows, true);
              const int lc_type = DflyLcOutTypeCode(lc_out.type);
              lc_top_ok =
                  hy4_dfly21_lc_top2(lc_type, lc_local.data, dfly_lc_low_,
                                     dfly_lc_base_logits_, 0u, &lc_base_map,
                                     local_rows, na, dfly_lc_rank_, nullptr,
                                     nullptr, nullptr, nullptr, head_tp_buf_,
                                     rank_, nullptr) == 0;
            } else {
              if (conf_len > 0u) {
                if (rank_ == 0u) {
                  DenseMatmulN(dfly_conf_w_, dfly_hk_batch_, conf_dst, 1u, na,
                               hidden);
                } else {
                  Check(hipMemsetAsync(conf_dst, 0, conf_len * sizeof(float),
                                       nullptr),
                        "dfly batch tree conf clear");
                }
              }
              lc_top_ok =
                  hy4_head_top2(static_cast<int>(local.type), local.data,
                                dfly_hk_batch_, local_rows, na, hidden, nullptr,
                                nullptr, nullptr, nullptr, head_tp_buf_, rank_,
                                nullptr) == 0;
            }
          }
          if (lc_top_ok) {
            if (k == 1u && !b3_done) {
              fill_meta_pin();
              Check(hipMemcpyAsync(conf_dst + conf_len, meta_pin,
                                   meta_len * sizeof(float),
                                   hipMemcpyHostToDevice, nullptr),
                    "dfly batch tree meta upload");
            }
            AllReduceDeviceToPinnedHost(head_tp_buf_, dfly_batch_pinned_,
                                        total_tp, kArLogits,
                                        b3_done ? b3_exec_stream : nullptr,
                                        "dfly batch tree fused host");
            if (k == 1u) {
              const float* mh = dfly_batch_pinned_ + 8u * na + conf_len;
              min_accept = mh[0];
              no_conf = mh[1] >= 0.5F;
              max_nodes_per_sess = std::max<std::uint32_t>(
                  2u, std::min<std::uint32_t>(
                          std::min<std::uint32_t>(kMaxTreeNodes, 64u / ns),
                          static_cast<std::uint32_t>(mh[2] + 0.5F)));
              max_frontier_per_sess = std::max<std::uint32_t>(
                  1u,
                  std::min<std::uint32_t>(
                      std::min<std::uint32_t>(kMaxTreeFrontier,
                                              kMaxBatchSessions / ns),
                      static_cast<std::uint32_t>(mh[3] + 0.5F)));
              branch_max_gap = std::max(0.0F, mh[4]);
              branch_min_accept = std::max(0.0F, std::min(1.0F, mh[5]));
              bool match = true;
              for (std::uint32_t s = 0u; s < ns; ++s) {
                const int a0 = mh[6u + s] >= 0.0F
                                   ? static_cast<int>(mh[6u + s] + 0.5F)
                                   : -1;
                const int a1 =
                    mh[6u + 2u * ns + s] >= 0.0F
                        ? static_cast<int>(mh[6u + 2u * ns + s] + 0.5F)
                        : -2;
                const std::uint32_t c0 =
                    static_cast<std::uint32_t>(mh[6u + ns + s] + 0.5F);
                const std::uint32_t c1 =
                    static_cast<std::uint32_t>(mh[6u + 3u * ns + s] + 0.5F);
                if (a0 != a1 || a0 < 0 || c0 != c1) {
                  match = false;
                  break;
                }
              }
              batch_k1_verified = match;
            }
            if (conf_len > 0u) {
              const float* ch = dfly_batch_pinned_ + 8u * na;
              for (std::uint32_t j = 0u; j < na; ++j) host_conf[j] = ch[j];
            }
            auto dec = [](float f, std::int32_t off) -> std::int32_t {
              return f >= 0.0F ? static_cast<std::int32_t>(f + 0.5F) + off : -1;
            };
            const float* tp = dfly_batch_pinned_;
            for (std::uint32_t j = 0u; j < na; ++j) {
              float v1 = -std::numeric_limits<float>::infinity();
              float v2 = -std::numeric_limits<float>::infinity();
              std::int32_t i1 = -1;
              std::int32_t i2 = -1;
              Top2HostMerge(v1, i1, v2, i2, tp[0u * na + j],
                            dec(tp[1u * na + j], 0));
              Top2HostMerge(v1, i1, v2, i2, tp[2u * na + j],
                            dec(tp[3u * na + j], 0));
              Top2HostMerge(v1, i1, v2, i2, tp[4u * na + j],
                            dec(tp[5u * na + j],
                                static_cast<std::int32_t>(local_rows)));
              Top2HostMerge(v1, i1, v2, i2, tp[6u * na + j],
                            dec(tp[7u * na + j],
                                static_cast<std::int32_t>(local_rows)));
              idx1[j] = i1;
              val1[j] = v1;
              idx2[j] = i2;
              val2[j] = v2;
            }
            slot_handled = true;
          } else {
            batch_all_tp = false;
          }
        }
        if (!slot_handled) {
          if (k == 1u) batch_k1_verified = false;
          batch_all_tp = false;
          const bool need_conf = !no_conf && conf_active;
          if (use_lc) {
            const float fb_scale = lc_scaled ? 1.0F : s_scale;
            const int conf_mode =
                (need_conf && lc_conf)
                    ? ((tp_dfly_head && rank_ != 0u) ? 2 : 1)
                    : 0;
            DflyLcScaleAndConf(fb_scale, dfly_hs_batch_, dfly_conf_batch_,
                               conf_mode, na);
            lc_scaled = true;
            if (need_conf && !lc_conf) {
              if (!tp_dfly_head || rank_ == 0u) {
                DenseMatmulN(dfly_conf_w_, dfly_hs_batch_, dfly_conf_batch_,
                             1u, na, hidden);
              } else {
                Check(hipMemsetAsync(
                          dfly_conf_batch_, 0,
                          static_cast<std::size_t>(na) * sizeof(float),
                          nullptr),
                      "dfly batch tree conf clear");
              }
            }
            if (need_conf) {
              if (tp_dfly_head) {
                AllReduce(dfly_conf_batch_, na, kArSync);
              }
              Check(hipMemcpy(host_conf.data(), dfly_conf_batch_,
                              na * sizeof(float), hipMemcpyDeviceToHost),
                    "dfly batch tree conf host");
            }
            DflyLcTop2Rows(lc_out, head_rows, tp_dfly_head, na, 0u,
                           &lc_base_map, idx1.data(), val1.data(),
                           idx2.data(), val2.data());
          } else {
            if (!no_conf && conf_active) {
              DenseMatmulN(dfly_conf_w_, dfly_hk_batch_, dfly_conf_batch_, 1u,
                           na, hidden);
              Check(hipMemcpy(host_conf.data(), dfly_conf_batch_,
                              na * sizeof(float), hipMemcpyDeviceToHost),
                    "dfly batch tree conf host");
            }
            if (hy4_head_top2(static_cast<int>(head.type), head.data,
                              dfly_hk_batch_, head_rows, na, hidden,
                              tree_top2_idx1_, tree_top2_val1_,
                              tree_top2_idx2_, tree_top2_val2_, nullptr, 0u,
                              nullptr) != 0) {
              return false;
            }
            Check(hipMemcpy(idx1.data(), tree_top2_idx1_,
                            na * sizeof(std::int32_t),
                            hipMemcpyDeviceToHost),
                  "dfly batch tree idx1 host");
            Check(hipMemcpy(idx2.data(), tree_top2_idx2_,
                            na * sizeof(std::int32_t),
                            hipMemcpyDeviceToHost),
                  "dfly batch tree idx2 host");
            Check(hipMemcpy(val1.data(), tree_top2_val1_, na * sizeof(float),
                            hipMemcpyDeviceToHost),
                  "dfly batch tree val1 host");
            Check(hipMemcpy(val2.data(), tree_top2_val2_, na * sizeof(float),
                            hipMemcpyDeviceToHost),
                  "dfly batch tree val2 host");
          }
        }

        struct BatchSurv {
          std::uint32_t j;
          float accept;
        };
        struct BatchSecCand {
          std::uint32_t parent_node;
          int tok2;
          float gap;
          float branch_accept;
          std::uint32_t j;
        };
        std::vector<BatchFrontierNode> next_frontier;
        next_frontier.reserve(kMaxBatchSessions);
        for (std::uint32_t s = 0u; s < ns; ++s) {
          auto& tr = (*out_trees)[s];
          std::vector<BatchSurv> surv;
          for (std::uint32_t j = 0u; j < na; ++j) {
            if (active_nodes[j].sess != s) continue;
            float a = active_nodes[j].path_accept;
            if (!no_conf && conf_active) {
              a *= 1.0F / (1.0F + std::exp(-(host_conf[j] + dfly_conf_b_)));
              if (a < min_accept) continue;
            }
            surv.push_back({j, a});
          }
          if (surv.empty()) continue;
          std::uint32_t sess_next = 0u;
          std::vector<BatchSecCand> secs;
          for (const auto& sv : surv) {
            if (tr.tokens.size() >= max_nodes_per_sess) break;
            const std::uint32_t j = sv.j;
            const std::uint32_t parent = active_nodes[j].node_idx;
            const int t1 = idx1[j];
            if (t1 < 0) continue;
            const std::uint32_t c1 =
                static_cast<std::uint32_t>(tr.tokens.size());
            tr.tokens.push_back(t1);
            tr.parents.push_back(static_cast<std::int32_t>(parent));
            if (sess_next < max_frontier_per_sess) {
              next_frontier.push_back({s, c1, t1, sv.accept});
              ++sess_next;
            }
            const int t2 = idx2[j];
            const float gap = val1[j] - val2[j];
            if (t2 >= 0 && t2 != t1 && gap <= branch_max_gap &&
                sv.accept >= branch_min_accept) {
              const float w2 = std::exp(-std::max(0.0F, gap));
              secs.push_back({parent, t2, gap, sv.accept * w2, j});
            }
          }
          std::sort(secs.begin(), secs.end(),
                    [](const BatchSecCand& a, const BatchSecCand& b) {
                      if (a.gap != b.gap) return a.gap < b.gap;
                      if (a.branch_accept != b.branch_accept) {
                        return a.branch_accept > b.branch_accept;
                      }
                      return a.j < b.j;
                    });
          for (const auto& sc : secs) {
            if (tr.tokens.size() >= max_nodes_per_sess ||
                sess_next >= max_frontier_per_sess) {
              break;
            }
            const std::uint32_t c2 =
                static_cast<std::uint32_t>(tr.tokens.size());
            tr.tokens.push_back(sc.tok2);
            tr.parents.push_back(static_cast<std::int32_t>(sc.parent_node));
            next_frontier.push_back({s, c2, sc.tok2, sc.branch_accept});
            ++sess_next;
          }
        }
        frontier.swap(next_frontier);
        if (frontier.empty()) break;
      }
      for (std::uint32_t s = 0u; s < ns; ++s) {
        RebuildDraftTreeMeta(&(*out_trees)[s]);
      }
      if (out_tp_synced != nullptr) {
        *out_tp_synced = step13_batch_dfly && batch_all_tp && batch_k1_verified;
      }
      if (timing) {
        const auto t3 = std::chrono::steady_clock::now();
        const auto ms = [](auto a, auto b) {
          return std::chrono::duration<double, std::milli>(b - a).count();
        };
        std::uint32_t total_nodes = 0u;
        std::uint32_t branched = 0u;
        for (std::uint32_t s = 0u; s < ns; ++s) {
          total_nodes +=
              static_cast<std::uint32_t>((*out_trees)[s].tokens.size());
          if ((*out_trees)[s].has_branch) ++branched;
        }
        std::fprintf(stderr,
                     "[dfly-batch-tree] sessions=%u fuse=%.1f layers=%.1f "
                     "slots=%.1f total=%.1fms nodes=%u branched=%u\n",
                     ns, ms(t0, t1), ms(t1, t2), ms(t2, t3), ms(t0, t3),
                     total_nodes, branched);
      }
      return true;
    }

    std::vector<int> prev(ns);
    std::vector<float> accept(ns, 1.0F);
    std::vector<bool> going(ns);
    for (std::uint32_t s = 0; s < ns; ++s) {
      prev[s] = anchors[s];
      going[s] = counts[s] > 0;
    }
    EnsureBatchDflyPinned();
    DeviceTensor head = DflyHead();
    const std::uint32_t head_rows = head.rows;
    const bool tp_dfly_head = comm_ && comm_->world_size() == 2 &&
                              (head_rows % 2 == 0) &&
                              !Hy4FileExists("/tmp/hy4-no-tp-head");
    const bool use_lc = UseDfly21Lc();
    const DeviceTensor& lc_out = DflyLcOutProj();
    const bool lc_conf = use_lc && dfly_conf_enabled_ && dfly_conf_with_lc_;
    const bool legacy_conf = dfly_conf_enabled_ && !lc_conf &&
                             (!dfly_logit_corr_ || use_lc);
    const bool conf_active = lc_conf || legacy_conf;
    std::uint32_t sess_base_off[kDflyMaxSessions] = {};
    if (use_lc) {
      DflyComputeBatchBaseLogits(head, head_rows, tp_dfly_head, ns, capped,
                                 sess_base_off);
    }
    const bool step13_batch_dfly =
        !NoStep13() && !NoStep13Dfly() && dfly_batch_pinned_ != nullptr &&
        !Hy4FileExists("/tmp/hy4-no-head-argmax-wmma") &&
        std::getenv("HY4_NO_HEAD_ARGMAX_WMMA") == nullptr;
    bool batch_all_tp =
        step13_batch_dfly && comm_ && comm_->world_size() == 2;
    bool batch_k1_verified = false;
    std::vector<std::uint32_t> active;
    std::vector<float> host_conf(kDflyMaxSessions);
    std::vector<std::int32_t> host_best(kDflyMaxSessions);
    std::vector<std::int32_t> prev_tokens(kDflyMaxSessions);
    for (std::uint32_t k = 1; k <= max_count; ++k) {
      active.clear();
      for (std::uint32_t s = 0; s < ns; ++s) {
        if (going[s] && k <= capped[s]) active.push_back(s);
      }
      const std::uint32_t na = static_cast<std::uint32_t>(active.size());
      if (na == 0) break;
      const std::uint32_t slot_k =
          dfly_sample_from_anchor_ ? (k - 1u) : k;
      if (!tp_dfly_head) batch_all_tp = false;
      float max_act_accept = 0.0F;
      for (std::uint32_t j = 0; j < na; ++j) {
        max_act_accept = std::max(max_act_accept, accept[active[j]]);
      }
      const bool fuse_batch_slot =
          step13_batch_dfly && tp_dfly_head && !NoStep6() &&
          !(na == 1u && Hy4FileExists("/tmp/hy4-no-head-argmax-t1")) &&
          (k == 1u || min_accept <= 0.0F || !conf_active ||
           (!NoStep14() && !NoStep14Head()) ||
           max_act_accept >= min_accept * 1.35F);
      const std::uint32_t conf_len =
          (conf_active && (k == 1u || min_accept > 0.0F)) ? na : 0u;
      const std::uint32_t meta_len = (k == 1u) ? (1u + 4u * ns) : 0u;
      const std::uint32_t total_tp = 4u * na + conf_len + meta_len;
      const DeviceTensor& corr_gate = DflyCorrGate();
      const DeviceTensor& corr_up = DflyCorrUp();
      const DeviceTensor& corr_down = DflyCorrDown();
      const float s_scale =
          (use_lc && (k - 1u) < dfly_lc_slot_scale_.size())
              ? dfly_lc_slot_scale_[k - 1u]
              : 1.0F;
      const bool swiglu_ok =
          std::getenv("HY4_NO_GEMV_DENSE") == nullptr &&
          !Hy4FileExists("/tmp/hy4-no-gemv-dense") &&
          corr_gate.type == corr_up.type &&
          (corr_gate.type == GgmlType::kQ8_0 ||
           corr_gate.type == GgmlType::kQ4_K);
      const bool batch_slot_graph =
          Step38BatchDflyGraphEnabled() && fuse_batch_slot && use_lc &&
          step6_dfly && dfly_batch_slot_pinned_ != nullptr &&
          dfly_batch_slot_dev_ != nullptr && dfly_slot_h2d_ev_ != nullptr &&
          na >= 1u && na <= kMaxBatchSessions &&
          !dfly_corr_attn_ && (lc_conf || conf_len == 0u) && swiglu_ok &&
          (dfly_lc_down_.type == GgmlType::kQ8_0 ||
           dfly_lc_down_.type == GgmlType::kQ4_K ||
           dfly_lc_down_.type == GgmlType::kQ6_K);
      const auto run_eager_slot_corr = [&]() {
        // `hy4_dfly_slot_prep_batch` / `Hy4DflySlotMeta` serve na <= 12 fused.
        if (step6_dfly && na <= kMaxBatchSessions) {
          Hy4DflySlotMeta slot_meta{};
          for (std::uint32_t j = 0; j < na; ++j) {
            slot_meta.active[j] = active[j];
            slot_meta.prev_tokens[j] = prev[active[j]];
          }
          CheckKernel(hy4_dfly_slot_prep_batch(
                          dfly_xn_, token_embd_.data, TypeCode(token_embd_.type),
                          config_.vocab_size, dfly_corr_hnorm_.as<float>(),
                          dfly_corr_enorm_.as<float>(), nullptr, &slot_meta, na,
                          dfly_block_, slot_k, hidden, config_.rms_eps,
                          dfly_hs_batch_, dfly_cat_batch_),
                      "dfly batch slot prep");
        } else {
          for (std::uint32_t j = 0; j < na; ++j) {
            const std::uint32_t s = active[j];
            Check(hipMemcpyAsync(
                      dfly_hs_batch_ + static_cast<std::size_t>(j) * hidden,
                      dfly_xn_ +
                          (static_cast<std::size_t>(s) * dfly_block_ + slot_k) *
                              hidden,
                      static_cast<std::size_t>(hidden) * sizeof(float),
                      hipMemcpyDeviceToDevice, nullptr),
                  "dfly batch gather hs");
            prev_tokens[j] = prev[s];
          }
          Check(hipMemcpy(dfly_prev_tokens_, prev_tokens.data(),
                          static_cast<std::size_t>(na) * sizeof(std::int32_t),
                          hipMemcpyHostToDevice),
                "dfly batch prev tokens");
          CheckKernel(hy4_embedding_batch(
                          token_embd_.data, TypeCode(token_embd_.type),
                          dfly_prev_tokens_, na, config_.vocab_size, hidden, 1,
                          dfly_prev_embed_),
                      "dfly batch prev embed");
          for (std::uint32_t j = 0; j < na; ++j) {
            Check(hipMemcpyAsync(
                      dfly_cat_batch_ +
                          static_cast<std::size_t>(j) * 2 * hidden,
                      dfly_hs_batch_ + static_cast<std::size_t>(j) * hidden,
                      static_cast<std::size_t>(hidden) * sizeof(float),
                      hipMemcpyDeviceToDevice, nullptr),
                  "dfly batch cat hs");
            Check(hipMemcpyAsync(
                      dfly_cat_batch_ +
                          static_cast<std::size_t>(j) * 2 * hidden + hidden,
                      dfly_prev_embed_ + static_cast<std::size_t>(j) * hidden,
                      static_cast<std::size_t>(hidden) * sizeof(float),
                      hipMemcpyDeviceToDevice, nullptr),
                  "dfly batch cat embed");
          }
          CheckKernel(hy4_rms_norm_strided(dfly_cat_batch_,
                                           dfly_corr_hnorm_.as<float>(),
                                           dfly_cat_batch_, na, hidden,
                                           2 * hidden, config_.rms_eps),
                      "dfly batch corr hnorm");
          CheckKernel(hy4_rms_norm_strided(
                          dfly_cat_batch_ + hidden,
                          dfly_corr_enorm_.as<float>(),
                          dfly_cat_batch_ + hidden, na, hidden, 2 * hidden,
                          config_.rms_eps),
                      "dfly batch corr enorm");
        }
        if (swiglu_ok &&
            hy4_gemv_swiglu(static_cast<int>(corr_gate.type), corr_gate.data,
                            corr_up.data, dfly_cat_batch_, dfly_ffc_, hidden,
                            2 * hidden, 0.0F, na, gemv_scratch_, nullptr) == 0) {
        } else {
          DenseMatmulN(corr_gate, dfly_cat_batch_, dfly_ffa_, hidden, na,
                       2 * hidden);
          DenseMatmulN(corr_up, dfly_cat_batch_, dfly_ffb_, hidden, na,
                       2 * hidden);
          CheckKernel(hy4_swiglu_clamp(
                          dfly_ffa_, dfly_ffb_, dfly_ffc_,
                          static_cast<std::uint64_t>(na) * hidden,
                          std::numeric_limits<float>::infinity()),
                      "dfly batch corr swiglu");
        }
        if (use_lc) {
          bool lc_down_done = false;
          if (step6_dfly && dfly_gemv && na <= 8u &&
              (dfly_lc_down_.type == GgmlType::kQ8_0 ||
               dfly_lc_down_.type == GgmlType::kQ4_K)) {
            lc_down_done =
                hy4_gemv(static_cast<int>(dfly_lc_down_.type),
                         dfly_lc_down_.data, dfly_ffc_, dfly_lc_low_,
                         dfly_lc_rank_, hidden, na, gemv_scratch_, nullptr) == 0;
          }
          if (!lc_down_done) {
            DenseMatmulN(dfly_lc_down_, dfly_ffc_, dfly_lc_low_, dfly_lc_rank_,
                         na, hidden);
          }
        } else if (dfly_logit_corr_) {
          Check(hipMemcpyAsync(
                    dfly_hk_batch_, dfly_hs_batch_,
                    static_cast<std::size_t>(na) * hidden * sizeof(float),
                    hipMemcpyDeviceToDevice, nullptr),
                "dfly batch lc skip hs");
        } else {
          const bool dfly_corr_dense_add =
              Step31DflyCorrEnabled() && step6_dfly && na >= 9u &&
              na <= kMaxBatchSessions &&
              (corr_down.type == GgmlType::kQ8_0 ||
               corr_down.type == GgmlType::kQ4_K ||
               corr_down.type == GgmlType::kQ6_K) &&
              hidden % 16u == 0u && hidden % 256u == 0u &&
              std::getenv("HY4_NO_F16_DENSE") == nullptr &&
              !Hy4FileExists("/tmp/hy4-no-f16-dense-mid") &&
              !Hy4FileExists("/tmp/hy4-no-f16-add") &&
              hy4_f16_dense_add(static_cast<int>(corr_down.type), corr_down.data,
                                dfly_ffc_, dfly_hk_batch_, hidden, na, hidden,
                                1u, 0u, dfly_hs_batch_, nullptr) == 0;
          if (!(step6_dfly && dfly_gemv && na <= 8u &&
                (corr_down.type == GgmlType::kQ8_0 ||
                 corr_down.type == GgmlType::kQ4_K) &&
                hy4_gemv_add(static_cast<int>(corr_down.type), corr_down.data,
                             dfly_ffc_, dfly_hs_batch_, dfly_hk_batch_, hidden,
                             hidden, na, gemv_scratch_, nullptr) == 0) &&
              !dfly_corr_dense_add) {
            DenseMatmulN(corr_down, dfly_ffc_, dfly_hk_batch_, hidden, na,
                         hidden);
            CheckKernel(hy4_add_rows(dfly_hk_batch_, dfly_hs_batch_,
                                     static_cast<std::uint64_t>(na) * hidden),
                        "dfly batch corr add");
          }
        }
      };
      if (!batch_slot_graph) run_eager_slot_corr();
      Hy4Dfly21BaseMap lc_base_map{};
      if (use_lc) {
        for (std::uint32_t j = 0; j < na; ++j) {
          lc_base_map.row[j] = sess_base_off[active[j]] + (k - 1u);
        }
      }
      if (dfly_corr_attn_ && corr_layer != nullptr) {
        // Current row k is the next prefix row; rows 0..k-1 are the block
        // keys the batched correction reads.
        for (std::uint32_t j = 0; j < na; ++j) {
          const std::uint32_t s = active[j];
          Check(hipMemcpyAsync(
                    dfly_corr_in_ +
                        (static_cast<std::size_t>(s) * dfly_block_ + k) * 2 *
                            hidden,
                    dfly_cat_batch_ +
                        static_cast<std::size_t>(j) * 2 * hidden,
                    static_cast<std::size_t>(2 * hidden) * sizeof(float),
                    hipMemcpyDeviceToDevice, nullptr),
                "dfly batch corr block in");
        }
        if (Hy4FileExists("/tmp/hy4-dfly-slow-corr")) {
          // Per-session path, kept for a same-boot A/B and for debugging.
          for (std::uint32_t j = 0; j < na; ++j) {
            const std::uint32_t s = active[j];
            const std::int32_t* sel = corr_sel_ptr[s];
            const std::uint32_t n_sel = corr_sel_n[s];
            if (n_sel == 0) continue;
            CheckKernel(hy4_dfly_cells(sel, n_sel, 1, dfly_cells_, n_sel + 1),
                        "dfly batch corr cells");
            DflyGatherTargetKeys(states[s]->kv_cache[corr_kv_layer],
                                 corr_kv_layer, sel, n_sel, latent,
                                 "dfly batch corr keys");
            DflyCorrRow(*corr_layer,
                        dfly_cat_batch_ +
                            static_cast<std::size_t>(j) * 2 * hidden,
                        dfly_corr_in_ + static_cast<std::size_t>(s) *
                                            dfly_block_ * 2 * hidden,
                        corr_sel_pos[s] + k, corr_sel_pos[s], k, n_sel, base,
                        dfly_hk_batch_ + static_cast<std::size_t>(j) * hidden);
          }
        } else {
          DflyCorrBatch(*corr_layer, active, states, k, dfly_cat_batch_,
                        dfly_corr_in_, dfly_hk_batch_, corr_sel_ptr,
                        corr_sel_n, corr_sel_pos, corr_kv_layer, base);
        }
      }
      bool slot_handled = false;
      bool lc_scaled = false;
      if (fuse_batch_slot) {
        EnsureHeadTpScratch(std::max<std::uint32_t>(na + 16u, (total_tp + 7u) / 8u));
        const std::uint32_t local_rows = head_rows / 2u;
        const std::size_t row_bytes = RowBytes(head.type, hidden);
        DeviceTensor local = head;
        local.data = static_cast<char*>(head.data) +
                     static_cast<std::size_t>(rank_) * local_rows * row_bytes;
        local.rows = local_rows;
        float* conf_dst = head_tp_buf_ + 4u * na;
        float* meta_pin = dfly_batch_pinned_ + kDflyBatchMetaPinOff;
        const auto fill_meta_pin = [&]() {
          for (std::uint32_t m_idx = 0u; m_idx < meta_len; ++m_idx) {
            meta_pin[m_idx] = 0.0F;
          }
          if (rank_ == 0u) {
            meta_pin[0] = min_accept;
            for (std::uint32_t s = 0u; s < ns; ++s) {
              meta_pin[1u + s] = static_cast<float>(anchors[s]);
              meta_pin[1u + ns + s] = static_cast<float>(
                  ((static_cast<std::uint32_t>(states[s]->tokens.size()) &
                    0xFFFFu)
                   << 4) |
                  (capped[s] & 0xFu));
            }
          } else {
            for (std::uint32_t s = 0u; s < ns; ++s) {
              meta_pin[1u + 2u * ns + s] = static_cast<float>(anchors[s]);
              meta_pin[1u + 3u * ns + s] = static_cast<float>(
                  ((static_cast<std::uint32_t>(states[s]->tokens.size()) &
                    0xFFFFu)
                   << 4) |
                  (capped[s] & 0xFu));
            }
          }
        };
        bool lc_top_ok = true;
        bool b3_done = false;
        hipStream_t b3_exec_stream = nullptr;
        if (batch_slot_graph) {
          if (dfly_slot_h2d_ev_recorded_) {
            Check(hipEventSynchronize(dfly_slot_h2d_ev_),
                  "sync dfly slot h2d ev");
          }
          DflyBatchSlotPinned saved_slot = *dfly_batch_slot_pinned_;
          for (std::uint32_t j = 0u; j < na; ++j) {
            dfly_batch_slot_pinned_->slot_meta.active[j] = active[j];
            dfly_batch_slot_pinned_->slot_meta.prev_tokens[j] =
                prev[active[j]];
            dfly_batch_slot_pinned_->base_rows[j] =
                sess_base_off[active[j]] + (k - 1u);
          }
          if (k == 1u) fill_meta_pin();
          const int conf_mode =
              (lc_conf && conf_len > 0u) ? (rank_ == 0u ? 1 : 2) : 0;
          DeviceTensor lc_local = DflyLcOutLocal(lc_out, head_rows, true);
          const int lc_type = DflyLcOutTypeCode(lc_out.type);
          auto mix = [](std::uint64_t h, std::uint64_t v) {
            return h ^ (v + 0x9e3779b97f4a7c15ULL + (h << 6u) + (h >> 2u));
          };
          std::uint32_t scale_bits = 0u;
          std::memcpy(&scale_bits, &s_scale, sizeof(scale_bits));
          std::uint64_t batch_slot_key = 0x533338424c4c4f54ULL;
          batch_slot_key = mix(batch_slot_key, 0u);
          batch_slot_key = mix(batch_slot_key, k);
          batch_slot_key = mix(batch_slot_key, slot_k);
          batch_slot_key = mix(batch_slot_key, na);
          batch_slot_key = mix(batch_slot_key, ns);
          batch_slot_key = mix(batch_slot_key, conf_len);
          batch_slot_key = mix(batch_slot_key, meta_len);
          batch_slot_key = mix(
              batch_slot_key, static_cast<std::uint32_t>(conf_mode));
          batch_slot_key = mix(batch_slot_key, scale_bits);
          batch_slot_key = mix(batch_slot_key, rank_);
          batch_slot_key = mix(batch_slot_key, local_rows);
          batch_slot_key = mix(
              batch_slot_key, static_cast<std::uint32_t>(lc_type));
          batch_slot_key = mix(
              batch_slot_key,
              reinterpret_cast<std::uintptr_t>(lc_local.data));
          batch_slot_key = mix(
              batch_slot_key,
              static_cast<std::uint32_t>(corr_gate.type));
          batch_slot_key = mix(
              batch_slot_key,
              reinterpret_cast<std::uintptr_t>(corr_gate.data));
          batch_slot_key = mix(
              batch_slot_key,
              reinterpret_cast<std::uintptr_t>(corr_up.data));
          batch_slot_key = mix(
              batch_slot_key,
              static_cast<std::uint32_t>(dfly_lc_down_.type));
          batch_slot_key = mix(
              batch_slot_key,
              reinterpret_cast<std::uintptr_t>(dfly_lc_down_.data));
          batch_slot_key = mix(
              batch_slot_key,
              reinterpret_cast<std::uintptr_t>(dfly_lc_base_logits_));
          batch_slot_key = mix(
              batch_slot_key,
              reinterpret_cast<std::uintptr_t>(dfly_lc_low_));
          batch_slot_key = mix(
              batch_slot_key,
              reinterpret_cast<std::uintptr_t>(dfly_conf_w_.data));
          batch_slot_key = mix(
              batch_slot_key,
              reinterpret_cast<std::uintptr_t>(head_tp_buf_));
          batch_slot_key = mix(
              batch_slot_key,
              reinterpret_cast<std::uintptr_t>(dfly_batch_pinned_));
          batch_slot_key = mix(
              batch_slot_key,
              reinterpret_cast<std::uintptr_t>(dfly_batch_slot_dev_));
          batch_slot_key = mix(
              batch_slot_key,
              reinterpret_cast<std::uintptr_t>(token_embd_.data));
          batch_slot_key = mix(
              batch_slot_key,
              reinterpret_cast<std::uintptr_t>(dfly_xn_));
          batch_slot_key = mix(
              batch_slot_key,
              reinterpret_cast<std::uintptr_t>(dfly_hs_batch_));
          batch_slot_key = mix(
              batch_slot_key,
              reinterpret_cast<std::uintptr_t>(dfly_cat_batch_));
          batch_slot_key = mix(
              batch_slot_key,
              reinterpret_cast<std::uintptr_t>(dfly_ffc_));
          auto run_b3 = [&](hipStream_t s) -> bool {
            if (hy4_dfly_slot_prep_batch_dev(
                    dfly_xn_, token_embd_.data, TypeCode(token_embd_.type),
                    config_.vocab_size, dfly_corr_hnorm_.as<float>(),
                    dfly_corr_enorm_.as<float>(),
                    &dfly_batch_slot_dev_->slot_meta, na, dfly_block_, slot_k,
                    hidden, config_.rms_eps, dfly_hs_batch_, dfly_cat_batch_,
                    s) == 0) {
              return false;
            }
            if (hy4_gemv_swiglu(static_cast<int>(corr_gate.type),
                                corr_gate.data, corr_up.data, dfly_cat_batch_,
                                dfly_ffc_, hidden, 2u * hidden, 0.0F, na,
                                gemv_scratch_, s) != 0) {
              return false;
            }
            if ((na <= 8u ||
                 (!NoStep9() && !NoStep9Idx() && dfly_lc_rank_ <= 256u &&
                  na <= 16u)) &&
                (dfly_lc_down_.type == GgmlType::kQ8_0 ||
                 dfly_lc_down_.type == GgmlType::kQ4_K ||
                 dfly_lc_down_.type == GgmlType::kQ6_K)) {
              if (hy4_gemv(static_cast<int>(dfly_lc_down_.type),
                           dfly_lc_down_.data, dfly_ffc_, dfly_lc_low_,
                           dfly_lc_rank_, hidden, na, gemv_scratch_, s) != 0) {
                return false;
              }
            } else {
              try {
                DenseMatmulN(dfly_lc_down_, dfly_ffc_, dfly_lc_low_,
                             dfly_lc_rank_, na, hidden, nullptr, nullptr, s);
              } catch (...) {
                if (s == nullptr) throw;
                return false;
              }
            }
            if (!DflyLcScaleAndConf(s_scale, dfly_hs_batch_, conf_dst,
                                    conf_mode, na, s)) {
              return false;
            }
            if (hy4_dfly21_lc_argmax_dev(
                    lc_type, lc_local.data, dfly_lc_low_,
                    dfly_lc_base_logits_,
                    &dfly_batch_slot_dev_->base_rows[0], local_rows, na,
                    dfly_lc_rank_, nullptr, head_tp_buf_, rank_, s) != 0) {
              return false;
            }
            if (k == 1u &&
                hipMemcpyAsync(conf_dst + conf_len, meta_pin,
                               static_cast<std::size_t>(meta_len) *
                                   sizeof(float),
                               hipMemcpyHostToDevice, s) != hipSuccess) {
              return false;
            }
            return true;
          };
          if (RunOrCaptureDflyGraph(batch_slot_key, run_b3,
                                    &b3_exec_stream)) {
            Check(hipEventRecord(dfly_slot_h2d_ev_, b3_exec_stream),
                  "record dfly slot h2d ev");
            dfly_slot_h2d_ev_recorded_ = true;
            slot_handled = true;
            lc_scaled = true;
            b3_done = true;
          } else {
            (void)hipStreamSynchronize(nullptr);
            (void)hipGetLastError();
            *dfly_batch_slot_pinned_ = saved_slot;
            run_eager_slot_corr();
          }
        }
        if (!b3_done) {
          if (use_lc) {
            const int conf_mode =
                (lc_conf && conf_len > 0u) ? (rank_ == 0u ? 1 : 2) : 0;
            DflyLcScaleAndConf(s_scale, dfly_hs_batch_, conf_dst, conf_mode, na);
            lc_scaled = true;
            if (conf_len > 0u && !lc_conf) {
              if (rank_ == 0u) {
                DenseMatmulN(dfly_conf_w_, dfly_hs_batch_, conf_dst, 1u, na,
                             hidden);
              } else {
                Check(hipMemsetAsync(conf_dst, 0, conf_len * sizeof(float),
                                     nullptr),
                      "dfly batch fused conf clear");
              }
            }
            DeviceTensor lc_local = DflyLcOutLocal(lc_out, head_rows, true);
            const int lc_type = DflyLcOutTypeCode(lc_out.type);
            lc_top_ok = hy4_dfly21_lc_argmax(
                            lc_type, lc_local.data, dfly_lc_low_,
                            dfly_lc_base_logits_, 0u, &lc_base_map, local_rows,
                            na, dfly_lc_rank_, nullptr, head_tp_buf_, rank_,
                            nullptr) == 0;
          } else {
            if (conf_len > 0u) {
              if (rank_ == 0u) {
                DenseMatmulN(dfly_conf_w_, dfly_hk_batch_, conf_dst, 1u, na,
                             hidden);
              } else {
                Check(hipMemsetAsync(conf_dst, 0, conf_len * sizeof(float),
                                     nullptr),
                      "dfly batch fused conf clear");
              }
            }
            lc_top_ok =
                hy4_head_argmax(static_cast<int>(local.type), local.data,
                                dfly_hk_batch_, local_rows, na, hidden, nullptr,
                                head_tp_buf_, rank_, nullptr) == 0;
          }
        }
        if (lc_top_ok) {
          if (k == 1u && !b3_done) {
            fill_meta_pin();
            Check(hipMemcpyAsync(conf_dst + conf_len, meta_pin,
                                 meta_len * sizeof(float),
                                 hipMemcpyHostToDevice, nullptr),
                  "dfly batch fused meta upload");
          }
          AllReduceDeviceToPinnedHost(head_tp_buf_, dfly_batch_pinned_,
                                      total_tp, kArLogits,
                                      b3_done ? b3_exec_stream : nullptr,
                                      "dfly batch fused host");
          if (k == 1u) {
            const float* mh = dfly_batch_pinned_ + 4u * na + conf_len;
            min_accept = mh[0];
            bool match = true;
            for (std::uint32_t s = 0u; s < ns; ++s) {
              const int a0 = mh[1u + s] >= 0.0F
                                 ? static_cast<int>(mh[1u + s] + 0.5F)
                                 : -1;
              const int a1 = mh[1u + 2u * ns + s] >= 0.0F
                                 ? static_cast<int>(mh[1u + 2u * ns + s] + 0.5F)
                                 : -2;
              const std::uint32_t c0 =
                  static_cast<std::uint32_t>(mh[1u + ns + s] + 0.5F);
              const std::uint32_t c1 =
                  static_cast<std::uint32_t>(mh[1u + 3u * ns + s] + 0.5F);
              if (a0 != a1 || a0 < 0 || c0 != c1) {
                match = false;
                break;
              }
            }
            batch_k1_verified = match;
          }
          if (min_accept > 0.0F && conf_active) {
            const float* ch = dfly_batch_pinned_ + 4u * na;
            std::uint32_t kept = 0u;
            for (std::uint32_t j = 0u; j < na; ++j) {
              const std::uint32_t s = active[j];
              accept[s] *= 1.0F / (1.0F + std::exp(-(ch[j] + dfly_conf_b_)));
              if (accept[s] < min_accept) {
                going[s] = false;
              } else {
                ++kept;
              }
            }
            if (kept == 0u) break;
          }
          const float* tp = dfly_batch_pinned_;
          for (std::uint32_t j = 0u; j < na; ++j) {
            const float v0 = tp[j];
            const std::int32_t i0 =
                static_cast<std::int32_t>(tp[na + j] + 0.5F);
            const float v1 = tp[2u * na + j];
            const std::int32_t i1 =
                static_cast<std::int32_t>(tp[3u * na + j] + 0.5F) +
                static_cast<std::int32_t>(local_rows);
            host_best[j] = (v1 > v0) ? i1 : i0;
          }
          slot_handled = true;
        } else {
          batch_all_tp = false;
        }
      }
      if (!slot_handled) {
        if (k == 1u) batch_k1_verified = false;
        const bool need_conf = min_accept > 0.0F && conf_active;
        if (use_lc) {
          const float fb_scale = lc_scaled ? 1.0F : s_scale;
          const int conf_mode =
              (need_conf && lc_conf)
                  ? ((tp_dfly_head && rank_ != 0u) ? 2 : 1)
                  : 0;
          DflyLcScaleAndConf(fb_scale, dfly_hs_batch_, dfly_conf_batch_,
                             conf_mode, na);
          lc_scaled = true;
          if (need_conf && !lc_conf) {
            if (!tp_dfly_head || rank_ == 0u) {
              DenseMatmulN(dfly_conf_w_, dfly_hs_batch_, dfly_conf_batch_, 1u,
                           na, hidden);
            } else {
              Check(hipMemsetAsync(
                        dfly_conf_batch_, 0,
                        static_cast<std::size_t>(na) * sizeof(float),
                        nullptr),
                    "dfly batch conf clear");
            }
          }
          if (need_conf) {
            if (tp_dfly_head) AllReduce(dfly_conf_batch_, na, kArSync);
            Check(hipMemcpy(host_conf.data(), dfly_conf_batch_,
                            static_cast<std::size_t>(na) * sizeof(float),
                            hipMemcpyDeviceToHost),
                  "dfly batch confidence");
            std::uint32_t kept = 0;
            for (std::uint32_t j = 0; j < na; ++j) {
              const std::uint32_t s = active[j];
              accept[s] *= 1.0F / (1.0F + std::exp(-(host_conf[j] +
                                                    dfly_conf_b_)));
              if (accept[s] < min_accept) {
                going[s] = false;
              } else {
                ++kept;
              }
            }
            if (kept == 0) break;
          }
          DflyLcArgmaxRows(lc_out, head_rows, tp_dfly_head, na, 0u,
                           &lc_base_map, dfly_argmax_batch_);
        } else {
          if (min_accept > 0.0F && conf_active) {
            DenseMatmulN(dfly_conf_w_, dfly_hk_batch_, dfly_conf_batch_, 1,
                         na, hidden);
            if (tp_dfly_head) {
              if (rank_ != 0) {
                Check(hipMemsetAsync(
                          dfly_conf_batch_, 0,
                          static_cast<std::size_t>(na) * sizeof(float),
                          nullptr),
                      "dfly batch conf clear");
              }
              AllReduce(dfly_conf_batch_, na, kArSync);
            }
            Check(hipMemcpy(host_conf.data(), dfly_conf_batch_,
                            static_cast<std::size_t>(na) * sizeof(float),
                            hipMemcpyDeviceToHost),
                  "dfly batch confidence");
            std::uint32_t kept = 0;
            for (std::uint32_t j = 0; j < na; ++j) {
              const std::uint32_t s = active[j];
              accept[s] *= 1.0F / (1.0F + std::exp(-(host_conf[j] +
                                                    dfly_conf_b_)));
              if (accept[s] < min_accept) {
                going[s] = false;
              } else {
                ++kept;
              }
            }
            if (kept == 0) break;
          }
          HeadArgmaxRows(head, dfly_hk_batch_, dfly_logits_batch_, head_rows,
                         na, hidden, dfly_argmax_batch_, tp_dfly_head);
        }
        Check(hipMemcpy(host_best.data(), dfly_argmax_batch_,
                        static_cast<std::size_t>(na) * sizeof(std::int32_t),
                        hipMemcpyDeviceToHost),
              "dfly batch best");
      }
      for (std::uint32_t j = 0; j < na; ++j) {
        const std::uint32_t s = active[j];
        if (!going[s]) continue;
        drafts[s].push_back(host_best[j]);
        prev[s] = host_best[j];
      }
    }
    if (out_tp_synced != nullptr) {
      *out_tp_synced = batch_all_tp && batch_k1_verified;
    }
    if (timing) {
      const auto t3 = std::chrono::steady_clock::now();
      const auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
      };
      std::uint32_t produced = 0;
      for (const auto& d : drafts) produced += d.size();
      std::fprintf(stderr,
                   "[dfly-batch] sessions=%u fuse=%.1f layers=%.1f slots=%.1f "
                   "total=%.1fms drafts=%u\n",
                   ns, ms(t0, t1), ms(t1, t2), ms(t2, t3), ms(t0, t3),
                   produced);
    }
    return true;
  }

std::vector<int> Hy4Engine::Impl::DraftNext(State& state, int anchor, std::uint32_t count) {
    if (!dfly_loaded_ || state.spec_h == nullptr || !state.spec_valid ||
        count == 0) {
      return {};
    }
    current_ = &state;
    return DflyDraft(state, anchor, count, 0.0F);
  }

bool Hy4Engine::Impl::LookupBatchPld(State& state, int anchor, std::uint32_t max_out,
                      std::vector<int>* out_tokens,
                      std::uint32_t* out_match_len, bool* out_unique) {
    if (out_tokens != nullptr) out_tokens->clear();
    if (out_match_len != nullptr) *out_match_len = 0u;
    if (out_unique != nullptr) *out_unique = false;
    if (max_out == 0u || rank_ != 0u) return false;
    if (!Step26BatchPldEnabled()) return false;
    const bool cooldown_heal_only = CanBytePldHealDuringCooldown(state);
    if (state.pld_cooldown != 0u && !cooldown_heal_only) return false;
    if (state.tokens.size() < 4u) return false;
    if (state.HasVisionRope() &&
        !(Step34PostVisionSpecEnabled() && PostImageTreeSafe(state))) {
      return false;
    }
    std::vector<int> cont;
    std::vector<int> alt;
    std::uint32_t mlen = 0u;
    bool from_byte_pld = false;
    bool subtoken_healed = false;
    LookupPromptNgram(state, std::span<const int>(&anchor, 1), max_out, &cont,
                      &mlen, &alt, &from_byte_pld, &subtoken_healed);
    if (cooldown_heal_only && !(from_byte_pld && subtoken_healed)) return false;
    if (cont.size() < 2u) return false;
    const bool unique = alt.empty();
    const bool high_conf =
        unique &&
        ((mlen >= 8u) || (mlen >= 6u && state.pld_streak >= 1u));
    if (!high_conf) return false;
    if (out_match_len != nullptr) *out_match_len = mlen;
    if (out_unique != nullptr) *out_unique = true;
    if (out_tokens != nullptr) *out_tokens = std::move(cont);
    return true;
  }

void Hy4Engine::Impl::UpdatePldBypassCooldown(State& state,
                                      std::uint32_t accepted) noexcept {
    const bool had_streak = (state.pld_streak >= 1u);
    if (!Step42DualBranchPldEnabled()) {
      if (accepted >= 3u) {
        ++state.pld_streak;
        state.pld_fail_shift = 0u;
        state.pld_cooldown = 0u;
        state.pld_just_broke_streak = false;
      } else {
        state.pld_streak = 0u;
        state.pld_cooldown =
            6u << std::min<std::uint32_t>(state.pld_fail_shift, 3u);
        ++state.pld_fail_shift;
        state.pld_just_broke_streak = had_streak;
      }
      return;
    }
    if (accepted >= 3u) {
      ++state.pld_streak;
      state.pld_fail_shift = 0u;
      state.pld_cooldown = 0u;
      state.pld_just_broke_streak = false;
    } else if (accepted == 2u) {
      state.pld_streak = 0u;
      state.pld_fail_shift = 0u;
      state.pld_cooldown = 0u;
      state.pld_just_broke_streak = false;
    } else if (accepted == 1u) {
      state.pld_streak = 0u;
      state.pld_cooldown = 1u;
      state.pld_just_broke_streak = had_streak;
    } else {
      state.pld_streak = 0u;
      state.pld_cooldown =
          2u << std::min<std::uint32_t>(state.pld_fail_shift, 2u);
      ++state.pld_fail_shift;
      state.pld_just_broke_streak = had_streak;
    }
  }

void Hy4Engine::Impl::NoteBatchPldOutcome(State& state, bool used_pld,
                           std::uint32_t accepted) {
    if (rank_ != 0u) return;
    if (used_pld) {
      UpdatePldBypassCooldown(state, accepted);
    } else if (state.pld_cooldown > 0u) {
      --state.pld_cooldown;
      state.pld_just_broke_streak = false;
    }
  }

std::uint32_t Hy4Engine::Impl::DflyLayerCount() const noexcept {
    return static_cast<std::uint32_t>(dfly_layers_.size());
  }

}  // namespace gufo::models::hy4_flash
