#include "src/models/hy4_flash/engine_impl.hpp"

namespace gufo::models::hy4_flash {

std::span<const std::byte> Hy4Engine::Impl::BorrowKvRowsView(
      const State& state, std::uint32_t layer, std::size_t first,
      std::size_t end) const noexcept {
    if (!Step44BorrowRowsEnabled()) return {};
    if (layer >= run_layers_ || layer >= state.kv_cache.size() ||
        layers_[layer].is_swa || state.kv_cache[layer] == nullptr ||
        state.kv_region == nullptr ||
        first >= end || end > state.kv_region->backed_rows()) {
      return {};
    }
    const std::size_t row_bytes = KvRowBytes(layer);
    return {static_cast<const std::byte*>(state.kv_cache[layer]) +
                first * row_bytes,
            (end - first) * row_bytes};
  }

std::span<const std::byte> Hy4Engine::Impl::BorrowIndexerPoolRowsView(
      const State& state, std::uint32_t layer, std::size_t first,
      std::size_t end) const noexcept {
    if (!Step44BorrowRowsEnabled()) return {};
    if (layer >= run_layers_ || !layers_[layer].owns_indexer ||
        layer >= state.indexers.size() ||
        state.indexers[layer].pool == nullptr ||
        state.pool_region == nullptr || first >= end ||
        end > state.pool_region->backed_rows()) {
      return {};
    }
    const std::size_t row_bytes = IndexerRowBytes();
    return {reinterpret_cast<const std::byte*>(state.indexers[layer].pool) +
                first * row_bytes,
            (end - first) * row_bytes};
  }

void Hy4Engine::Impl::Reset(State& state) {
    if (state.on_reset) state.on_reset();
    // Never touch `current_` here: cache invalidation can run on a worker
    // thread while another session executes a forward pass through `current_`.
    state.spec_valid = false;
    state.restored_spec_valid = false;
    state.restored_logits.clear();
    state.dfly_tap_rows = 0;
    state.dfly_tap_row = 0;
    state.dfly_tap_base = 0;
    state.in_pass_positions.clear();
    state.in_pass_privates.clear();
    state.capture_boundary_index.reset();
    // Step 26 boundary fix: flush this session's staged batched commits before
    // its `tokens` go away. The tail is usually shorter than the 32-token flush
    // threshold but it is real generated text, so a finished short session must
    // still reach the cross-session corpus.
    FlushCorpusBuffer(state);
    ResetNgramIndex(state);
    state.vision_prompt.reset();
    state.encoded_images.clear();
    state.rope = {};
    state.rope_prefix_len = 0;
    state.rope_delta = 0;
    state.rope_images_count = 0;
    state.tokens.clear();
    // A K/V region allocated whole is zeroed as it was at creation. The
    // pages of a demand-mapped one go back to the pool: a session that lost
    // its state has no rows to keep, and its next write maps zero pages.
    // (Unmapping a page takes tens of microseconds here; a remap from the
    // pool no device drain.) The regions are trimmed first, so the account's
    // own trim releases nothing and tells no peer of a reclaim it did not
    // make.
    {
      std::lock_guard<std::mutex> stream_lock(reset_stream_mu_);
      if (reset_stream_ == nullptr) {
        if (hipStreamCreateWithFlags(&reset_stream_, hipStreamNonBlocking) !=
            hipSuccess) {
          (void)hipGetLastError();
          reset_stream_ = nullptr;
        }
      }
      const auto zero_dev = [&](void* ptr, std::size_t bytes,
                                const char* what) {
        if (reset_stream_ != nullptr) {
          Check(hipMemsetAsync(ptr, 0, bytes, reset_stream_), what);
        } else {
          Check(hipMemset(ptr, 0, bytes), what);
        }
      };
      if (state.account) {
        if (state.kv_region) state.kv_region->TrimTo(0);
        if (state.pool_region) state.pool_region->TrimTo(0);
        if (state.pool_f16_region) state.pool_f16_region->TrimTo(0);
        (void)state.account->TrimTo(0);
      } else if (state.kv_region) {
        zero_dev(state.kv_region->data(), state.kv_region->bytes(),
                 "reset kv region");
      }
      for (std::uint32_t il = 0; il < run_layers_; ++il) {
        if (layers_[il].is_swa)
          zero_dev(state.kv_cache[il],
                   static_cast<std::size_t>(SwaRows()) * KvRowBytes(il),
                   "reset sliding-window kv");
        if (layers_[il].owns_indexer) {
          IndexerState& st = state.indexers[il];
          const std::size_t iv_bytes =
              static_cast<std::size_t>(IndexerRingRows()) *
              config_.indexer_head_dim * sizeof(float);
          zero_dev(st.iv, iv_bytes, "reset indexer iv");
          zero_dev(st.ig, iv_bytes, "reset indexer ig");
          st.pool_count = 0;
          st.pool_f16_synced = 0;
        }
      }
      if (reset_stream_ != nullptr) {
        Check(hipStreamSynchronize(reset_stream_), "reset stream sync");
      }
    }
  }

std::size_t Hy4Engine::Impl::FixedStateBytesImpl() const {
    std::size_t total = TokensBytes();
    for (std::uint32_t il = 0; il < run_layers_; ++il) {
      if (layers_[il].is_swa) total += KvBytesFor(il);
      if (layers_[il].owns_indexer) {
        total += static_cast<std::size_t>(IndexerRingRows()) *
                 config_.indexer_head_dim * sizeof(float) * 2;
        total += static_cast<std::size_t>(MaxIndexerPools()) * sizeof(float);
      }
    }
    return total;
  }

std::size_t Hy4Engine::Impl::DemandStateBytesImpl() const {
    std::size_t total = 0;
    for (std::uint32_t il = 0; il < run_layers_; ++il) {
      if (!layers_[il].is_swa) total += KvBytesFor(il);
      if (layers_[il].owns_indexer) {
        total += static_cast<std::size_t>(MaxIndexerPools()) *
                 config_.indexer_head_dim *
                 (sizeof(float) + sizeof(__half));
      }
    }
    return total;
  }

std::size_t Hy4Engine::Impl::SerializedStateBytesImpl() const {
    std::size_t total = TokensBytes();
    for (std::uint32_t il = 0; il < run_layers_; ++il) {
      total += KvBytesFor(il);
      if (layers_[il].owns_indexer) {
        total += static_cast<std::size_t>(IndexerRingRows()) *
                 config_.indexer_head_dim * sizeof(float) * 2;
        total += static_cast<std::size_t>(MaxIndexerPools()) *
                 config_.indexer_head_dim * sizeof(float);
      }
    }
    return total;
  }

std::size_t Hy4Engine::Impl::StateBytesImpl() const {
    return SerializedStateBytesImpl();
  }

void Hy4Engine::Impl::CopyRegionOut(const StateRegion& region, std::size_t offset,
                     std::span<std::byte> out) const {
    const std::size_t first = std::max(offset, region.offset);
    const std::size_t end =
        std::min(offset + out.size(), region.offset + region.bytes);
    if (first >= end) return;
    const std::size_t length = end - first;
    const auto* source =
        static_cast<const std::byte*>(region.data) + (first - region.offset);
    auto* dest = out.data() + (first - offset);
    if (region.host) {
      std::memcpy(dest, source, length);
    } else {
      Check(hipMemcpy(dest, source, length, hipMemcpyHostToDevice),
            "state capture");
    }
  }

void Hy4Engine::Impl::CopyRegionIn(StateRegion region, std::size_t offset,
                    std::span<const std::byte> in) {
    const std::size_t first = std::max(offset, region.offset);
    const std::size_t end =
        std::min(offset + in.size(), region.offset + region.bytes);
    if (first >= end) return;
    const std::size_t length = end - first;
    const auto* source = in.data() + (first - offset);
    auto* dest =
        static_cast<std::byte*>(const_cast<void*>(region.data)) +
        (first - region.offset);
    if (region.host) {
      std::memcpy(dest, source, length);
    } else {
      Check(hipMemcpy(dest, source, length, hipMemcpyHostToDevice),
            "state restore");
    }
  }

std::size_t Hy4Engine::Impl::RoundedStateBytes() const {
    return (StateBytesImpl() + 4095) / 4096 * 4096;
  }

std::size_t Hy4Engine::Impl::StateBytes() const { return RoundedStateBytes(); }

void Hy4Engine::Impl::CaptureStatePiece(const State& state, std::size_t offset,
                         std::span<std::byte> out) const {
    if (offset > RoundedStateBytes() || out.size() > RoundedStateBytes() - offset)
      throw std::invalid_argument("state capture range is out of bounds");
    // Pages the session never wrote are not mapped: reading them faults.
    if (state.kv_region && state.kv_region->demand_mapped())
      throw std::logic_error("a demand-mapped session has no whole-state image");
    capture_count_ = state.tokens.size();
    std::fill(state.token_scratch.begin(), state.token_scratch.end(), 0);
    std::copy(state.tokens.begin(), state.tokens.end(),
              state.token_scratch.begin());
    ForEachRegion(state, true, [&](const StateRegion& region) {
      CopyRegionOut(region, offset, out);
    });
    if (offset + out.size() > StateBytesImpl()) {
      const std::size_t first =
          offset >= StateBytesImpl() ? 0 : StateBytesImpl() - offset;
      std::fill(out.begin() + static_cast<std::ptrdiff_t>(first), out.end(),
                std::byte{});
    }
  }

void Hy4Engine::Impl::LoadStatePiece(State& state, std::size_t offset,
                      std::span<const std::byte> in) {
    if (offset > RoundedStateBytes() || in.size() > RoundedStateBytes() - offset)
      throw std::invalid_argument("state restore range is out of bounds");
    if (state.kv_region && state.kv_region->demand_mapped())
      throw std::logic_error("a demand-mapped session has no whole-state image");
    if (state.on_overwrite) state.on_overwrite(0, context_);
    ForEachRegion(state, false,
                  [&](StateRegion region) { CopyRegionIn(region, offset, in); });
  }

void Hy4Engine::Impl::CommitRestore(State& state) {
    state.spec_valid = false;
    state.restored_logits.clear();
    const std::size_t count = std::min<std::size_t>(
        state.restored_tokens,
        static_cast<std::size_t>(context_));
    state.tokens.assign(state.token_scratch.begin(),
                        state.token_scratch.begin() + count);
    ResetNgramIndex(state);
    for (std::uint32_t il = 0; il < run_layers_; ++il) {
      if (layers_[il].owns_indexer) {
        state.indexers[il].pool_count = static_cast<std::uint32_t>(
            count / std::max<std::uint32_t>(1, config_.indexer_kpool));
        state.indexers[il].pool_f16_synced = 0;
      }
    }
  }

void Hy4Engine::Impl::CopyRowsDevice(const void* src, std::size_t row_bytes,
                      std::size_t ring_rows, std::size_t first,
                      std::size_t end, std::span<std::byte> out,
                      gufo::hip::TransferStream* transfer) const {
    const std::size_t count = end - first;
    if (count == 0) return;
    const auto copy_to_host = [&](void* d, const void* s, std::size_t bytes,
                                  const char* what) {
      if (transfer != nullptr) {
        Check(gufo::hip::CopySnapshotToHost(d, s, bytes, transfer->Native()),
              what);
      } else {
        Check(hipMemcpy(d, s, bytes, hipMemcpyDefault), what);
      }
    };
    if (ring_rows == 0) {
      copy_to_host(out.data(),
                   static_cast<const std::byte*>(src) + first * row_bytes,
                   count * row_bytes, "row cache capture");
      return;
    }
    const std::size_t start = first % ring_rows;
    const std::size_t first_part = std::min(count, ring_rows - start);
    copy_to_host(out.data(),
                 static_cast<const std::byte*>(src) + start * row_bytes,
                 first_part * row_bytes, "row cache capture");
    if (count > first_part) {
      copy_to_host(out.data() + first_part * row_bytes, src,
                   (count - first_part) * row_bytes,
                   "row cache capture wrap");
    }
  }

void Hy4Engine::Impl::CopyRowsDeviceIn(void* dst, std::size_t row_bytes,
                        std::size_t ring_rows, std::size_t first,
                        std::size_t end, std::span<const std::byte> in,
                        gufo::hip::TransferStream* transfer,
                        std::size_t valid_rows) {
    // A ring buffer retains only the last `ring_rows` rows of `valid_rows`.
    // Chunk-aligned restores can deliver earlier rows that alias the same ring
    // slots as newer rows; clipping dead rows makes concurrent multi-stream and
    // SDMA restores race-free and avoids redundant H2D traffic.
    if (ring_rows != 0 && valid_rows > ring_rows) {
      const std::size_t live_first = valid_rows - ring_rows;
      if (end <= live_first) return;
      if (first < live_first) {
        const std::size_t skip = live_first - first;
        in = in.subspan(skip * row_bytes);
        first = live_first;
      }
    }
    const std::size_t count = end - first;
    if (count == 0) return;
    const auto copy_to_device = [&](void* d, const void* s, std::size_t bytes,
                                    const char* what) {
      if (transfer != nullptr) {
        Check(gufo::hip::CopySnapshotToDevice(d, s, bytes, *transfer), what);
      } else {
        Check(hipMemcpy(d, s, bytes, hipMemcpyDefault), what);
      }
    };
    if (ring_rows == 0) {
      copy_to_device(static_cast<std::byte*>(dst) + first * row_bytes,
                     in.data(), count * row_bytes, "row cache restore");
      return;
    }
    const std::size_t start = first % ring_rows;
    const std::size_t first_part = std::min(count, ring_rows - start);
    copy_to_device(static_cast<std::byte*>(dst) + start * row_bytes, in.data(),
                   first_part * row_bytes, "row cache restore");
    if (count > first_part) {
      copy_to_device(dst, in.data() + first_part * row_bytes,
                     (count - first_part) * row_bytes,
                     "row cache restore wrap");
    }
  }

void Hy4Engine::Impl::CopyKvRowsOut(const State& state, std::uint32_t layer,
                     std::size_t first, std::size_t end,
                     std::span<std::byte> out,
                     gufo::hip::TransferStream* transfer) const {
    CopyRowsDevice(state.kv_cache[layer], KvRowBytes(layer),
                   layers_[layer].is_swa ? KvRows(layer) : 0, first, end,
                   out, transfer);
  }

void Hy4Engine::Impl::CopyKvRowsIn(State& state, std::uint32_t layer, std::size_t first,
                    std::size_t end, std::span<const std::byte> in,
                    gufo::hip::TransferStream* transfer,
                    std::size_t valid_rows) {
    if (state.on_overwrite) state.on_overwrite(first, context_);
    // BeginRowRestore backs all rows on the serving thread before any
    // restore-beside-decode worker runs; keep a guard for direct callers.
    if (!layers_[layer].is_swa &&
        (!state.kv_region || state.kv_region->backed_rows() < end)) {
      EnsureState(state, static_cast<std::uint32_t>(end));
    }
    CopyRowsDeviceIn(state.kv_cache[layer], KvRowBytes(layer),
                     layers_[layer].is_swa ? KvRows(layer) : 0, first, end,
                     in, transfer, valid_rows);
  }

void Hy4Engine::Impl::CopyIndexerRowsOut(const State& state, std::uint32_t layer,
                          std::uint32_t which, std::size_t first,
                          std::size_t end, std::span<std::byte> out,
                          gufo::hip::TransferStream* transfer) const {
    if (!layers_[layer].owns_indexer) return;
    const IndexerState& st = state.indexers[layer];
    // Values and gates sit in their ring; the pool rows do not.
    const std::size_t ring = which == 2 ? 0 : IndexerRingRows();
    const void* src = which == 0 ? static_cast<const void*>(st.iv)
                                 : which == 1
                                       ? static_cast<const void*>(st.ig)
                                       : static_cast<const void*>(st.pool);
    CopyRowsDevice(src, IndexerRowBytes(), ring, first, end, out, transfer);
  }

void Hy4Engine::Impl::CopyIndexerRowsIn(State& state, std::uint32_t layer,
                         std::uint32_t which, std::size_t first,
                         std::size_t end, std::span<const std::byte> in,
                         gufo::hip::TransferStream* transfer,
                         std::size_t valid_rows) {
    if (!layers_[layer].owns_indexer) return;
    if (which == 2 && state.on_overwrite) {
      const std::uint32_t kpool =
          std::max<std::uint32_t>(1, config_.indexer_kpool);
      state.on_overwrite(first * kpool, context_);
    }
    IndexerState& st = state.indexers[layer];
    const std::size_t ring = which == 2 ? 0 : IndexerRingRows();
    if (which == 2) {
      const std::uint32_t need =
          static_cast<std::uint32_t>(end * config_.indexer_kpool);
      if (!state.pool_region || state.pool_region->backed_rows() < end) {
        EnsureState(state, need);
      }
      st.pool_f16_synced = std::min<std::uint32_t>(
          st.pool_f16_synced, static_cast<std::uint32_t>(first));
    }
    void* dst = which == 0 ? static_cast<void*>(st.iv)
                           : which == 1 ? static_cast<void*>(st.ig)
                                        : static_cast<void*>(st.pool);
    CopyRowsDeviceIn(dst, IndexerRowBytes(), ring, first, end, in, transfer,
                     valid_rows);
  }

void Hy4Engine::Impl::CopyTokenRowsOut(const State& state, std::size_t first,
                        std::size_t end, std::span<std::byte> out) const {
    if (end > state.tokens.size() || out.size() != (end - first) * 4)
      throw std::invalid_argument(
          "token row range is out of bounds: first=" + std::to_string(first) +
          " end=" + std::to_string(end) + " rows=" +
          std::to_string(state.tokens.size()) + " bytes=" +
          std::to_string(out.size()));
    std::memcpy(out.data(), state.tokens.data() + first, (end - first) * 4);
  }

void Hy4Engine::Impl::CopyTokenRowsIn(State& state, std::size_t first, std::size_t end,
                       std::span<const std::byte> in) {
    if (in.size() != (end - first) * 4)
      throw std::invalid_argument("token row size is invalid");
    if (state.tokens.size() < end) state.tokens.resize(end, 0);
    std::memcpy(state.tokens.data() + first, in.data(), (end - first) * 4);
    state.ngram_indexed = 0u;
    state.ngram_crc_pos = 0u;
  }

void Hy4Engine::Impl::BeginRowRestore(State& state, std::size_t valid_rows) {
    if (state.on_reset) state.on_reset();
    state.restored_logits.clear();
    state.in_pass_positions.clear();
    state.in_pass_privates.clear();
    state.capture_boundary_index.reset();
    // Step 26 boundary fix: the restore replaces the rows these staged commits
    // came from, so they are stale. Drop them un-ingested rather than flushing
    // tokens the state is about to overwrite.
    state.corpus_buf.clear();
    state.corpus_buf_base = 0u;
    if (valid_rows > 0) {
      EnsureState(state, static_cast<std::uint32_t>(valid_rows));
    }
    if (Step42SlotIsolationEnabled()) ResetSpecPldState(state);
  }

void Hy4Engine::Impl::CommitRowRestore(
      State& state,
      std::size_t valid_rows) {
    if (valid_rows != static_cast<std::size_t>(-1) &&
        state.tokens.size() != valid_rows) {
      state.tokens.resize(valid_rows, 0);
    }
    ResetNgramIndex(state);
    if (!state.restored_spec_valid) {
      state.spec_valid = false;
      state.dfly_tap_rows = 0;
      state.dfly_tap_row = 0;
      state.dfly_tap_base = 0;
    }
    state.restored_spec_valid = false;
    for (std::uint32_t il = 0; il < run_layers_; ++il) {
      if (layers_[il].owns_indexer) {
        state.indexers[il].pool_count = static_cast<std::uint32_t>(
            state.tokens.size() /
            std::max<std::uint32_t>(1, config_.indexer_kpool));
        state.indexers[il].pool_f16_synced = std::min(
            state.indexers[il].pool_f16_synced, state.indexers[il].pool_count);
      }
    }
  }

void Hy4Engine::Impl::ReconcilePosition(State& state, std::size_t valid_rows) {
    state.in_pass_positions.clear();
    state.in_pass_privates.clear();
    state.capture_boundary_index.reset();
    if (state.tokens.size() > valid_rows) {
      state.tokens.resize(valid_rows);
      state.restored_logits.clear();
    }
    // Step 26 boundary fix: the staged batched commits must not carry rows past
    // the reconciled position, or the corpus would index tokens the state no
    // longer holds. Trim the uncommitted tail (or drop the stage when its base
    // itself is gone).
    if (!state.corpus_buf.empty()) {
      if (state.corpus_buf_base >= valid_rows) {
        state.corpus_buf.clear();
        state.corpus_buf_base = 0u;
      } else if (state.corpus_buf_base + state.corpus_buf.size() >
                 valid_rows) {
        state.corpus_buf.resize(valid_rows - state.corpus_buf_base);
      }
    }
    if (state.ngram_crc_pos > valid_rows || state.ngram_indexed > valid_rows ||
        state.sam.IndexedCount() > valid_rows ||
        state.byte_pld.SyncedCount() > valid_rows) {
      ResetNgramIndex(state);
    }
    const std::uint32_t kpool =
        std::max<std::uint32_t>(1u, config_.indexer_kpool);
    const std::uint32_t max_pools =
        static_cast<std::uint32_t>(valid_rows / kpool);
    for (std::uint32_t il = 0; il < run_layers_; ++il) {
      if (layers_[il].owns_indexer) {
        state.indexers[il].pool_count =
            std::min(state.indexers[il].pool_count, max_pools);
        state.indexers[il].pool_f16_synced = std::min(
            state.indexers[il].pool_f16_synced, state.indexers[il].pool_count);
      }
    }
    if (Step42SlotIsolationEnabled()) ResetSpecPldState(state);
  }

std::size_t Hy4Engine::Impl::LogitsBytes() const {
    return static_cast<std::size_t>(config_.vocab_size) * sizeof(float);
  }

void Hy4Engine::Impl::CopyLogitsOut(std::span<std::byte> out) const {
    if (out.size() != LogitsBytes())
      throw std::invalid_argument("logits cache size mismatch");
    Check(hipMemcpy(out.data(), logits_, out.size(), hipMemcpyDeviceToHost),
          "logits cache capture");
  }

void Hy4Engine::Impl::CopyLogitsIn(std::span<const std::byte> in) {
    if (in.size() != LogitsBytes())
      throw std::invalid_argument("logits cache mismatch");
    Check(hipMemcpy(logits_, in.data(), in.size(), hipMemcpyHostToDevice),
          "logits cache restore");
  }

std::size_t Hy4Engine::Impl::PrivateStateBytes() const {
    const std::size_t tap_stride = IndexerCellCapacity();
    return LogitsBytes() + sizeof(std::uint32_t) +
           static_cast<std::size_t>(config_.hidden_size) * sizeof(float) +
           sizeof(std::uint32_t) * 2 +
           static_cast<std::size_t>(DflyLayerCount()) *
               (sizeof(std::uint32_t) + tap_stride * sizeof(std::int32_t));
  }

void Hy4Engine::Impl::CopyPrivateOut(const State& state, std::span<std::byte> out) const {
    if (out.size() != PrivateStateBytes())
      throw std::invalid_argument("private state cache size mismatch");
    // Step 32: while an in-pass capture exposes boundary `index`, the packed
    // PrivateState captured at that boundary is returned instead of the live
    // end-of-chunk state.
    if (state.capture_boundary_index.has_value()) {
      const std::size_t index = *state.capture_boundary_index;
      if (index >= state.in_pass_privates.size() ||
          state.in_pass_privates[index].size() != out.size()) {
        throw std::invalid_argument("in-pass private state is unavailable");
      }
      std::memcpy(out.data(), state.in_pass_privates[index].data(),
                  out.size());
      return;
    }
    std::byte* dst = out.data();
    const std::size_t logits_bytes = LogitsBytes();
    if (state.restored_logits.size() * sizeof(float) == logits_bytes) {
      std::memcpy(dst, state.restored_logits.data(), logits_bytes);
    } else {
      Check(hipMemcpy(dst, logits_, logits_bytes, hipMemcpyDefault),
            "private logits capture");
    }
    dst += logits_bytes;

    const std::uint32_t spec_valid =
        (state.spec_valid && state.spec_h != nullptr) ? 1u : 0u;
    std::memcpy(dst, &spec_valid, sizeof(spec_valid));
    dst += sizeof(spec_valid);

    const std::size_t spec_bytes =
        static_cast<std::size_t>(config_.hidden_size) * sizeof(float);
    if (spec_valid != 0) {
      Check(hipMemcpy(dst, state.spec_h, spec_bytes, hipMemcpyDefault),
            "private spec_h capture");
    } else {
      std::memset(dst, 0, spec_bytes);
    }
    dst += spec_bytes;

    const std::uint32_t tap_stride = IndexerCellCapacity();
    const std::uint32_t has_taps =
        (dfly_loaded_ && !state.dfly_taps.empty() &&
         state.dfly_taps.size() == DflyLayerCount() && state.dfly_tap_rows > 0 &&
         state.dfly_tap_row < state.dfly_tap_rows &&
         state.dfly_tap_stride == tap_stride)
            ? 1u
            : 0u;
    std::memcpy(dst, &tap_stride, sizeof(tap_stride));
    dst += sizeof(tap_stride);
    std::memcpy(dst, &has_taps, sizeof(has_taps));
    dst += sizeof(has_taps);

    const std::size_t tap_bytes = tap_stride * sizeof(std::int32_t);
    for (std::uint32_t slot = 0; slot < DflyLayerCount(); ++slot) {
      std::uint32_t has_sel = 0u;
      if (has_taps != 0 &&
          state.dfly_tap_has_sel[static_cast<std::size_t>(slot) *
                                     kHy4DflyTapRows +
                                 state.dfly_tap_row] != 0) {
        has_sel = 1u;
      }
      std::memcpy(dst, &has_sel, sizeof(has_sel));
      dst += sizeof(has_sel);
      if (has_sel != 0) {
        Check(hipMemcpy(dst,
                        state.dfly_taps[slot] +
                            static_cast<std::size_t>(state.dfly_tap_row) *
                                state.dfly_tap_stride,
                        tap_bytes, hipMemcpyDefault),
              "private dfly tap capture");
      } else {
        std::memset(dst, 0, tap_bytes);
      }
      dst += tap_bytes;
    }
  }

void Hy4Engine::Impl::CopyPrivateIn(State& state, std::span<const std::byte> in,
                     gufo::hip::TransferStream* transfer) {
    if (in.size() != PrivateStateBytes())
      throw std::invalid_argument("private state cache size mismatch");
    const auto copy_to_device = [&](void* d, const void* s, std::size_t bytes,
                                    const char* what) {
      if (transfer != nullptr) {
        Check(gufo::hip::CopySnapshotToDevice(d, s, bytes, *transfer), what);
      } else {
        Check(hipMemcpy(d, s, bytes, hipMemcpyDefault), what);
      }
    };
    const std::byte* src = in.data();
    const std::size_t logits_bytes = LogitsBytes();
    // Keep restored logits per-session on the host: LogitsHost(state) and
    // CopyPrivateOut read state.restored_logits directly, and avoiding writes
    // to shared engine logits_ makes restore-beside-decode 100% race-free.
    state.restored_logits.resize(config_.vocab_size);
    std::memcpy(state.restored_logits.data(), src, logits_bytes);
    src += logits_bytes;

    std::uint32_t spec_valid = 0u;
    std::memcpy(&spec_valid, src, sizeof(spec_valid));
    src += sizeof(spec_valid);

    const std::size_t spec_bytes =
        static_cast<std::size_t>(config_.hidden_size) * sizeof(float);
    if (spec_valid != 0 && state.spec_h != nullptr) {
      copy_to_device(state.spec_h, src, spec_bytes, "private spec_h restore");
      state.spec_valid = true;
      state.restored_spec_valid = true;
    } else {
      state.spec_valid = false;
      state.restored_spec_valid = false;
    }
    src += spec_bytes;

    std::uint32_t tap_stride = 0u;
    std::uint32_t has_taps = 0u;
    std::memcpy(&tap_stride, src, sizeof(tap_stride));
    src += sizeof(tap_stride);
    std::memcpy(&has_taps, src, sizeof(has_taps));
    src += sizeof(has_taps);

    const std::size_t expected_stride = IndexerCellCapacity();
    if (tap_stride != expected_stride)
      throw std::invalid_argument("private tap stride mismatch");
    const std::size_t tap_bytes = expected_stride * sizeof(std::int32_t);
    const bool restore_taps =
        has_taps != 0 && dfly_loaded_ && !state.dfly_taps.empty() &&
        state.dfly_taps.size() == DflyLayerCount() &&
        state.dfly_tap_stride == expected_stride;
    for (std::uint32_t slot = 0; slot < DflyLayerCount(); ++slot) {
      std::uint32_t has_sel = 0u;
      std::memcpy(&has_sel, src, sizeof(has_sel));
      src += sizeof(has_sel);
      if (restore_taps) {
        state.dfly_tap_has_sel[static_cast<std::size_t>(slot) *
                               kHy4DflyTapRows] = has_sel != 0 ? 1 : 0;
        if (has_sel != 0) {
          copy_to_device(state.dfly_taps[slot], src, tap_bytes,
                         "private dfly tap restore");
        }
      }
      src += tap_bytes;
    }
    if (restore_taps) {
      state.dfly_tap_rows = 1;
      state.dfly_tap_base = 0;
      state.dfly_tap_row = 0;
    } else {
      state.dfly_tap_rows = 0;
      state.dfly_tap_base = 0;
      state.dfly_tap_row = 0;
    }
  }

void Hy4Engine::Impl::AllocateState(State& state) {
    const std::uint32_t idx_width = config_.indexer_head_dim;
    const std::uint32_t kpool =
        std::max<std::uint32_t>(1, config_.indexer_kpool);
    state.token_scratch.assign(context_, 0);
    state.kv_cache.assign(run_layers_, nullptr);
    std::vector<std::uint32_t> full_layers, indexer_layers;
    for (std::uint32_t il = 0; il < run_layers_; ++il) {
      // A sliding-window layer keeps a ring in device memory: everything
      // in it is written within one pass and one window.
      if (layers_[il].is_swa) {
        auto b = std::make_unique<GpuBuffer>(static_cast<std::size_t>(SwaRows()) *
                                             config_.kv_row_width *
                                             sizeof(__half));
        state.kv_cache[il] = b->ptr;
        buffers_.push_back(std::move(b));
      } else {
        full_layers.push_back(il);
      }
      if (layers_[il].owns_indexer) indexer_layers.push_back(il);
    }
    // The rows that grow with the context, the full-attention layers' K/V
    // and the indexer pools, sit in two regions: one segment per layer, its
    // rows from the front. Where the device maps pages on demand they take
    // memory as the session writes them, charged to the session's account;
    // elsewhere each region is allocated whole and zeroed, as these buffers
    // always were. HY4_NO_DEMAND_STATE keeps the whole allocation.
    if (DemandMapped())
      state.account =
          std::make_shared<gufo::mem::StateAccount>(kStateMarginTokens);
    std::string error;
    if (!full_layers.empty()) {
      // Step 26 Track 1B: one row width for the whole full-attention region.
      const std::size_t mla_row_bytes =
          use_q8_kv_ ? kQ8KvRowBytes : KvRowBytes();
      state.kv_region = gufo::mem::Region::Create(
          {.row_bytes = mla_row_bytes,
           .rows = context_,
           .segments = full_layers.size()},
          &error, state.account);
      if (!state.kv_region)
        throw std::runtime_error("session K/V region: " + error);
      const std::size_t stride =
          static_cast<std::size_t>(context_) * mla_row_bytes;
      auto* base = static_cast<std::byte*>(state.kv_region->data());
      for (std::size_t s = 0; s < full_layers.size(); ++s)
        state.kv_cache[full_layers[s]] = base + s * stride;
    }
    if (!indexer_layers.empty()) {
      state.pool_region = gufo::mem::Region::Create(
          {.row_bytes = IndexerRowBytes(),
           .rows = MaxIndexerPools(),
           .segments = indexer_layers.size()},
          &error, state.account, kpool);
      if (!state.pool_region)
        throw std::runtime_error("session indexer region: " + error);
      state.pool_f16_region = gufo::mem::Region::Create(
          {.row_bytes = static_cast<std::size_t>(idx_width) * sizeof(__half),
           .rows = MaxIndexerPools(),
           .segments = indexer_layers.size()},
          &error, state.account, kpool);
      if (!state.pool_f16_region)
        throw std::runtime_error("session indexer f16 region: " + error);
    }
    state.dfly_taps.assign(dfly_layers_.size(), nullptr);
    state.dfly_tap_has_sel.assign(
        dfly_layers_.size() * kHy4DflyTapRows, 0);
    state.spec_h = NewDevice<float>(config_.hidden_size);
    state.spec_valid = false;
    state.dfly_tap_stride = IndexerCellCapacity();
    if (dfly_loaded_) {
      for (auto& tap : state.dfly_taps) {
        tap = NewDevice<std::int32_t>(
            static_cast<std::size_t>(kHy4DflyTapRows) *
            state.dfly_tap_stride);
      }
    }
    state.indexers.resize(run_layers_);
    const std::size_t pool_stride =
        static_cast<std::size_t>(MaxIndexerPools()) * IndexerRowBytes();
    const std::size_t pool_f16_stride =
        static_cast<std::size_t>(MaxIndexerPools()) * idx_width *
        sizeof(__half);
    for (std::size_t s = 0; s < indexer_layers.size(); ++s) {
      IndexerState& st = state.indexers[indexer_layers[s]];
      st.pool = static_cast<float*>(static_cast<void*>(
                    static_cast<std::byte*>(state.pool_region->data()) +
                    s * pool_stride));
      st.pool_f16 = static_cast<__half*>(static_cast<void*>(
          static_cast<std::byte*>(state.pool_f16_region->data()) +
          s * pool_f16_stride));
    }
    for (std::uint32_t il = 0; il < run_layers_; ++il) {
      if (!layers_[il].owns_indexer) continue;
      IndexerState& st = state.indexers[il];
      const std::size_t iv_rows = IndexerRingRows();
      st.iv = NewDevice<float>(iv_rows * idx_width);
      st.ig = NewDevice<float>(iv_rows * idx_width);
      st.pool_norm = NewDevice<float>(MaxIndexerPools());
      st.pool_f16_synced = 0;
      Check(hipMemset(st.iv, 0, iv_rows * idx_width * sizeof(float)),
            "memset indexer iv");
      Check(hipMemset(st.ig, 0, iv_rows * idx_width * sizeof(float)),
            "memset indexer ig");
      Check(hipMemset(st.pool_norm, 0,
                      static_cast<std::size_t>(MaxIndexerPools()) *
                          sizeof(float)),
            "memset indexer pool norm");
    }
  }

void Hy4Engine::Impl::EnsureState(const State& state, std::uint32_t end) {
    const std::uint32_t kpool =
        std::max<std::uint32_t>(1, config_.indexer_kpool);
    std::string error;
    if (state.kv_region &&
        !state.kv_region->Ensure(static_cast<std::size_t>(end) +
                                 kStateMarginTokens, &error))
      throw std::runtime_error("session K/V pages: " + error);
    if (state.pool_region &&
        !state.pool_region->Ensure(
            (static_cast<std::size_t>(end) + kStateMarginTokens + kpool - 1) /
                kpool,
            &error))
      throw std::runtime_error("session indexer pages: " + error);
    if (state.pool_f16_region &&
        !state.pool_f16_region->Ensure(
            (static_cast<std::size_t>(end) + kStateMarginTokens + kpool - 1) /
                kpool,
            &error))
      throw std::runtime_error("session indexer f16 pages: " + error);
  }

}  // namespace gufo::models::hy4_flash
