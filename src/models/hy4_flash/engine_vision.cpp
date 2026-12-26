#include "src/models/hy4_flash/engine_impl.hpp"

namespace gufo::models::hy4_flash {

bool Hy4Engine::Impl::HasVisionPrompt(const State& state) const {
    return state.vision_prompt != nullptr || state.HasVisionRope();
  }

bool Hy4Engine::Impl::StateHasVisionRope(const State& state) const {
    return state.HasVisionRope();
  }

std::optional<std::size_t> Hy4Engine::Impl::FirstUnencodedImageOffsetInSpan(
      const State& state, std::size_t offset, std::size_t count) const {
    if (state.vision_prompt == nullptr ||
        state.vision_prompt->images.empty() || count == 0u) {
      return std::nullopt;
    }
    const std::uint64_t span_begin = static_cast<std::uint64_t>(offset);
    const std::uint64_t span_end =
        span_begin + static_cast<std::uint64_t>(count);
    const auto& images = state.vision_prompt->images;
    std::optional<std::uint64_t> earliest;
    for (std::size_t idx = 0u; idx < images.size(); ++idx) {
      if (idx < state.encoded_images.size() &&
          state.encoded_images[idx] != nullptr) {
        continue;
      }
      const std::uint64_t img_begin = images[idx].grid.offset;
      const std::uint64_t img_end =
          img_begin + images[idx].grid.TokenCount();
      if (img_begin < span_end && img_end > span_begin) {
        const std::uint64_t clamped = std::max(img_begin, span_begin);
        if (!earliest || clamped < *earliest) {
          earliest = clamped;
        }
      }
    }
    if (!earliest) return std::nullopt;
    return static_cast<std::size_t>(*earliest);
  }

bool Hy4Engine::Impl::HasUnencodedImageInSpan(const State& state, std::size_t offset,
                               std::size_t count) const {
    return FirstUnencodedImageOffsetInSpan(state, offset, count).has_value();
  }

bool Hy4Engine::Impl::PostImageTreeSafe(const State& state) const {
    if (!state.HasVisionRope()) return true;
    const std::uint32_t kpool =
        std::max<std::uint32_t>(1u, config_.indexer_kpool);
    const std::size_t pos = state.tokens.size();
    if (pos < state.rope_prefix_len) return false;
    if (((pos / kpool) * kpool) < state.rope_prefix_len) return false;
    if (HasUnencodedImageInSpan(state, pos, 16u)) return false;
    return true;
  }

bool Hy4Engine::Impl::HasVision() const { return vision_encoder_ != nullptr; }

const Hy4VisionConfig& Hy4Engine::Impl::VisionConfig() const {
    if (!vision_encoder_) {
      throw std::invalid_argument("vision sidecar is not loaded");
    }
    return vision_encoder_->config();
  }

const std::string& Hy4Engine::Impl::VisionIdentity() const {
    if (!vision_encoder_) {
      throw std::invalid_argument("vision sidecar is not loaded");
    }
    return vision_encoder_->identity();
  }

void Hy4Engine::Impl::PrepareVisionForServing() {
    if (vision_encoder_) vision_encoder_->PrepareForServing();
  }

void Hy4Engine::Impl::ConfigureVision(State& state,
                       std::shared_ptr<const Hy4VisionPrompt> prompt) {
    if (!prompt || prompt->rope.images.empty()) {
      state.vision_prompt.reset();
      state.encoded_images.clear();
      state.rope = {};
      state.rope_prefix_len = 0;
      state.rope_delta = 0;
      state.rope_images_count = 0;
      return;
    }
    prompt->rope.Validate(context_);
    const auto count =
        static_cast<std::uint32_t>(prompt->rope.images.size());
    if (count > state.rope_images_cap) {
      if (state.rope_images_dev != nullptr) {
        Check(hipFree(state.rope_images_dev), "free state rope images");
        state.rope_images_dev = nullptr;
        state.rope_images_cap = 0;
      }
      Check(hipMalloc(&state.rope_images_dev,
                      std::size_t{count} * sizeof(Hy4DeviceImageGrid)),
            "alloc state rope images");
      state.rope_images_cap = count;
    }
    std::vector<Hy4DeviceImageGrid> grids(count);
    for (std::uint32_t i = 0; i < count; ++i) {
      grids[i] = {prompt->rope.images[i].offset, prompt->rope.images[i].height,
                  prompt->rope.images[i].width};
    }
    Check(hipMemcpy(state.rope_images_dev, grids.data(),
                    std::size_t{count} * sizeof(Hy4DeviceImageGrid),
                    hipMemcpyHostToDevice),
          "copy state rope images");
    state.rope_images_count = count;
    state.rope = prompt->rope;
    state.rope_prefix_len = prompt->rope.PrefixLength();
    state.rope_delta = prompt->rope.Delta();
    state.vision_prompt = std::move(prompt);
    state.encoded_images.assign(state.vision_prompt->images.size(), nullptr);
  }

void Hy4Engine::Impl::EncodeImagesDataParallel(State& state, std::uint64_t start_pos) {
    const auto& images = state.vision_prompt->images;
    std::vector<std::size_t> missing;
    missing.reserve(images.size());
    for (std::size_t idx = 0; idx < images.size(); ++idx) {
      if (state.encoded_images[idx]) continue;
      const std::uint64_t img_end =
          static_cast<std::uint64_t>(images[idx].grid.offset) +
          images[idx].grid.TokenCount();
      // Images already behind this chunk are never injected again: the serial
      // loop cannot reach them either, so neither rank encodes them.
      if (img_end <= start_pos) continue;
      missing.push_back(idx);
    }
    const std::size_t pairs = missing.size() / 2u;
    if (pairs == 0u) return;
    // Every payload is checked before the first exchange, so a missing image
    // fails both ranks locally instead of stranding one at an exchange.
    for (const std::size_t idx : missing) {
      if (!images[idx].pixels) {
        throw std::invalid_argument("image payload is missing");
      }
    }
    const std::uint32_t width = config_.hidden_size;
    const std::size_t max_chunk =
        (std::min<std::size_t>(std::size_t{24} << 20,
                               comm_->MaxPartialBytes()) /
         sizeof(float)) *
        sizeof(float);
    if (max_chunk == 0u) return;
    for (std::size_t p = 0; p < pairs; ++p) {
      const std::size_t idx_a = missing[2u * p];
      const std::size_t idx_b = missing[2u * p + 1u];
      const std::uint64_t rows_a = images[idx_a].grid.TokenCount();
      const std::uint64_t rows_b = images[idx_b].grid.TokenCount();
      const std::size_t bytes_a =
          static_cast<std::size_t>(rows_a) * width * sizeof(float);
      const std::size_t bytes_b =
          static_cast<std::size_t>(rows_b) * width * sizeof(float);
      // Both ranks carry the larger of the two images, so the chunk count and
      // every chunk's byte count are identical on both sides.
      const std::size_t pair_bytes = std::max(bytes_a, bytes_b);
      const bool rank0 = comm_->rank() == 0u;
      const std::size_t own_idx = rank0 ? idx_a : idx_b;
      const std::size_t peer_idx = rank0 ? idx_b : idx_a;
      const std::uint64_t own_rows = rank0 ? rows_a : rows_b;
      const std::uint64_t peer_rows = rank0 ? rows_b : rows_a;
      const std::size_t own_bytes = rank0 ? bytes_a : bytes_b;
      const std::size_t peer_bytes = rank0 ? bytes_b : bytes_a;
      auto emb_own = vision_encoder_->Encode(*images[own_idx].pixels);
      if (!emb_own || emb_own->rows() != own_rows ||
          emb_own->width() != width) {
        throw std::runtime_error("vision embedding shape mismatch");
      }
      state.encoded_images[own_idx] = emb_own;
      auto emb_peer = Hy4VisionEncoder::AllocateEmbedding(
          static_cast<std::uint32_t>(peer_rows), width);
      if (!emb_peer) {
        throw std::runtime_error("vision embedding allocation failed");
      }
      // This rank's image may be the smaller of the pair while the exchange
      // carries pair_bytes, so a chunk that runs past own_bytes needs a live
      // GPU pointer of chunk_bytes to hand over. Zeroed once: the padded
      // bytes are read by neither rank.
      std::unique_ptr<GpuBuffer> pad_buf;
      if (own_bytes < pair_bytes) {
        pad_buf = std::make_unique<GpuBuffer>(std::min(max_chunk, pair_bytes));
        Check(hipMemsetAsync(pad_buf->ptr, 0, pad_buf->bytes, nullptr),
              "multi-image DP pad");
      }
      for (std::size_t off = 0; off < pair_bytes; off += max_chunk) {
        const std::size_t chunk_bytes = std::min(max_chunk, pair_bytes - off);
        const float* send_ptr = nullptr;
        if (off + chunk_bytes <= own_bytes) {
          // Wholly inside this rank's embedding: no copy at all.
          send_ptr = emb_own->data() + (off / sizeof(float));
        } else {
          if (off < own_bytes && pad_buf != nullptr) {
            Check(hipMemcpyAsync(pad_buf->ptr,
                                 emb_own->data() + (off / sizeof(float)),
                                 own_bytes - off, hipMemcpyDeviceToDevice,
                                 nullptr),
                  "multi-image DP tail");
          }
          send_ptr = static_cast<const float*>(pad_buf->ptr);
        }
        std::string error;
        const float* peer_ptr =
            comm_->ExchangePartial(send_ptr, chunk_bytes, nullptr, &error);
        if (peer_ptr == nullptr) {
          throw std::runtime_error("multi-image DP exchange failed: " + error);
        }
        // Queued on the default stream before the next exchange starts, which
        // is the communicator's requirement for its reused window.
        if (off < peer_bytes) {
          const std::size_t copy_bytes = std::min(chunk_bytes, peer_bytes - off);
          Check(hipMemcpyAsync(
                    emb_peer->mutable_data() + (off / sizeof(float)), peer_ptr,
                    copy_bytes, hipMemcpyDeviceToDevice, nullptr),
                "multi-image DP copy peer");
        }
      }
      Check(hipStreamSynchronize(nullptr), "multi-image DP sync");
      state.encoded_images[peer_idx] = emb_peer;
      // Both ranks keep both images, so a later chunk of this prompt (or a
      // re-encode of the same pixels) hits the LRU on either rank.
      vision_encoder_->CacheEmbedding(*images[peer_idx].pixels, emb_peer);
    }
  }

void Hy4Engine::Impl::InjectImageEmbeddings(State& state, std::uint32_t start_pos,
                             std::uint32_t T) {
    if (!state.vision_prompt || state.vision_prompt->images.empty()) return;
    if (!vision_encoder_) {
      throw std::invalid_argument("image input requires --mmproj");
    }
    const auto& images = state.vision_prompt->images;
    if (state.encoded_images.size() != images.size()) {
      state.encoded_images.assign(images.size(), nullptr);
    }
    const std::uint64_t chunk_end = static_cast<std::uint64_t>(start_pos) + T;
    // Step 24 Track C: the extra pass only runs when an image overlapping this
    // chunk is still unencoded and at least 2 remaining images can pair up;
    // single-image prompts pay zero extra RDMA, and multi-image prompts settle
    // Step24MultiImgDpEnabled() with a 4-byte AllReduce so an asymmetric
    // /tmp/hy4-no-step24-imgdp on one rank can never deadlock RDMA.
    if (comm_ != nullptr && comm_->world_size() == 2) {
      std::size_t unencoded_remaining = 0;
      bool needs_encode = false;
      for (std::size_t idx = 0; idx < images.size(); ++idx) {
        if (state.encoded_images[idx]) continue;
        const std::uint64_t img_start = images[idx].grid.offset;
        const std::uint64_t img_end =
            img_start + images[idx].grid.TokenCount();
        if (img_end <= start_pos) continue;
        ++unencoded_remaining;
        if (img_start < chunk_end) needs_encode = true;
      }
      if (needs_encode && unencoded_remaining >= 2u &&
          SyncTp2BoolAnd(Step24MultiImgDpEnabled())) {
        EncodeImagesDataParallel(state, start_pos);
      }
    }
    for (std::size_t idx = 0; idx < state.vision_prompt->images.size(); ++idx) {
      const auto& img = state.vision_prompt->images[idx];
      const std::uint64_t img_start = img.grid.offset;
      const std::uint64_t img_end = img_start + img.grid.TokenCount();
      const std::uint64_t ov_b =
          std::max<std::uint64_t>(start_pos, img_start);
      const std::uint64_t ov_e = std::min<std::uint64_t>(chunk_end, img_end);
      if (ov_b >= ov_e) continue;
      if (!state.encoded_images[idx]) {
        if (!img.pixels) {
          throw std::invalid_argument("image payload is missing");
        }
        const unsigned patches =
            (img.pixels->width / 16u) * (img.pixels->height / 16u);
        if (comm_ != nullptr && comm_->world_size() == 2u) {
          // Step 25: both ranks must enter (or skip) the TP2 collectives
          // together; evaluate enable, cache hit and the INT8 all-reduce mode
          // inside one 12-byte AllReduce so even an asymmetric
          // /tmp/hy4-vit-tp-min-patches, /tmp/hy4-no-step26-vitar or a
          // one-sided LRU eviction can never deadlock RDMA.
          const bool local_en =
              Step25TpVitEnabled() && patches >= Step25TpVitMinPatches();
          const bool local_int8 = Hy4VisionEncoder::Tp2Int8ArEnabled();
          auto cached = local_en ? vision_encoder_->LookupEmbedding(
                                       *img.pixels, /*tp2=*/true, local_int8)
                                 : nullptr;
          bool both_en = false;
          bool both_hit = false;
          bool both_int8 = false;
          SyncTpVitDecision(local_en, cached != nullptr, local_int8, &both_en,
                            &both_hit, &both_int8);
          if (both_en) {
            if (both_hit) {
              state.encoded_images[idx] = std::move(cached);
            } else {
              state.encoded_images[idx] = vision_encoder_->EncodeTp2(
                  *img.pixels, comm_.get(), both_int8);
            }
          } else {
            state.encoded_images[idx] = vision_encoder_->Encode(*img.pixels);
          }
        } else {
          state.encoded_images[idx] = vision_encoder_->Encode(*img.pixels);
        }
      }
      const auto& emb = state.encoded_images[idx];
      if (!emb || emb->rows() != img.grid.TokenCount() ||
          emb->width() != config_.hidden_size) {
        throw std::runtime_error("vision embedding shape mismatch");
      }
      CheckKernel(
          hy4_inject_image_embeddings(
              b_hc_state_, emb->data(), static_cast<std::uint32_t>(ov_b - start_pos),
              static_cast<std::uint32_t>(ov_b - img_start),
              static_cast<std::uint32_t>(ov_e - ov_b), config_.hc_mult,
              config_.hidden_size),
          "inject image embeddings");
    }
  }

void Hy4Engine::Impl::ApplyRopePairs(const State& s, float* x, std::uint32_t n_tokens,
                      std::uint32_t heads, std::uint32_t rot,
                      std::uint32_t pos0, float theta, const char* what) const {
    if (s.HasVisionRope() && pos0 < s.rope_prefix_len) {
      CheckKernel(hy4_rope_pairs_mrope(x, n_tokens, heads, rot, pos0,
                                       s.DeviceRope(), theta),
                  what);
    } else {
      CheckKernel(hy4_rope_pairs(x, n_tokens, heads, rot, s.TextRopePos(pos0),
                                 theta),
                  what);
    }
  }

void Hy4Engine::Impl::RopeTailTokens(const State& s, float* x, std::uint32_t tokens,
                      std::uint32_t heads, std::uint32_t width,
                      std::uint32_t rot, std::uint32_t pos0, float theta,
                      const char* what) const {
    if (s.HasVisionRope() && pos0 < s.rope_prefix_len) {
      CheckKernel(hy4_rope_tail_tokens_mrope(x, tokens, heads, width, rot, pos0,
                                             s.DeviceRope(), theta),
                  what);
    } else {
      CheckKernel(hy4_rope_tail_tokens(x, tokens, heads, width, rot,
                                       s.TextRopePos(pos0), theta),
                  what);
    }
  }

void Hy4Engine::Impl::SyncTpVitDecision(bool local_enable, bool local_hit, bool local_int8,
                         bool* both_enable, bool* both_hit, bool* both_int8) {
    if (!comm_ || comm_->world_size() != 2) {
      *both_enable = false;
      *both_hit = false;
      *both_int8 = false;
      return;
    }
    if (tp_vit_sync_ == nullptr) tp_vit_sync_ = NewDevice<float>(3);
    const float local_vals[3] = {local_enable ? 1.0F : 0.0F,
                                 local_hit ? 1.0F : 0.0F,
                                 local_int8 ? 1.0F : 0.0F};
    Check(hipMemcpy(tp_vit_sync_, local_vals, sizeof(local_vals),
                    hipMemcpyHostToDevice),
          "tp vit decision sync upload");
    AllReduce(tp_vit_sync_, 3, kArSync);
    float synced[3] = {0.0F, 0.0F, 0.0F};
    Check(hipMemcpy(synced, tp_vit_sync_, sizeof(synced),
                    hipMemcpyDeviceToHost),
          "tp vit decision sync download");
    *both_enable = synced[0] >= 1.5F;
    *both_int8 = synced[2] >= 1.5F;
    // Both ranks must have probed the cache with the SAME int8 mode for a
    // hit to be valid; if one rank had int8 on and the other had it off
    // (synced[2] == 1.0), BOTH ranks force a miss and run BF16 EncodeTp2 in
    // lockstep so asymmetric /tmp/hy4-no-step26-vitar can never desync RDMA.
    const bool int8_unanimous = synced[2] >= 1.5F || synced[2] < 0.5F;
    *both_hit = int8_unanimous && synced[1] >= 1.5F;
  }

}  // namespace gufo::models::hy4_flash
