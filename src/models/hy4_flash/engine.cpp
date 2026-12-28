#include "src/models/hy4_flash/engine_impl.hpp"

namespace gufo::models::hy4_flash {

Hy4Engine::Impl::Impl(std::string model_path, std::uint32_t rank, std::uint32_t world,
       std::uint32_t context, std::uint32_t layers, std::uint32_t pad_gib,
       std::shared_ptr<gufo::models::qwen38_flash_next::rocm::Communicator> comm,
       std::string vision_model_path, std::uint32_t vision_max_pixels)
      : model_path_(std::move(model_path)),
        vision_model_path_(std::move(vision_model_path)),
        vision_max_pixels_(vision_max_pixels),
        rank_(rank),
        world_(world),
        context_(context),
        run_layers_(layers),
        pad_gib_(pad_gib),
        comm_(std::move(comm)) {
    // HY4_CHUNK_TOKENS: tokens of one prefill pass at most. The pass scratch
    // is sized for it, so a smaller pass leaves that memory to session state.
    if (const char* v = std::getenv("HY4_CHUNK_TOKENS")) {
      const unsigned long n = std::strtoul(v, nullptr, 10);
      if (n < 1024 || n > kMaxChunkTokens || n % 1024 != 0)
        throw std::invalid_argument(
            "HY4_CHUNK_TOKENS must be 1024 to 8192 in steps of 1024");
      chunk_tokens_ = static_cast<std::uint32_t>(n);
    }
    step39_local_dfly_mode_ =
        (world_ == 2u) ? EnvInitialStep39LocalDflyMode() : 0u;
  }

Hy4Engine::Impl::~Impl() {
    engram_prefetch_pool_.Shutdown();
    if (engram_prefetch_worker_.valid()) engram_prefetch_worker_.wait();
    DestroyDflyGraphs();
    if (reset_stream_ != nullptr) {
      (void)hipStreamDestroy(reset_stream_);
      reset_stream_ = nullptr;
    }
    if (x_q8_ != nullptr) hipFree(x_q8_);
    if (dense_x_q8t_ != nullptr) hipFree(dense_x_q8t_);
    if (b_norm_q8t_ != nullptr) hipFree(b_norm_q8t_);
    if (b_qr_norm_q8t_ != nullptr) hipFree(b_qr_norm_q8t_);
    if (dense_x_f16_ != nullptr) hipFree(dense_x_f16_);
    if (b_norm_f16_ != nullptr) hipFree(b_norm_f16_);
    if (b_qr_norm_f16_ != nullptr) hipFree(b_qr_norm_f16_);
    if (sp2_kv_f16_ != nullptr) hipFree(sp2_kv_f16_);
    if (sp2_pack_buf_ != nullptr) hipFree(sp2_pack_buf_);
    if (sp2_kv_all_ != nullptr) hipFree(sp2_kv_all_);
    if (b_expert_gate_ != nullptr) hipFree(b_expert_gate_);
    if (b_expert_up_ != nullptr) hipFree(b_expert_up_);
    if (b_expert_mid_ != nullptr) hipFree(b_expert_mid_);
    if (head_argmax_val_ != nullptr) hipFree(head_argmax_val_);
    if (head_argmax_idx_ != nullptr) hipFree(head_argmax_idx_);
    if (head_tp_buf_ != nullptr) hipFree(head_tp_buf_);
    if (head_sketch_ != nullptr) hipFree(head_sketch_);
    if (head_screen_scratch_ != nullptr) hipFree(head_screen_scratch_);
    if (verify_sub_rows_ != nullptr) hipFree(verify_sub_rows_);
    if (verify_sel_dev_ != nullptr) hipFree(verify_sel_dev_);
    if (verify_half_logits_ != nullptr) hipFree(verify_half_logits_);
    if (verify_scatter_logits_ != nullptr) hipFree(verify_scatter_logits_);
    if (head_local_half_ != nullptr) hipFree(head_local_half_);
    if (verify_hc_rows_ != nullptr) hipFree(verify_hc_rows_);
    if (verify_logits_pinned_ != nullptr) hipHostFree(verify_logits_pinned_);
    // Note: tree_idx_*, batch_tree_*, tree_top2_*, and tree_top4_* are
    // allocated via NewDevice<T>() and owned by `buffers_`, so freeing them
    // explicitly here would double-free when `buffers_` tears down.
    if (dfly_tree_pinned_ != nullptr) hipHostFree(dfly_tree_pinned_);
    if (dfly_prev_pinned_ != nullptr) hipHostFree(dfly_prev_pinned_);
    if (dfly_batch_pinned_ != nullptr) hipHostFree(dfly_batch_pinned_);
    if (dfly_h2d_pinned_ != nullptr) hipHostFree(dfly_h2d_pinned_);
    if (dfly_batch_slot_pinned_ != nullptr) {
      hipHostFree(dfly_batch_slot_pinned_);
      dfly_batch_slot_pinned_ = nullptr;
      dfly_batch_slot_dev_ = nullptr;
    }
    if (dfly_spec_h_ptrs_dev_ != nullptr) hipFree(dfly_spec_h_ptrs_dev_);
    if (dfly_h2d_ev_ != nullptr) hipEventDestroy(dfly_h2d_ev_);
    if (dfly_slot_h2d_ev_ != nullptr) {
      hipEventDestroy(dfly_slot_h2d_ev_);
      dfly_slot_h2d_ev_ = nullptr;
    }
    if (batch_meta_host_ != nullptr) hipHostFree(batch_meta_host_);
    if (batch_meta_dev_ != nullptr) hipFree(batch_meta_dev_);
    if (batch_kv_host_ != nullptr) hipHostFree(batch_kv_host_);
    if (batch_kv_dev_ != nullptr) hipFree(batch_kv_dev_);
    for (int g = 0; g < 2; ++g) {
      if (tokens_pinned_[g] != nullptr) hipHostFree(tokens_pinned_[g]);
      if (tokens_upload_ev_[g] != nullptr) hipEventDestroy(tokens_upload_ev_[g]);
      for (auto& s : eng_pinned_[g]) {
        if (s.rows != nullptr) hipHostFree(s.rows);
        if (s.valid != nullptr) hipHostFree(s.valid);
        if (s.ev != nullptr) hipEventDestroy(s.ev);
      }
    }
  }

void Hy4Engine::Impl::Load() {
    std::string error;
    reader_ = gufo::core::GgufReader::OpenFile(model_path_, &error);
    if (!reader_) throw std::runtime_error("open GGUF: " + error);
    auto bound = hy4::ModelWeights::Bind(*reader_, &error);
    if (!bound) throw std::runtime_error("bind weights: " + error);
    weights_ = std::move(*bound);
    config_ = weights_->config;
    if (context_ == 0) context_ = config_.context_length;
    if (run_layers_ == 0 || run_layers_ > config_.num_layers) {
      run_layers_ = config_.num_layers;
    }
    if (context_ > config_.context_length) {
      throw std::runtime_error("context exceeds the model limit");
    }
    auto plan = tp::TpPlan::Create(config_, rank_, world_, &error);
    if (!plan) throw std::runtime_error("TP plan: " + error);
    plan_ = *plan;
    hasher_ = std::make_unique<hy4::EngramHasher>(config_);
    if (config_.engram_enabled) {
      engram_store_ = hy4::EngramNvmeStore::OpenFromTensor(
          *reader_, weights_->per_layer_token_embd, plan_.engram.row_begin,
          plan_.engram.row_count, 16, &error);
      if (!engram_store_) throw std::runtime_error("Engram store: " + error);
      // Decode gathers a few rows every pass; one uncached row after the
      // disk slept costs its wake-up on the engine's critical path.
      // HY4_ENGRAM_KEEPAWAKE_MS=<n> sets the keep-awake period, 0 turns it
      // off.
      const char* keep_awake_ms = std::getenv("HY4_ENGRAM_KEEPAWAKE_MS");
      const int keep_awake_period =
          keep_awake_ms == nullptr ? 20 : std::atoi(keep_awake_ms);
      if (keep_awake_period > 0 &&
          !engram_store_->KeepAwake(std::chrono::milliseconds(keep_awake_period))) {
        std::fprintf(stderr, "[hy4] engram keep-awake unavailable: %s\n",
                     std::strerror(errno));
      }
    }
    if (qfn_mmq_init(0) != 0) {
      throw std::runtime_error("qfn_mmq_init failed");
    }
    if (const char* profile = std::getenv("GUFO_AR_PROFILE")) {
      ar_profile_left_ = ar_profile_total_ =
          static_cast<std::uint32_t>(std::max(0, std::atoi(profile)));
    }
    // Trunk attention is head-parallel on TP2: each rank keeps half the
    // query heads, its share of the per-head projections, and half the output
    // projection columns; the hidden residual is reduced after wo. The MTP
    // draft block stays whole because both ranks run the same draft.
    tp_attn_ = world_ == 2 && std::getenv("HY4_NO_TP_ATTN") == nullptr;
    if (const char* v = std::getenv("HY4_MMQ_TILE_COLS")) {
      qfn_mmq_set_routed_tile_cols(std::atoi(v));
    }
    if (const char* v = std::getenv("HY4_MMQ_MAX_ROWS")) {
      qfn_mmq_set_routed_max_expert_rows(std::atoi(v));
    }
    LoadWeights();
    // Step 26 Track 1B: the one and only point the live Q8 KV mode is fixed.
    // The toggle was sampled in the constructor; the checkpoint geometry and
    // the per-rank head counts only exist now.  Everything from here on (the
    // `kv_region` row stride, the cache descriptors, the runner's identity)
    // derives from `use_q8_kv_`, so it must never change again.
    use_q8_kv_ = (kv_q8_toggle_ || Step44AutoKvQ8Enabled(context_)) &&
                 Q8KvGeometryOk();
    // Step 29 Track 2A: one decision, taken here beside the Q8_0 KV mode, for
    // the whole boot. A Q8_0 boot already trims under layout 6, so the FP16
    // trim is its own mode and its own layout (7): rolling back with
    // HY4_NO_STEP29_SWA_TRIM=1 resumes layout 5 with zero corruption.
    swa_checkpoint_trim_ = !use_q8_kv_ && Step29SwaTrimEnabled();
    AllocateScratch();
    vision_encoder_ = Hy4VisionEncoder::Open(model_path_, vision_model_path_,
                                             config_.hidden_size,
                                             vision_max_pixels_);
    {
      const std::size_t npu_layers_count =
          std::min<std::size_t>(run_layers_, config_.num_layers);
      std::vector<Hy4NpuLayerConfig> npu_layers;
      npu_layers.reserve(npu_layers_count);
      for (std::size_t i = 0; i < npu_layers_count && i < layers_.size(); ++i) {
        const DeviceLayer& dl = layers_[i];
        Hy4NpuLayerConfig cfg{};
        cfg.is_swa = dl.is_swa;
        cfg.attn_gate = Hy4NpuTensorDesc{dl.attn_gate.data, dl.attn_gate.type,
                                         dl.attn_gate.rows, dl.attn_gate.cols};
        if (dl.engram_index >= 0) {
          cfg.engram_kv = Hy4NpuTensorDesc{dl.engram_kv.data, dl.engram_kv.type,
                                           dl.engram_kv.rows, dl.engram_kv.cols};
        }
        cfg.wo = Hy4NpuTensorDesc{dl.wo.data, dl.wo.type, dl.wo.rows, dl.wo.cols};
        // Step 30 Track 3 (arena 2): the shared expert, the routed up
        // projection and the two-stage MLA query projection join the arena so
        // SP2 can co-execute them behind the 512-expert MoE. Each desc keeps
        // the tensor's own block format; the arena encoder handles both Q8_0
        // and Q4_K, exactly as `wo` does. The ops are only enqueued when the
        // chunk policy's `*_enabled` gate opens (W2's ChunkPolicy), so a boot
        // whose arena cannot hold them behaves as before.
        cfg.gate_shexp = Hy4NpuTensorDesc{dl.gate_shexp.data,
                                         dl.gate_shexp.type,
                                         dl.gate_shexp.rows,
                                         dl.gate_shexp.cols};
        cfg.up_shexp = Hy4NpuTensorDesc{dl.up_shexp.data, dl.up_shexp.type,
                                       dl.up_shexp.rows, dl.up_shexp.cols};
        cfg.down_shexp = Hy4NpuTensorDesc{dl.down_shexp.data,
                                         dl.down_shexp.type,
                                         dl.down_shexp.rows,
                                         dl.down_shexp.cols};
        cfg.routed_up = Hy4NpuTensorDesc{dl.routed_up.data, dl.routed_up.type,
                                        dl.routed_up.rows,
                                        dl.routed_up.cols};
        cfg.wq_a = Hy4NpuTensorDesc{dl.wq_a.data, dl.wq_a.type, dl.wq_a.rows,
                                   dl.wq_a.cols};
        cfg.wq_b = Hy4NpuTensorDesc{dl.wq_b.data, dl.wq_b.type, dl.wq_b.rows,
                                   dl.wq_b.cols};
        npu_layers.push_back(cfg);
      }
      npu_offload_ = Hy4NpuOffload::Open(npu_layers);
    }
    if (pad_gib_ != 0) {
      auto pad = std::make_unique<GpuBuffer>(
          static_cast<std::size_t>(pad_gib_) << 30);
      Check(hipMemset(pad->ptr, 0, pad->bytes), "pad memset");
      buffers_.push_back(std::move(pad));
      std::fprintf(stderr, "[hy4] padded %u GiB\n", pad_gib_);
    }
    std::fprintf(stderr,
                 "[hy4] loaded rank %u/%u ctx=%u local weights=%.2f GiB\n",
                 rank_, world_, context_, static_cast<double>(weight_bytes_) /
                                                (1024.0 * 1024.0 * 1024.0));
    // `swa_window` is the rows a checkpoint keeps per SWA layer: one live
    // window under layout 6 (Q8_0) or layout 7 (Step 29 FP16 trim), the whole
    // device ring under layout 5. `swa_trim` says which of the two decided it.
    std::fprintf(stderr,
                 "[hy4] step26 kv_mode=%s mla_row_bytes=%zu swa_window=%u "
                 "swa_trim=%d max_batch_sessions=%u\n",
                 use_q8_kv_ ? "q8_0" : "f16",
                 use_q8_kv_ ? kQ8KvRowBytes : KvRowBytes(),
                 (use_q8_kv_ || swa_checkpoint_trim_) ? SwaCheckpointRows()
                                                      : SwaRows(),
                 swa_checkpoint_trim_ ? 1 : 0, kMaxBatchSessions);
  }

bool Hy4Engine::Impl::EnsureF16Ar(std::uint32_t count) {
    const std::size_t bytes = static_cast<std::size_t>(count) * sizeof(__half);
    if (bytes <= f16_ar_cap_) return true;
    if (f16_ar_ != nullptr) hipFree(f16_ar_);
    f16_ar_ = nullptr;
    f16_ar_cap_ = 0;
    if (hipMalloc(&f16_ar_, bytes) != hipSuccess) return false;
    f16_ar_cap_ = bytes;
    return true;
  }

void Hy4Engine::Impl::StageQueued(const Communicator::QueuedPartial& queued,
                   float* device, std::uint32_t count) {
    if (NoStep13() || NoStep13Ar()) {
      Check(hipMemsetAsync(queued.arrivals, 0, sizeof(std::uint32_t), nullptr),
            "tp all-reduce arrivals reset");
    }
    CheckKernel(hy4_stage_partial(device, queued.send, count,
                                  SumsOf(queued.send, count * sizeof(float)),
                                  queued.arrivals, queued.ready,
                                  queued.value),
                "tp all-reduce stage");
  }

std::uint32_t* Hy4Engine::Impl::SumsOf(void* send, std::size_t bytes) {
    return reinterpret_cast<std::uint32_t*>(
        static_cast<std::uint8_t*>(send) + bytes);
  }

void Hy4Engine::Impl::FinishQueued(const Communicator::QueuedPartial& queued, float* device,
                    std::uint32_t count) {
    CheckKernel(hy4_wait_value(queued.arrived, queued.value, queued.wait_ticks,
                               queued.timed_out),
                "tp all-reduce wait");
    if (ar_gate_on_ && ar_gate_counters_ != nullptr) {
      CheckKernel(hy4_gate(queued.peer, count * sizeof(float), queued.value,
                           ar_gate_tries_, ar_note_, ar_gate_counters_),
                  "tp all-reduce gate");
    }
    CheckKernel(hy4_add_rows(device, queued.peer, count), "tp all-reduce add");
  }

void Hy4Engine::Impl::StartSliced(float* data, std::uint32_t count,
                   Communicator::QueuedPartial* queued, bool half,
                   hipEvent_t profile[4]) {
    ++ar_count_;
    if (profile != nullptr) ArmExchange(profile);
    const std::size_t bytes =
        static_cast<std::size_t>(count) * (half ? sizeof(__half) : sizeof(float));
    std::string error;
    if (!comm_->QueuePartial(bytes, queued, &error)) {
      throw std::runtime_error("TP2 all-reduce queue failed: " + error);
    }
    if (NoStep13() || NoStep13Ar()) {
      Check(hipMemsetAsync(queued->arrivals, 0, sizeof(std::uint32_t), nullptr),
            "tp all-reduce arrivals reset");
    }
    if (half) {
      CheckKernel(hy4_stage_partial_f16(data, queued->send, count,
                                        SumsOf(queued->send, bytes),
                                        queued->arrivals, queued->ready,
                                        queued->value),
                  "tp all-reduce stage f16");
    } else {
      CheckKernel(hy4_stage_partial(data, queued->send, count,
                                    SumsOf(queued->send, bytes),
                                    queued->arrivals, queued->ready,
                                    queued->value),
                  "tp all-reduce stage");
    }
    if (profile != nullptr && profile[0] != nullptr) {
      Check(hipEventRecord(profile[1]), "tp all-reduce profile record");
    }
  }

void Hy4Engine::Impl::FinishSliced(const Communicator::QueuedPartial& queued, float* data,
                    std::uint32_t count, bool half, int site,
                    hipEvent_t profile[4]) {
    if (profile != nullptr && profile[0] != nullptr) {
      Check(hipEventRecord(profile[2]), "tp all-reduce profile record");
    }
    CheckKernel(hy4_wait_value(queued.arrived, queued.value, queued.wait_ticks,
                               queued.timed_out),
                "tp all-reduce wait");
    if (ar_gate_on_ && ar_gate_counters_ != nullptr) {
      const std::size_t bytes =
          static_cast<std::size_t>(count) *
          (half ? sizeof(__half) : sizeof(float));
      CheckKernel(hy4_gate(queued.peer, static_cast<std::uint32_t>(bytes),
                           queued.value, ar_gate_tries_, ar_note_,
                           ar_gate_counters_),
                  "tp all-reduce gate");
    }
    if (half) {
      CheckKernel(hy4_add_rows_f16_peer(data, queued.peer, count),
                  "tp all-reduce add f16");
    } else {
      CheckKernel(hy4_add_rows(data, queued.peer, count), "tp all-reduce add");
    }
    if (profile != nullptr) CloseExchange(profile, site, count);
  }

void Hy4Engine::Impl::LogLayerTrace(const char* tag, const char* mode, std::uint32_t pos,
                     std::uint32_t T, std::uint32_t il, const float* d_row,
                     std::uint32_t n) {
    if (n == 0) return;
    Check(hipDeviceSynchronize(), "layer trace sync");
    std::vector<float> host(n);
    Check(hipMemcpy(host.data(), d_row,
                    static_cast<std::size_t>(n) * sizeof(float),
                    hipMemcpyDeviceToHost),
          "layer trace copy");
    double sum_sq = 0.0;
    double max_abs = 0.0;
    std::uint64_t h = 1469598103934665603ULL;
    for (float v : host) {
      const double dv = static_cast<double>(v);
      const double av = std::fabs(dv);
      sum_sq += dv * dv;
      if (av > max_abs) max_abs = av;
      std::uint32_t bits = 0;
      std::memcpy(&bits, &v, sizeof(bits));
      h = (h ^ bits) * 1099511628211ULL;
    }
    const double rms = std::sqrt(sum_sq / static_cast<double>(n));
    const float s0 = host[0];
    const float s1 = host[n / 2];
    const float s2 = host[n - 1];
    std::fprintf(stderr,
                 "[%s] mode=%s pos=%u T=%u il=%u rms=%.6f max=%.6f s0=%.6f "
                 "s1=%.6f s2=%.6f hash=%016llx\n",
                 tag, mode, pos, T, il, rms, max_abs, s0, s1, s2,
                 static_cast<unsigned long long>(h));
  }

bool Hy4Engine::Impl::ProjectAttnGateOnly(const DeviceLayer& l, std::uint32_t rows,
                           std::size_t v_off, std::size_t heads_off,
                           std::uint32_t hidden, std::uint32_t layer_v_dim,
                           std::uint32_t v_head, const void* gate_f16,
                           bool allow_wv_f16, bool heads_is_half) {
    const void* heads_half_ptr =
        reinterpret_cast<const __half*>(b_attn_heads_) + heads_off;
    const bool can_fused =
        up16_enabled_ && rows >= 128 && gate_f16 != nullptr &&
        layer_v_dim % 256 == 0 && hidden % 256 == 0 &&
        l.attn_gate.type == GgmlType::kQ8_0 && l.wo.type == GgmlType::kQ8_0 &&
        !Hy4FileExists("/tmp/hy4-no-fused-attn-gate");
    const bool wv_tiled_f16 =
        can_fused && allow_wv_f16 && rows >= 128 &&
        !Hy4FileExists("/tmp/hy4-no-wv-f16") &&
        (heads_is_half
             ? hy4_apply_wv_f16_in_half(heads_half_ptr, l.wv_b.data, rows,
                                        l.heads, config_.kv_lora_rank, v_head,
                                        b_attn_proj_ + v_off, nullptr) != 0
             : hy4_apply_wv_f16(b_attn_heads_ + heads_off, l.wv_b.data, rows,
                                l.heads, config_.kv_lora_rank, v_head,
                                b_attn_proj_ + v_off) != 0);
    const bool wv_wmma_f16 =
        !wv_tiled_f16 && !heads_is_half && can_fused && allow_wv_f16 &&
        rows < 128 && !NoStep7() && !NoStep7Proj() &&
        l.wv_b.type == GgmlType::kQ8_0 && config_.kv_lora_rank % 128 == 0 &&
        v_head % 16 == 0 && !Hy4FileExists("/tmp/hy4-no-wv-f16") &&
        hy4_f16_wv_b_f16(b_attn_heads_ + heads_off, l.wv_b.data, rows, l.heads,
                         config_.kv_lora_rank, v_head, b_attn_proj_ + v_off,
                         nullptr) == 0;
    const bool wv_f16 = wv_tiled_f16 || wv_wmma_f16;
    if (!wv_f16) {
      if (heads_is_half) {
        if (l.wv_b.type == GgmlType::kQ8_0 && v_head % 16 == 0 &&
            config_.kv_lora_rank % 256 == 0 &&
            hy4_f16_dense(static_cast<int>(l.wv_b.type), l.wv_b.data,
                          heads_half_ptr, b_attn_proj_ + v_off, v_head, rows,
                          config_.kv_lora_rank, l.heads, /*X_HALF=*/1u,
                          nullptr) == 0) {
          // Projected directly from FP16 attention heads.
        } else {
          throw std::runtime_error("apply_wv heads_is_half unsupported shape");
        }
      } else {
        const bool wv_q8_ok =
            rows >= 2 && rows <= 64 && l.wv_b.type == GgmlType::kQ8_0 &&
            v_head % 16 == 0 && config_.kv_lora_rank % 256 == 0 &&
            std::getenv("HY4_NO_WV_Q8") == nullptr &&
            !Hy4FileExists("/tmp/hy4-no-wv-q8");
        bool wv_q8 = false;
        if (wv_q8_ok && rows >= 17 && (NoStep10() || NoStep10Wvb()) &&
            config_.kv_lora_rank <= 2u * v_head &&
            std::getenv("HY4_NO_WV_F16X") == nullptr &&
            !Hy4FileExists("/tmp/hy4-no-wv-f16x") &&
            hy4_f32_to_f16_flat(
                b_attn_heads_ + heads_off, b_attn_gate_ + v_off,
                static_cast<std::uint64_t>(rows) * l.heads *
                    config_.kv_lora_rank) != 0) {
          wv_q8 =
              hy4_f16_dense(static_cast<int>(l.wv_b.type), l.wv_b.data,
                            b_attn_gate_ + v_off, b_attn_proj_ + v_off, v_head,
                            rows, config_.kv_lora_rank, l.heads, /*X_HALF=*/1u,
                            nullptr) == 0;
        }
        if (!wv_q8 && wv_q8_ok) {
          wv_q8 =
              hy4_f16_dense(static_cast<int>(l.wv_b.type), l.wv_b.data,
                            b_attn_heads_ + heads_off, b_attn_proj_ + v_off,
                            v_head, rows, config_.kv_lora_rank, l.heads, 0u,
                            nullptr) == 0;
        }
        if (!wv_q8) {
          CheckKernel(hy4_apply_wv(b_attn_heads_ + heads_off, l.wv_b.data, rows,
                                   l.heads, config_.kv_lora_rank, v_head,
                                   b_attn_proj_ + v_off),
                      "batch apply wv");
        }
      }
    }
    if (!can_fused) return false;
    std::uint32_t npu_done = 0u;
    const std::ptrdiff_t l_off = &l - layers_.data();
    if (l_off >= 0 && static_cast<std::size_t>(l_off) < layers_.size()) {
      if (auto* job = npu_chunk_.FindJob(Hy4NpuOp::kAttnGate,
                                         static_cast<std::uint32_t>(l_off),
                                         gate_f16, rows)) {
        (void)npu_chunk_.offload->FinishAttnGate(
            job, b_attn_proj_ + v_off, wv_f16, b_attn_gate_ + v_off, &npu_done,
            nullptr);
      }
    }
    if (npu_done < rows) {
      const std::uint32_t rem = rows - npu_done;
      const void* gate_tail = static_cast<const void*>(
          static_cast<const __half*>(gate_f16) +
          static_cast<std::size_t>(npu_done) * hidden);
      void* out_tail = static_cast<void*>(
          reinterpret_cast<__half*>(b_attn_gate_ + v_off) +
          static_cast<std::size_t>(npu_done) * layer_v_dim);
      if (wv_f16) {
        const void* proj_tail = static_cast<const void*>(
            reinterpret_cast<const __half*>(b_attn_proj_ + v_off) +
            static_cast<std::size_t>(npu_done) * layer_v_dim);
        gufo::hip::LaunchBatchedQuantGEMMAttnGateFp16InHalf(
            l.attn_gate.type, l.attn_gate.data, gate_tail, proj_tail, out_tail,
            rem, layer_v_dim, hidden, nullptr);
      } else {
        const float* proj_tail =
            (b_attn_proj_ + v_off) +
            static_cast<std::size_t>(npu_done) * layer_v_dim;
        gufo::hip::LaunchBatchedQuantGEMMAttnGateFp16(
            l.attn_gate.type, l.attn_gate.data, gate_tail, proj_tail, out_tail,
            rem, layer_v_dim, hidden, nullptr);
      }
    }
    return true;
  }

void Hy4Engine::Impl::RunAttnWoRows(const DeviceLayer& l, std::uint32_t rows,
                     const void* gate_f16, float* out_f32,
                     std::uint32_t layer_v_dim, std::uint32_t hidden,
                     int npu_wo_slot) {
    if (rows == 0u) return;
    const std::ptrdiff_t l_off = &l - layers_.data();
    Hy4NpuOffload::PendingJob wo_job{};
    if (npu_wo_slot >= 0 && !NoStep12() && l_off >= 0 &&
        static_cast<std::size_t>(l_off) < layers_.size()) {
      wo_job = npu_chunk_.EnqueueDirect(
          Hy4NpuOp::kAttnWo, static_cast<std::uint32_t>(l_off), npu_wo_slot,
          /*is_peer=*/(npu_wo_slot == 1), gate_f16, rows);
    }
    if (wo_job.active) {
      if (wo_job.npu_rows < rows) {
        const __half* gate_rem =
            static_cast<const __half*>(gate_f16) +
            static_cast<std::size_t>(wo_job.npu_rows) * layer_v_dim;
        float* out_rem =
            out_f32 + static_cast<std::size_t>(wo_job.npu_rows) * hidden;
        gufo::hip::LaunchBatchedQuantGEMMFp16(
            l.wo.type, l.wo.data, gate_rem, out_rem, rows - wo_job.npu_rows,
            hidden, layer_v_dim, nullptr);
      }
      std::uint32_t wo_done = 0u;
      (void)npu_chunk_.offload->FinishLinear(&wo_job, nullptr, out_f32,
                                             &wo_done, nullptr);
      if (wo_done < wo_job.npu_rows) {
        const __half* gate_fb =
            static_cast<const __half*>(gate_f16) +
            static_cast<std::size_t>(wo_done) * layer_v_dim;
        float* out_fb = out_f32 + static_cast<std::size_t>(wo_done) * hidden;
        gufo::hip::LaunchBatchedQuantGEMMFp16(
            l.wo.type, l.wo.data, gate_fb, out_fb, wo_job.npu_rows - wo_done,
            hidden, layer_v_dim, nullptr);
      }
    } else {
      gufo::hip::LaunchBatchedQuantGEMMFp16(
          l.wo.type, l.wo.data, gate_f16, out_f32, rows, hidden, layer_v_dim,
          nullptr);
    }
  }

void Hy4Engine::Impl::ProjectAttnOutRows(const DeviceLayer& l, std::uint32_t rows,
                          std::size_t h_off, std::size_t v_off,
                          std::size_t heads_off, std::uint32_t hidden,
                          std::uint32_t layer_v_dim, std::uint32_t v_head,
                          const float* gate_in, const void* gate_q8,
                          const void* gate_f16, bool allow_wv_f16,
                          bool heads_is_half, int npu_wo_slot) {
    if (ProjectAttnGateOnly(l, rows, v_off, heads_off, hidden, layer_v_dim,
                            v_head, gate_f16, allow_wv_f16, heads_is_half)) {
      RunAttnWoRows(l, rows, b_attn_gate_ + v_off, b_attn_out_ + h_off,
                    layer_v_dim, hidden, npu_wo_slot);
    } else {
      const bool f16_attn_gate =
          rows >= 9 && rows <= 127 && gate_f16 != nullptr &&
          l.attn_gate.type == GgmlType::kQ8_0 && l.wo.type == GgmlType::kQ8_0 &&
          layer_v_dim % 256 == 0 && hidden % 256 == 0 &&
          std::getenv("HY4_NO_F16_DENSE") == nullptr &&
          !Hy4FileExists("/tmp/hy4-no-f16-dense-mid") &&
          !Hy4FileExists("/tmp/hy4-no-f16-attn-gate") &&
          hy4_f16_dense_attn_gate(
              static_cast<int>(l.attn_gate.type), l.attn_gate.data, gate_f16,
              b_attn_gate_ + v_off, layer_v_dim, rows, hidden, 1u,
              /*X_HALF|OUT_HALF=*/3u, b_attn_proj_ + v_off, nullptr) == 0 &&
          hy4_f16_dense(
              static_cast<int>(l.wo.type), l.wo.data, b_attn_gate_ + v_off,
              b_attn_out_ + h_off, hidden, rows, layer_v_dim, 1u,
              /*X_HALF=*/1u, nullptr) == 0;
      if (!f16_attn_gate) {
        const bool gate_gemv =
            rows > 0 && rows <= 8 && l.attn_gate.type == GgmlType::kQ8_0 &&
            std::getenv("HY4_NO_GEMV_DENSE") == nullptr &&
            !Hy4FileExists("/tmp/hy4-no-gemv-dense") &&
            hy4_gemv_gate(static_cast<int>(l.attn_gate.type), l.attn_gate.data,
                          gate_in + h_off, b_attn_proj_ + v_off, layer_v_dim,
                          hidden, rows, gemv_scratch_, nullptr) == 0;
        if (!gate_gemv) {
          DenseMatmulN(l.attn_gate, gate_in + h_off, b_attn_gate_ + v_off,
                       layer_v_dim, rows, hidden, gate_q8, gate_f16);
          CheckKernel(hy4_sigmoid_mul(b_attn_proj_ + v_off, b_attn_gate_ + v_off,
                                      rows * layer_v_dim),
                      "batch attn gate");
        }
        DenseMatmulN(l.wo, b_attn_proj_ + v_off, b_attn_out_ + h_off, hidden,
                     rows, layer_v_dim);
      }
    }
  }

void Hy4Engine::Impl::ProjectOutSliced(const DeviceLayer& l, std::uint32_t T,
                        std::uint32_t hidden, std::uint32_t layer_v_dim,
                        std::uint32_t v_head, const float* gate_input,
                        const void* gate_input_f16) {
    ArmArProfile();
    if (!ar_samples_.empty()) DrainArProfile();
    // AllReduce exchanges the pass in chunks of ArChunkFloats floats. Where
    // a chunk ends on a row the slices stay inside the chunks; a chunk that
    // ends inside a row would need a slice to change precision midway, so
    // there the slices are not tied to the chunks.
    const std::uint32_t chunk = ArChunkFloats();
    const std::uint32_t chunk_rows = chunk % hidden == 0 ? chunk / hidden : 0;
    // A slice is a whole chunk's rows (2048 with the deployment's chunk),
    // so that the value projection and the two GEMMs behind it run on as
    // many rows as the pass's other projections do; /tmp/hy4-slice-1024
    // halves that.
    const bool whole = chunk_rows >= 1024u;
    const std::uint32_t slice_rows =
        whole && !Hy4FileExists("/tmp/hy4-slice-1024") ? chunk_rows : 1024u;
    const bool half_ok = std::getenv("HY4_NO_AR_F16") == nullptr;
    const auto down64 = [](std::uint32_t n) { return n & ~63u; };
    std::vector<std::uint32_t> sizes;
    std::vector<std::uint8_t> halves;
    // Slices of one whole-row exchange, `count` floats over `left` rows;
    // `last` for the pass's last chunk.
    const auto plan = [&](std::uint32_t left, std::size_t count, bool last) {
      const std::uint8_t half =
          UseArF16(kArAttnOut,
                   static_cast<std::uint32_t>(
                       std::min<std::size_t>(count, std::size_t(1) << 20)))
              ? 1
              : 0;
      if (whole && slice_rows == chunk_rows && !last && left <= chunk_rows) {
        sizes.push_back(left);
        halves.push_back(half);
        return;
      }
      while (left > slice_rows + 1024u) {
        sizes.push_back(slice_rows);
        halves.push_back(half);
        left -= slice_rows;
      }
      // The last chunk is split in halves, the second halved again, so that
      // what the pass waits for at the end is short: each a whole GEMM row
      // block of 64 rows but the last.
      const std::uint32_t a = left >= 192u ? down64(left / 2) : left;
      sizes.push_back(a);
      halves.push_back(half);
      if (a != left) {
        const std::uint32_t rest = left - a;
        const std::uint32_t b = rest >= 192u ? down64(rest / 2) : rest;
        sizes.push_back(b);
        halves.push_back(half);
        if (b != rest) {
          sizes.push_back(rest - b);
          halves.push_back(half);
        }
      }
    };
    if (chunk_rows != 0) {
      for (std::uint32_t row = 0; row < T; row += chunk_rows) {
        const std::uint32_t n = std::min(chunk_rows, T - row);
        plan(n, static_cast<std::size_t>(n) * hidden, row + chunk_rows >= T);
      }
    } else {
      plan(T, static_cast<std::size_t>(T) * hidden, true);
    }
    if (std::getenv("HY4_AR_TRACE") != nullptr) {
      std::string plan_text;
      for (std::size_t i = 0; i < sizes.size(); ++i) {
        plan_text += std::to_string(sizes[i]);
        plan_text += halves[i] != 0 ? "h" : "";
        plan_text += " ";
      }
      std::fprintf(stderr,
                   "[slice] T=%u chunk_rows=%u slice_rows=%u half_ok=%d pos=%zu "
                   "plan=%s\n",
                   T, chunk_rows, slice_rows, half_ok ? 1 : 0,
                   current_ != nullptr ? current_->tokens.size() : 0,
                   plan_text.c_str());
    }
    std::vector<Communicator::QueuedPartial> queued(sizes.size());
    std::vector<std::array<hipEvent_t, 4>> profiles(sizes.size());
    for (auto& profile : profiles) profile.fill(nullptr);
    std::vector<std::uint32_t> first(sizes.size());
    std::uint32_t row = 0;
    for (std::uint32_t s = 0; s < sizes.size(); ++s) {
      first[s] = row;
      const std::uint32_t rows = sizes[s];
      const std::size_t v0 = static_cast<std::size_t>(row) * layer_v_dim;
      const std::size_t h0 = static_cast<std::size_t>(row) * hidden;
      const std::size_t heads0 =
          static_cast<std::size_t>(row) * l.heads * config_.kv_lora_rank;
      const void* gate_f16 =
          gate_input_f16 != nullptr
              ? static_cast<const void*>(
                    static_cast<const __half*>(gate_input_f16) + h0)
              : nullptr;
      ProjectAttnOutRows(l, rows, h0, v0, heads0, hidden, layer_v_dim, v_head,
                         gate_input, nullptr, gate_f16, true);
      if (s >= 2) {
        const std::uint32_t d = s - 2;
        FinishSliced(queued[d],
                     b_attn_out_ +
                         static_cast<std::size_t>(first[d]) * hidden,
                     sizes[d] * hidden, halves[d] != 0, kArAttnOut,
                     profiles[d].data());
      }
      StartSliced(b_attn_out_ + h0, rows * hidden, &queued[s], halves[s] != 0,
                  profiles[s].data());
      row += rows;
    }
    for (std::uint32_t s = sizes.size() > 2 ? sizes.size() - 2 : 0;
         s < sizes.size(); ++s) {
      FinishSliced(queued[s],
                   b_attn_out_ + static_cast<std::size_t>(first[s]) * hidden,
                   sizes[s] * hidden, halves[s] != 0, kArAttnOut,
                   profiles[s].data());
    }
  }

std::uint32_t Hy4Engine::Impl::ArChunkFloats() {
    std::call_once(ar_chunk_once_, [&] {
      // Step 28: 2,304 rows at hidden = 3,072 reads 27.7 MiB of floats.
      // The SP2 pass halves a chunk, so the chunk must carry 2,304 rows for
      // a 4,608-row elastic pass (and 2,176 for a 4,189-token image) to fit
      // in one sequence-parallel exchange; the partial window holds 48 MiB.
      ar_chunk_floats_ = 2304u * 3072u;  // 2,304 rows at hidden = 3,072
      if (std::FILE* f = std::fopen("/tmp/hy4-ar-chunk-floats", "r")) {
        int value = 0;
        if (std::fscanf(f, "%d", &value) == 1 && value >= 65536) {
          ar_chunk_floats_ = static_cast<std::uint32_t>(value);
        }
        std::fclose(f);
      }
      if (comm_ && comm_->world_size() > 1) {
        std::fprintf(stderr,
                     "[tp] event=exchange_plan chunk_floats=%u world=%u\n",
                     ar_chunk_floats_, comm_->world_size());
      }
    });
    return ar_chunk_floats_;
  }

bool Hy4Engine::Impl::SlicedExchangeEligible(std::uint32_t rows,
                                            std::uint32_t min_rows) {
    return tp_attn_ && rows >= min_rows &&
           std::getenv("HY4_NO_SLICED_AR") == nullptr;
  }

bool Hy4Engine::Impl::UseArF16(int site, std::uint32_t count) const {
    if (std::getenv("HY4_NO_AR_F16") != nullptr) return false;
    if (count >= (1u << 20)) return true;
    if (count < 1024u || (count & 1u) != 0u) return false;
    if (std::getenv("HY4_NO_AR_F16_SMALL") != nullptr ||
        Hy4FileExists("/tmp/hy4-no-ar-f16-small")) {
      return false;
    }
    if (site == kArAttnOut) {
      // Step 30 Track 1A: raise the verify-block cap from 64 -> 96 rows
      // (matching kMaxVerifyRows = 96 for C = 12 sessions) while keeping
      // T = 97..255 prefill tail chunks on FP32 so canonical 4K-256 greedy
      // hashes stay bit-exact.
      const std::uint32_t max_floats =
          Step30ArF16GapEnabled() ? (96u * 3072u) : (64u * 3072u);
      const std::uint32_t min_floats =
          Step42VerifyFp32ArEnabled()
              ? (16u * config_.hidden_size + 1u)
              : (32u << 10);
      return count >= min_floats && count <= max_floats &&
             std::getenv("HY4_NO_AR_F16_ATTN") == nullptr &&
             !Hy4FileExists("/tmp/hy4-no-ar-f16-attn");
    }
    if (site == kArLatent) {
      // Step 30 Track 1A: same 64 -> 96 row cap for the MoE latent.
      const std::uint32_t max_floats =
          Step30ArF16GapEnabled() ? (96u * 1536u) : (64u * 1536u);
      const std::uint32_t min_floats =
          Step42VerifyFp32ArEnabled()
              ? (16u * config_.expert_latent + 1u)
              : (16u << 10);
      return count >= min_floats && count <= max_floats &&
             std::getenv("HY4_NO_AR_F16_LATENT") == nullptr &&
             !Hy4FileExists("/tmp/hy4-no-ar-f16-latent");
    }
    if (site == kArEngram) {
      return count >= (160u << 10) &&
             std::getenv("HY4_NO_AR_F16_ENGRAM") == nullptr &&
             !Hy4FileExists("/tmp/hy4-no-ar-f16-engram");
    }
    return false;
  }

void Hy4Engine::Impl::ArmArProfile() {
    const auto now = std::chrono::steady_clock::now();
    if (now - ar_profile_read_ < std::chrono::milliseconds(250)) return;
    ar_profile_read_ = now;
    std::FILE* f = std::fopen("/tmp/hy4-ar-profile", "r");
    if (f == nullptr) return;
    int value = 0;
    const bool read = std::fscanf(f, "%d", &value) == 1;
    std::fclose(f);
    std::remove("/tmp/hy4-ar-profile");
    if (read && value > 0) {
      // A new window starts clean: whatever the previous one still held is
      // not read.
      for (const ArSample& sample : ar_samples_) {
        Check(hipEventDestroy(sample.start), "tp all-reduce profile destroy");
        Check(hipEventDestroy(sample.stage_end),
              "tp all-reduce profile destroy");
        Check(hipEventDestroy(sample.wait_start),
              "tp all-reduce profile destroy");
        Check(hipEventDestroy(sample.wait_end), "tp all-reduce profile destroy");
      }
      ar_samples_.clear();
      for (auto& site : ar_profile_n_)
        for (auto& n : site) n = 0;
      for (auto& site : ar_profile_ms_)
        for (auto& ms : site) ms[0] = ms[1] = ms[2] = 0.0;
      for (auto& site : ar_profile_wait_max_)
        for (auto& ms : site) ms = 0.0;
      ar_profile_left_ = ar_profile_total_ = static_cast<std::uint32_t>(value);
      ar_profile_done_ = false;
    }
  }

void Hy4Engine::Impl::DrainArProfile() {
    while (!ar_samples_.empty() &&
           hipEventQuery(ar_samples_.front().wait_end) == hipSuccess) {
      const ArSample sample = ar_samples_.front();
      ar_samples_.pop_front();
      float stage = 0.0F;
      float queue = 0.0F;
      float wait = 0.0F;
      Check(hipEventElapsedTime(&stage, sample.start, sample.stage_end),
            "tp all-reduce profile elapsed");
      Check(hipEventElapsedTime(&queue, sample.stage_end, sample.wait_start),
            "tp all-reduce profile elapsed");
      Check(hipEventElapsedTime(&wait, sample.wait_start, sample.wait_end),
            "tp all-reduce profile elapsed");
      Check(hipEventDestroy(sample.start), "tp all-reduce profile destroy");
      Check(hipEventDestroy(sample.stage_end),
            "tp all-reduce profile destroy");
      Check(hipEventDestroy(sample.wait_start),
            "tp all-reduce profile destroy");
      Check(hipEventDestroy(sample.wait_end), "tp all-reduce profile destroy");
      ++ar_profile_n_[sample.site][sample.bucket];
      ar_profile_ms_[sample.site][sample.bucket][0] += stage;
      ar_profile_ms_[sample.site][sample.bucket][1] += queue;
      ar_profile_ms_[sample.site][sample.bucket][2] += wait;
      ar_profile_wait_max_[sample.site][sample.bucket] =
          std::max(ar_profile_wait_max_[sample.site][sample.bucket],
                   static_cast<double>(wait));
    }
    if (ar_profile_total_ != 0 && ar_profile_left_ == 0 &&
        ar_samples_.empty() && !ar_profile_done_) {
      ar_profile_done_ = true;
      std::fprintf(stderr, "[ar-profile]");
      for (int site = 0; site < kArSites; ++site) {
        std::uint64_t n = 0;
        double stage_ms = 0.0, queue_ms = 0.0, wait_ms = 0.0,
               wait_max = 0.0;
        for (int bucket = 0; bucket < 3; ++bucket) {
          n += ar_profile_n_[site][bucket];
          stage_ms += ar_profile_ms_[site][bucket][0];
          queue_ms += ar_profile_ms_[site][bucket][1];
          wait_ms += ar_profile_ms_[site][bucket][2];
          wait_max = std::max(wait_max, ar_profile_wait_max_[site][bucket]);
        }
        if (n == 0) continue;
        const double count = static_cast<double>(n);
        std::fprintf(stderr,
                     "  %s n=%llu stage=%.1fus queue=%.1fus wait=%.1fus "
                     "wait_ms=%.1f max=%.1fus",
                     kArSiteNames[site], static_cast<unsigned long long>(n),
                     stage_ms * 1000.0 / count, queue_ms * 1000.0 / count,
                     wait_ms * 1000.0 / count, wait_ms, wait_max * 1000.0);
      }
      std::fprintf(stderr, "\n");
    }
  }

void Hy4Engine::Impl::ArmExchange(hipEvent_t profile[4]) {
    for (int i = 0; i < 4; ++i) profile[i] = nullptr;
    if (ar_profile_left_ == 0) return;
    --ar_profile_left_;
    for (int i = 0; i < 4; ++i) {
      Check(hipEventCreate(&profile[i]), "tp all-reduce profile event");
    }
    Check(hipEventRecord(profile[0]), "tp all-reduce profile record");
  }

void Hy4Engine::Impl::CloseExchange(hipEvent_t profile[4], int site, std::uint32_t count) {
    if (profile[0] == nullptr) return;
    Check(hipEventRecord(profile[3]), "tp all-reduce profile record");
    // small: decode and verify rows; mid: under one F16 chunk; large: F16.
    const int bucket = count <= 65536 ? 0 : count < (1u << 20) ? 1 : 2;
    ar_samples_.push_back(ArSample{.start = profile[0],
                                   .stage_end = profile[1],
                                   .wait_start = profile[2],
                                   .wait_end = profile[3],
                                   .bucket = bucket,
                                   .site = site});
    DrainArProfile();
  }

void Hy4Engine::Impl::ArmArProbes() {
    const auto now = std::chrono::steady_clock::now();
    if (now - ar_probe_read_ < std::chrono::milliseconds(250)) return;
    ar_probe_read_ = now;
    if (std::FILE* f = std::fopen("/tmp/hy4-ar-probes", "r")) {
      int value = 3;
      if (std::fscanf(f, "%d", &value) == 1 && ar_diag_ != nullptr) {
        ar_probe_mode_ = static_cast<std::uint32_t>(value) & 3u;
      }
      std::fclose(f);
    }
    if (std::FILE* f = std::fopen("/tmp/hy4-ar-settle-us", "r")) {
      long long value = 0;
      if (std::fscanf(f, "%lld", &value) == 1) ar_settle_us_ = value > 0 ? static_cast<std::uint64_t>(value) : 0;
      std::fclose(f);
    }
    ar_gate_on_ = ArSwitch("/tmp/hy4-ar-gate", ar_gate_on_ ? 1 : 0) != 0;
    ar_gate_tries_ = static_cast<std::uint32_t>(ArSwitch(
                         "/tmp/hy4-ar-gate-tries",
                         static_cast<int>(ar_gate_tries_)));
    ar_pre_noop_ = ArSwitch("/tmp/hy4-ar-pre-noop", ar_pre_noop_ ? 1 : 0) != 0;
    ar_pre_us_ = static_cast<std::uint64_t>(std::max(
                     0, ArSwitch("/tmp/hy4-ar-pre-us",
                                 static_cast<int>(ar_pre_us_))));
    ar_recheck_ = ArSwitch("/tmp/hy4-ar-recheck", ar_recheck_ ? 1 : 0) != 0;
    engram_copy_ = ArSwitch("/tmp/hy4-engram-copy", engram_copy_ ? 1 : 0) != 0;
    // The probes on every row of the focused layers, as a decimal mask.
    focus_mask_ = static_cast<std::uint32_t>(std::max(
        0, ArSwitch("/tmp/hy4-nan-focus-mask", static_cast<int>(focus_mask_))));
  }

void Hy4Engine::Impl::ResetRecheckCounters() {
    Check(hipMemset(ar_recheck_counters_, 0, 6 * sizeof(std::uint32_t)),
          "ar recheck clear");
    const std::uint32_t never[2] = {0xffffffffu, 0xffffffffu};
    Check(hipMemcpy(ar_recheck_counters_ + 1, never, sizeof(never),
                    hipMemcpyHostToDevice),
          "ar recheck arm");
    Check(hipMemcpy(ar_recheck_counters_ + 4, never, sizeof(never[0]),
                    hipMemcpyHostToDevice),
          "ar recheck arm");
  }

void Hy4Engine::Impl::ReportRecheck(const char* where) {
    if (ar_recheck_counters_ == nullptr) return;
    std::uint32_t counts[8] = {};
    Check(hipMemcpy(counts, ar_recheck_counters_, sizeof(counts),
                    hipMemcpyDeviceToHost),
          "ar recheck copy");
    // The first reports show the comparison agrees with the stage kernel.
    if (counts[0] != 0 || counts[3] != 0 || ar_recheck_reports_ < 3) {
      std::fprintf(stderr,
                   "[recheck] %s checked=%u matched=%u changed=%u"
                   " first(note %u block %u) unstable=%u first(note %u block %u)\n",
                   where, counts[6], counts[7], counts[0], counts[1],
                   counts[2], counts[3], counts[4], counts[5]);
    }
    ++ar_recheck_reports_;
    ResetRecheckCounters();
  }

bool Hy4Engine::Impl::EngramDumpReady(std::uint32_t chunk_floats) {
    if (!engram_copy_ || nan_flags_ == nullptr) return false;
    if (engram_post_ == nullptr) {
      engram_post_ = NewDevice<float>(static_cast<std::size_t>(kEngramDumpChunks) * chunk_floats);
      engram_peer_ = NewDevice<std::uint16_t>(static_cast<std::size_t>(kEngramDumpChunks) * chunk_floats);
      engram_final_ = NewDevice<float>(static_cast<std::size_t>(scratch_chunk_tokens()) * config_.hidden_size * (config_.hc_mult + 1));
      engram_state_ = NewDevice<float>(static_cast<std::size_t>(scratch_chunk_tokens()) * config_.hc_mult * config_.hidden_size);
      engram_rows_kept_ = NewDevice<float>(static_cast<std::size_t>(scratch_chunk_tokens()) * config_.engram_columns * config_.engram_head_dim);
      engram_kept_ = NewDevice<std::uint32_t>(1);
      Check(hipMemset(engram_kept_, 0, sizeof(std::uint32_t)), "engram kept clear");
      engram_chunk_floats_ = chunk_floats;
    }
    return engram_chunk_floats_ == chunk_floats;
  }

void Hy4Engine::Impl::EngramDumpChunk(const Exchange& exchange) {
    const std::size_t at = static_cast<std::size_t>(exchange.engram_chunk);
    CheckKernel(hy4_copy_bytes(
                    exchange.queued.peer, engram_peer_ + at * engram_chunk_floats_,
                    static_cast<std::size_t>(exchange.count) *
                        (exchange.half ? sizeof(__half) : sizeof(float))),
                "engram peer keep");
    CheckKernel(hy4_copy_floats(exchange.data,
                                engram_post_ + at * engram_chunk_floats_,
                                exchange.count),
                "engram post keep");
  }

void Hy4Engine::Impl::EngramKeepLayer(std::uint32_t il, std::uint32_t count) {
    if (engram_post_ == nullptr) return;
    const unsigned int* flag = nan_flags_ + il * kNanProbes + 6;
    CheckKernel(hy4_copy_if(b_engram_rows_, engram_rows_kept_,
                            static_cast<std::size_t>(count) * config_.engram_columns *
                                config_.engram_head_dim,
                            flag, engram_kept_, il + 1),
                "engram rows keep");
    CheckKernel(hy4_copy_if(b_engram_kv_, engram_final_,
                            static_cast<std::size_t>(count) * config_.hidden_size *
                                (config_.hc_mult + 1),
                            flag, engram_kept_, il + 1),
                "engram kv keep");
    CheckKernel(hy4_copy_if(b_hc_state_, engram_state_,
                            static_cast<std::size_t>(count) * config_.hc_mult * config_.hidden_size,
                            flag, engram_kept_, il + 1),
                "engram state keep");
  }

void Hy4Engine::Impl::EngramDumpWrite(std::uint32_t T) {
    if (engram_kept_ == nullptr) return;
    std::uint32_t kept = 0;
    Check(hipMemcpy(&kept, engram_kept_, sizeof(kept), hipMemcpyDeviceToHost),
          "engram kept copy");
    if (kept == 0) return;
    Check(hipMemset(engram_kept_, 0, sizeof(kept)), "engram kept clear");
    const std::string dir =
        std::string(std::getenv("HOME") ? std::getenv("HOME") : ".") +
        "/gufo-ops/hy4/engram-" + std::to_string(std::time(nullptr)) + "-r" +
        std::to_string(rank_);
    std::filesystem::create_directories(dir);
    const auto write = [&](const std::string& file, const void* device,
                           std::size_t bytes) {
      std::vector<std::uint8_t> data(bytes);
      Check(hipMemcpy(data.data(), device, bytes, hipMemcpyDeviceToHost),
            "engram dump copy");
      FILE* f = std::fopen((dir + "/" + file).c_str(), "wb");
      if (f == nullptr) throw std::runtime_error("cannot open " + file);
      std::fwrite(data.data(), 1, bytes, f);
      std::fclose(f);
    };
    const std::size_t width =
        static_cast<std::size_t>(config_.hidden_size) * (config_.hc_mult + 1);
    const std::size_t total = static_cast<std::size_t>(T) * width;
    const std::size_t chunks = (total + engram_chunk_floats_ - 1) / engram_chunk_floats_;
    for (std::size_t chunk = 0; chunk < chunks; ++chunk) {
      const std::size_t at = chunk * engram_chunk_floats_;
      const std::size_t floats =
          std::min<std::size_t>(engram_chunk_floats_, total - at);
      write("peer-" + std::to_string(chunk) + ".f16", engram_peer_ + at, floats * 2);
      write("post-" + std::to_string(chunk) + ".f32", engram_post_ + at, floats * 4);
    }
    write("final.f32", engram_final_, total * sizeof(float));
    write("state.f32", engram_state_,
          static_cast<std::size_t>(T) * config_.hc_mult * config_.hidden_size * sizeof(float));
    write("rows.f32", engram_rows_kept_,
          static_cast<std::size_t>(T) * config_.engram_columns * config_.engram_head_dim * sizeof(float));
    FILE* f = std::fopen((dir + "/info.txt").c_str(), "w");
    if (f == nullptr) throw std::runtime_error("cannot open engram info");
    std::fprintf(f, "T %u\nlayer %u\nstart %zu\nhidden %u\nhc %u\nengram_columns %u\nengram_head_dim %u\nchunk_floats %zu\nchunks %zu\n",
                 T, kept - 1, current_->tokens.size(), config_.hidden_size, config_.hc_mult,
                 config_.engram_columns, config_.engram_head_dim, engram_chunk_floats_, chunks);
    std::fclose(f);
    std::fprintf(stderr, "[engram] kept layer %u, %u tokens, to %s\n", kept - 1, T, dir.c_str());
  }

int Hy4Engine::Impl::ArSwitch(const char* path, int fallback) {
    std::FILE* f = std::fopen(path, "r");
    if (f == nullptr) return fallback;
    int value = 0;
    const bool read = std::fscanf(f, "%d", &value) == 1;
    std::fclose(f);
    return read ? value : fallback;
  }

void Hy4Engine::Impl::ResetArProbes() {
    Check(hipMemset(ar_diag_, 0xff, kArProbeSlots * sizeof(std::uint32_t)),
          "ar probes arm");
    // The three flags and the magnitude slot start at zero.
    for (const std::uint32_t slot : {0u, 3u, 6u, 9u}) {
      Check(hipMemset(ar_diag_ + slot, 0, sizeof(std::uint32_t)),
            "ar probes clear");
    }
  }

void Hy4Engine::Impl::ResetGateCounters() {
    Check(hipMemset(ar_gate_counters_, 0, kGateWords * sizeof(std::uint32_t)),
          "ar gate counters clear");
    // The lowest failing note starts out above every note.
    const std::uint32_t never = 0xffffffffu;
    Check(hipMemcpy(ar_gate_counters_ + 3, &never, sizeof(never),
                    hipMemcpyHostToDevice),
          "ar gate counters arm");
  }

void Hy4Engine::Impl::ReportGate(const char* where) {
    if (ar_gate_counters_ == nullptr) return;
    std::uint32_t counts[kGateWords] = {};
    Check(hipMemcpy(counts, ar_gate_counters_, sizeof(counts),
                    hipMemcpyDeviceToHost),
          "ar gate counters copy");
    if (counts[0] != 0 || counts[2] != 0) {
      std::fprintf(stderr,
                   "[gate] %s retried=%u max_tries=%u failed=%u"
                   " first(note %u block %u expected %08x found %08x)\n",
                   where, counts[0], counts[1], counts[2], counts[3],
                   counts[4], counts[5], counts[6]);
    }
    ResetGateCounters();
  }

void Hy4Engine::Impl::ReportArProbes(const char* where) {
    if (ar_diag_ == nullptr) return;
    std::uint32_t slots[kArProbeSlots] = {};
    Check(hipMemcpy(slots, ar_diag_, sizeof(slots), hipMemcpyDeviceToHost),
          "ar probes copy");
    if (slots[0] != 0 || slots[3] != 0 || slots[6] != 0 ||
        std::strncmp(where, "prefill", 7) == 0) {
      // The magnitude slot is a float kept as its bits.
      float maxabs = 0.0f;
      Check(hipMemcpy(&maxabs, ar_maxabs_, sizeof(maxabs),
                      hipMemcpyDeviceToHost),
            "ar probes magnitude");
      std::fprintf(stderr,
                   "[nan] %s all-reduce peer=%u(note %u elt %u) local=%u"
                   "(note %u elt %u) sum=%u(note %u elt %u) local_maxabs=%g\n",
                   where, slots[0], slots[1], slots[2], slots[3], slots[4],
                   slots[5], slots[6], slots[7], slots[8], maxabs);
    }
    ResetArProbes();
  }

void Hy4Engine::Impl::ExchangeStage(Exchange& exchange) {
    exchange.half = UseArF16(exchange.site, exchange.count);
    const std::size_t bytes =
        static_cast<std::size_t>(exchange.count) *
        (exchange.half ? sizeof(__half) : sizeof(float));
    std::string error;
    if (!exchange.comm->QueuePartial(bytes, &exchange.queued, &error)) {
      throw std::runtime_error("TP2 all-reduce queue failed: " + error);
    }
    if (NoStep13() || NoStep13Ar()) {
      Check(hipMemsetAsync(exchange.queued.arrivals, 0, sizeof(std::uint32_t),
                           nullptr),
            "tp all-reduce arrivals reset");
    }
    if (exchange.pre_noop) CheckKernel(hy4_noop(), "tp all-reduce pre noop");
    if (exchange.pre_us != 0) {
      CheckKernel(hy4_spin_us(exchange.pre_us), "tp all-reduce pre pause");
    }
    if (exchange.probe_before) {
      CheckKernel(hy4_check_finite_note(exchange.data, exchange.count, 0,
                                        ar_diag_ + 3, exchange.note,
                                        ar_maxabs_),
                  "tp all-reduce local probe");
    }
    if (exchange.half) {
      CheckKernel(hy4_stage_partial_f16(exchange.data, exchange.queued.send,
                                        exchange.count,
                                        SumsOf(exchange.queued.send, bytes),
                                        exchange.queued.arrivals,
                                        exchange.queued.ready,
                                        exchange.queued.value),
                  "tp all-reduce stage f16");
    } else {
      CheckKernel(hy4_stage_partial(exchange.data, exchange.queued.send,
                                    exchange.count,
                                    SumsOf(exchange.queued.send, bytes),
                                    exchange.queued.arrivals,
                                    exchange.queued.ready, exchange.queued.value),
                  "tp all-reduce stage");
    }
  }

void Hy4Engine::Impl::ExchangeFinish(const Exchange& exchange) {
    CheckKernel(hy4_wait_value(exchange.queued.arrived, exchange.queued.value,
                               exchange.queued.wait_ticks,
                               exchange.queued.timed_out),
                "tp all-reduce wait");
    if (exchange.settle_us != 0) {
      CheckKernel(hy4_spin_us(exchange.settle_us), "tp all-reduce settle");
    }
    if (exchange.recheck) {
      const std::uint32_t payload = static_cast<std::uint32_t>(
          exchange.count * (exchange.half ? sizeof(__half) : sizeof(float)));
      CheckKernel(hy4_recheck(exchange.data, exchange.count,
                              exchange.half ? 1 : 0,
                              SumsOf(exchange.queued.send, payload),
                              exchange.queued.value, exchange.note,
                              ar_recheck_counters_),
                  "tp all-reduce recheck");
    }
    if (exchange.gate) {
      const std::uint32_t payload = static_cast<std::uint32_t>(
          exchange.count * (exchange.half ? sizeof(__half) : sizeof(float)));
      CheckKernel(hy4_gate(exchange.queued.peer, payload,
                           exchange.queued.value, ar_gate_tries_,
                           exchange.note, ar_gate_counters_),
                  "tp all-reduce gate");
    }
    if (exchange.half) {
      CheckKernel(hy4_add_rows_f16_peer(exchange.data, exchange.queued.peer,
                                        exchange.count),
                  "tp all-reduce add f16");
    } else {
      CheckKernel(hy4_add_rows(exchange.data, exchange.queued.peer,
                               exchange.count),
                  "tp all-reduce add");
    }
    if (exchange.engram_chunk >= 0) EngramDumpChunk(exchange);
    if (exchange.probe_after) {
      CheckKernel(hy4_check_finite_note(exchange.queued.peer, exchange.count,
                                        exchange.half ? 1 : 0, ar_diag_,
                                        exchange.note, ar_maxabs_),
                  "tp all-reduce peer probe");
      CheckKernel(hy4_check_finite_note(exchange.data, exchange.count, 0,
                                        ar_diag_ + 6, exchange.note,
                                        ar_maxabs_),
                  "tp all-reduce sum probe");
    }
  }

void Hy4Engine::Impl::ExchangeChunk(float* data, std::uint32_t count,
                     std::int32_t engram_chunk, int site) {
    hipEvent_t profile[4] = {};
    ArmExchange(profile);
    // The peer partial of `count` floats, staged, waited for and added.
    Exchange exchange{.comm = comm_.get(),
                      .queued = {},
                      .data = data,
                      .count = count,
                      .half = false,
                      .note = ar_note_++,
                      .probe_before = ar_diag_ != nullptr && (ar_probe_mode_ & 1u) != 0,
                      .probe_after = ar_diag_ != nullptr && (ar_probe_mode_ & 2u) != 0,
                      .settle_us = ar_settle_us_,
                      .gate = ar_gate_on_ && ar_gate_counters_ != nullptr,
                      .pre_noop = ar_pre_noop_,
                      .pre_us = ar_pre_us_,
                      .recheck = ar_recheck_ && ar_recheck_counters_ != nullptr,
                      .engram_chunk = engram_chunk,
                      .site = site};
    ExchangeStage(exchange);
    if (profile[0] != nullptr) {
      Check(hipEventRecord(profile[1]), "tp all-reduce profile record");
      Check(hipEventRecord(profile[2]), "tp all-reduce profile record");
    }
    ExchangeFinish(exchange);
    CloseExchange(profile, site, count);
  }

void Hy4Engine::Impl::AllReduce(float* device, std::uint32_t count, int site,
                 std::int32_t engram_layer) {
    // HY4_AR_TRACE: one line per collective, numbered per rank. A poisoned
    // communicator reports the sizes; this reports which call diverged first.
    if (std::getenv("HY4_AR_TRACE") != nullptr) {
      static std::uint64_t trace_seq = 0;
      std::fprintf(stderr, "[ar] %llu kind=%d count=%u pos=%zu\n",
                   static_cast<unsigned long long>(trace_seq++), site, count,
                   current_ != nullptr ? current_->tokens.size() : 0);
    }
    if (!comm_ || comm_->world_size() <= 1) {
      ++ar_count_;
      return;
    }
    ArmArProfile();
    ArmArProbes();
    if (!ar_samples_.empty()) DrainArProfile();
    // Each chunk stays inside the receive window.
    const std::uint32_t chunk_floats = std::min(ArChunkFloats(), 24u << 20);
    std::int32_t chunk_index = 0;
    for (std::uint32_t offset = 0; offset < count; offset += chunk_floats) {
      const std::uint32_t chunk = std::min(chunk_floats, count - offset);
      ++ar_count_;
      const auto ar_start = std::chrono::steady_clock::now();
      const std::int32_t engram_chunk =
          engram_layer >= 0 && EngramDumpReady(chunk_floats) &&
                  static_cast<std::uint32_t>(chunk_index) < kEngramDumpChunks
              ? chunk_index
              : -1;
      ExchangeChunk(device + offset, chunk, engram_chunk, site);
      ++chunk_index;
      dbg_ar_ms_ += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - ar_start)
                       .count();
      ++dbg_ar_calls_;
    }
  }

bool Hy4Engine::Impl::AllReduceDeferAdd(float* device, std::uint32_t count, int site,
                         const void** peer_out, int* peer_mode_out) {
    *peer_out = nullptr;
    *peer_mode_out = 0;
    const std::uint32_t chunk_floats = std::min(ArChunkFloats(), 24u << 20);
    if (!comm_ || comm_->world_size() <= 1 || count == 0u ||
        count > chunk_floats || ar_diag_ != nullptr || ar_recheck_ ||
        std::getenv("HY4_AR_TRACE") != nullptr) {
      return false;
    }
    ArmArProfile();
    if (!ar_samples_.empty()) DrainArProfile();
    ++ar_count_;
    const auto ar_start = std::chrono::steady_clock::now();
    hipEvent_t profile[4] = {};
    ArmExchange(profile);
    Exchange exchange{.comm = comm_.get(),
                      .queued = {},
                      .data = device,
                      .count = count,
                      .half = false,
                      .note = ar_note_++,
                      .probe_before = false,
                      .probe_after = false,
                      .settle_us = ar_settle_us_,
                      .gate = ar_gate_on_ && ar_gate_counters_ != nullptr,
                      .pre_noop = ar_pre_noop_,
                      .pre_us = ar_pre_us_,
                      .recheck = false,
                      .engram_chunk = -1,
                      .site = site};
    ExchangeStage(exchange);
    if (profile[0] != nullptr) {
      Check(hipEventRecord(profile[1]), "tp all-reduce profile record");
      Check(hipEventRecord(profile[2]), "tp all-reduce profile record");
    }
    CheckKernel(hy4_wait_value(exchange.queued.arrived, exchange.queued.value,
                               exchange.queued.wait_ticks,
                               exchange.queued.timed_out),
                "tp all-reduce wait");
    if (exchange.settle_us != 0) {
      CheckKernel(hy4_spin_us(exchange.settle_us), "tp all-reduce settle");
    }
    if (exchange.gate) {
      const std::uint32_t payload = static_cast<std::uint32_t>(
          exchange.count * (exchange.half ? sizeof(__half) : sizeof(float)));
      CheckKernel(hy4_gate(exchange.queued.peer, payload,
                           exchange.queued.value, ar_gate_tries_,
                           exchange.note, ar_gate_counters_),
                  "tp all-reduce gate");
    }
    CloseExchange(profile, site, count);
    *peer_out = exchange.queued.peer;
    *peer_mode_out = exchange.half ? 1 : 2;
    dbg_ar_ms_ += std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - ar_start)
                      .count();
    ++dbg_ar_calls_;
    return true;
  }

bool Hy4Engine::Impl::CanUseHostAr(std::uint32_t count, int site) const {
    return comm_ && comm_->world_size() == 2 && Step43HostArEnabled() &&
           count > 0u && count <= 4096u && ar_diag_ == nullptr &&
           !ar_recheck_ && ar_samples_.empty() &&
           std::getenv("HY4_AR_TRACE") == nullptr && !UseArF16(site, count);
  }

bool Hy4Engine::Impl::TryAllReduceHost(float* host_ptr, std::uint32_t count, int site,
                        hipStream_t drain_stream) {
    if (!CanUseHostAr(count, site)) return false;
    const auto ar_start = std::chrono::steady_clock::now();
    std::string err;
    if (comm_->AllReduceHost(host_ptr, count, drain_stream, &err)) {
      ++ar_count_;
      ++ar_note_;
      ++dbg_ar_calls_;
      dbg_ar_ms_ += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - ar_start)
                        .count();
      return true;
    }
    if (!err.empty()) {
      throw std::runtime_error("TP2 host all-reduce failed: " + err);
    }
    return false;
  }

void Hy4Engine::Impl::AllReduceHostSpan(float* host_ptr, std::uint32_t count, int site,
                         float* fallback_dev_buf, const char* upload_label,
                         const char* download_label) {
    if (TryAllReduceHost(host_ptr, count, site, nullptr)) return;
    Check(hipMemcpyAsync(fallback_dev_buf, host_ptr, count * sizeof(float),
                         hipMemcpyHostToDevice, nullptr),
          upload_label);
    AllReduce(fallback_dev_buf, count, site);
    Check(hipMemcpy(host_ptr, fallback_dev_buf, count * sizeof(float),
                    hipMemcpyDeviceToHost),
          download_label);
  }

void Hy4Engine::Impl::AllReduceDeviceToPinnedHost(float* dev_buf, float* pinned_host,
                                   std::uint32_t count, int site,
                                   hipStream_t prod_stream,
                                   const char* download_label) {
    if (Step43HostArSlotsEnabled() && CanUseHostAr(count, site)) {
      Check(hipMemcpyAsync(pinned_host, dev_buf, count * sizeof(float),
                           hipMemcpyDeviceToHost, prod_stream),
            download_label);
      Check(hipStreamSynchronize(prod_stream), download_label);
      if (TryAllReduceHost(pinned_host, count, site, nullptr)) return;
    }
    AllReduce(dev_buf, count, site);
    Check(hipMemcpy(pinned_host, dev_buf, count * sizeof(float),
                    hipMemcpyDeviceToHost),
          download_label);
  }

void Hy4Engine::Impl::StartOverlappedAllReduce(float* device, std::uint32_t count,
                                Communicator::QueuedPartial* queued) {
    if (std::getenv("HY4_AR_TRACE") != nullptr) {
      static std::uint64_t trace_seq = 0;
      std::fprintf(stderr, "[arq] %llu count=%u pos=%zu\n",
                   static_cast<unsigned long long>(trace_seq++), count,
                   current_ != nullptr ? current_->tokens.size() : 0);
    }
    ++ar_count_;
    if (!comm_ || comm_->world_size() <= 1) return;
    std::string error;
    if (!comm_->QueuePartial(static_cast<std::size_t>(count) * sizeof(float),
                             queued, &error)) {
      throw std::runtime_error("TP2 all-reduce queue failed: " + error);
    }
    StageQueued(*queued, device, count);
  }

void Hy4Engine::Impl::FinishOverlappedAllReduce(float* device, std::uint32_t count,
                                 const Communicator::QueuedPartial& queued) {
    if (!comm_ || comm_->world_size() <= 1) return;
    FinishQueued(queued, device, count);
  }

void Hy4Engine::Impl::Prefill(State& state, std::span<const int> tokens, bool want_logits,
               std::span<const std::uint32_t> capture_boundaries) {
    current_ = &state;
    PrefillChunk(tokens, want_logits, nullptr, false, 0, nullptr, false, false,
                 capture_boundaries);
  }

void Hy4Engine::Impl::SetCaptureBoundary(State& state, std::size_t index) {
    state.capture_boundary_index = index;
  }

void Hy4Engine::Impl::ClearCaptureBoundary(State& state) noexcept {
    state.capture_boundary_index.reset();
    state.in_pass_positions.clear();
    state.in_pass_privates.clear();
  }

void Hy4Engine::Impl::PrefillBatch(std::span<State*> states, std::span<const int> tokens,
                    std::vector<std::int32_t>* argmax,
                    std::span<const std::uint32_t> positions) {
    if (states.size() != tokens.size() || states.empty() ||
        states.size() > kMaxBatchSessions) {
      throw std::runtime_error(
          "batch prefill needs one state per token (at most " +
          std::to_string(kMaxBatchSessions) + ")");
    }
    // The batched decode plan: one row per state, and the plan's sampling and
    // speculative rows want full logits.
    std::vector<std::uint32_t> identity(states.size());
    std::vector<std::uint32_t> at;
    for (std::uint32_t i = 0; i < identity.size(); ++i) {
      identity[i] = i;
      at.push_back(positions.empty() ? static_cast<std::uint32_t>(
                                           states[i]->tokens.size())
                                     : positions[i]);
    }
    PrefillBatchRows(states, tokens, identity, at, argmax, true);
  }

void Hy4Engine::Impl::PrefillBatchRows(std::span<State*> states,
                        std::span<const int> tokens,
                        std::span<const std::uint32_t> state_indices,
                        std::span<const std::uint32_t> positions,
                        std::vector<std::int32_t>* argmax,
                        bool need_full_logits,
                        std::uint32_t argmax_first,
                        bool rank0_only_logits,
                        bool want_prefill_logits,
                        std::span<const std::uint32_t> capture_boundaries) {
    struct VerifyRowsGuard {
      std::vector<std::uint32_t>* rows;
      ~VerifyRowsGuard() {
        if (rows != nullptr) rows->clear();
      }
    } verify_rows_guard{&next_verify_logit_rows_};
    if (states.empty() || tokens.empty() ||
        state_indices.size() != tokens.size() ||
        positions.size() != tokens.size()) {
      throw std::runtime_error("invalid multi-row batch prefill");
    }
    std::vector<std::uint32_t> row_counts(states.size(), 0u);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      if (state_indices[i] >= states.size()) {
        throw std::runtime_error("multi-row batch state index out of range");
      }
      if (positions[i] < states[state_indices[i]]->tokens.size() ||
          positions[i] >= context_) {
        throw std::runtime_error("multi-row batch position out of range");
      }
      ++row_counts[state_indices[i]];
    }
    // Step 27: preserve every batched verify session's per-row DFly2 taps
    // (`row_counts[s]`, up to `kHy4DflyTapRows`) instead of clobbering
    // `dfly_tap_rows` to 1, which previously dropped the target-indexer sparse
    // cell list whenever a batched session at `pos >= 2048` accepted >= 1 draft
    // token. A mixed-pass prompt slice (`s == 0 && argmax_first > 0`) keeps
    // `dfly_tap_rows = 1` so only its final prompt row is tapped.
    const bool preserve_batch_taps = !NoStep27();
    for (std::size_t s = 0; s < states.size(); ++s) {
      State* state = states[s];
      state->dfly_batch_row = 0;
      state->dfly_tap_base = 0;
      const bool is_mixed_prefill = (s == 0 && argmax_first > 0u);
      state->dfly_tap_rows =
          (!preserve_batch_taps || is_mixed_prefill)
              ? 1u
              : std::max<std::uint32_t>(
                    1u, std::min<std::uint32_t>(row_counts[s], kHy4DflyTapRows));
      state->dfly_tap_row = 0;
    }
    if (Hy4FileExists("/tmp/hy4-mixed-debug")) {
      std::fprintf(stderr, "[mixed] prefill_batch_rows states=%zu rows=%zu\n",
                   states.size(), tokens.size());
      std::fflush(stderr);
    }
    batch_states_ = states;
    batch_token_state_.assign(state_indices.begin(), state_indices.end());
    batch_token_pos_.assign(positions.begin(), positions.end());
    current_ = states[0];
    try {
      PrefillChunk(tokens, false, argmax, need_full_logits, argmax_first,
                   nullptr, rank0_only_logits, want_prefill_logits,
                   capture_boundaries);
    } catch (...) {
      batch_states_ = {};
      batch_token_state_.clear();
      batch_token_pos_.clear();
      throw;
    }
    batch_states_ = {};
    batch_token_state_.clear();
    batch_token_pos_.clear();
  }

void Hy4Engine::Impl::PrefillBatchMulti(
      std::span<State*> states, std::span<const int> tokens,
      std::span<const std::uint32_t> state_indices,
      std::span<const std::uint32_t> positions,
      std::span<const std::uint32_t> finish_state_indices,
      std::span<const std::uint32_t> finish_last_rows,
      std::vector<std::vector<float>>* out_logits) {
    if (states.empty() || states.size() > kMaxBatchSessions || tokens.empty() ||
        state_indices.size() != tokens.size() ||
        positions.size() != tokens.size() ||
        finish_state_indices.size() != finish_last_rows.size()) {
      throw std::runtime_error("invalid multi-slice batch prefill");
    }
    if (out_logits == nullptr && !finish_state_indices.empty()) {
      throw std::runtime_error("multi-slice batch prefill needs logits out");
    }
    // The drafter taps one row per state, exactly as PrefillBatchRows sets
    // them: the pass stores the state's last hidden row under that state's tap
    // buffer (`dfly_batch_row` is written only for parity; nothing reads it).
    for (auto* state : states) {
      state->dfly_batch_row = 0;
      state->dfly_tap_base = 0;
      state->dfly_tap_rows = 1;
      state->dfly_tap_row = 0;
    }
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      if (state_indices[i] >= states.size()) {
        throw std::runtime_error("multi-slice batch state index out of range");
      }
      if (positions[i] < states[state_indices[i]]->tokens.size() ||
          positions[i] >= context_) {
        throw std::runtime_error("multi-slice batch position out of range");
      }
    }
    for (std::size_t k = 0; k < finish_state_indices.size(); ++k) {
      if (finish_state_indices[k] >= states.size()) {
        throw std::runtime_error("multi-slice finish state out of range");
      }
      if (finish_last_rows[k] >= tokens.size()) {
        throw std::runtime_error("multi-slice finish row out of range");
      }
    }
    batch_states_ = states;
    batch_token_state_.assign(state_indices.begin(), state_indices.end());
    batch_token_pos_.assign(positions.begin(), positions.end());
    current_ = states[0];
    try {
      PrefillChunk(tokens, false, nullptr, false, 0, nullptr, false, false);
      // The pass rows are still in `b_hc_state_`: run the head over each
      // finished slice's last row while every launch of the pass is queued, so
      // no prefill work is redone. On TP2 every rank runs the same number of
      // heads in the same order (the runner declines asymmetric batches), so
      // the head's all-reduces stay in lockstep.
      if (out_logits != nullptr) {
        out_logits->assign(finish_state_indices.size(), {});
        const std::uint32_t hc = config_.hc_mult;
        const std::uint32_t hidden = config_.hidden_size;
        const std::size_t finish_count = finish_state_indices.size();
        if (finish_count >= 2u) {
          EnsureVerifyScratch();
          OutputHeadBatch(finish_last_rows, verify_logits_, verify_rows_);
          for (std::size_t k = 0; k < finish_count; ++k) {
            State& st = *states[finish_state_indices[k]];
            current_ = &st;
            if (st.spec_h != nullptr && SpeculationEnabled()) {
              Check(hipMemcpyAsync(
                        st.spec_h,
                        verify_rows_ + k * static_cast<std::size_t>(hidden),
                        static_cast<std::size_t>(hidden) * sizeof(float),
                        hipMemcpyDeviceToDevice, nullptr),
                    "multi-slice batch spec h store");
              st.spec_valid = true;
            }
            std::vector<float>& row = (*out_logits)[k];
            row.resize(config_.vocab_size);
            CopyVerifyLogitsToHost(row.data(), k, 1u);
            SetStateLogits(st, row);
          }
          Check(hipStreamSynchronize(nullptr), "multi-slice batch sync");
        } else {
          for (std::size_t k = 0; k < finish_count; ++k) {
            State& st = *states[finish_state_indices[k]];
            current_ = &st;
            OutputHead(b_hc_state_ +
                       static_cast<std::size_t>(finish_last_rows[k]) * hc *
                           hidden);
            RememberSpecH();
            std::vector<float>& row = (*out_logits)[k];
            row.resize(config_.vocab_size);
            Check(hipMemcpy(row.data(), logits_, row.size() * sizeof(float),
                            hipMemcpyDeviceToHost),
                  "multi-slice prefill logits copy");
            SetStateLogits(st, row);
          }
        }
      }
    } catch (...) {
      batch_states_ = {};
      batch_token_state_.clear();
      batch_token_pos_.clear();
      throw;
    }
    batch_states_ = {};
    batch_token_state_.clear();
    batch_token_pos_.clear();
  }

void Hy4Engine::Impl::SaveBatchSpecRow(State& state, std::uint32_t row) {
    if (row >= kMaxBatchVerifyRows) {
      throw std::runtime_error("batched verify row out of range");
    }
    Check(hipMemcpyAsync(
              state.spec_h,
              verify_rows_ + static_cast<std::size_t>(row) *
                                 config_.hidden_size,
              static_cast<std::size_t>(config_.hidden_size) * sizeof(float),
              hipMemcpyDeviceToDevice, nullptr),
          "batch spec h store");
    state.spec_valid = true;
  }

std::size_t Hy4Engine::Impl::StateTokenCount(const State& state) const {
    return state.tokens.size();
  }

bool Hy4Engine::Impl::HasSpecHidden(const State& state) const {
    return state.spec_h != nullptr && state.spec_valid;
  }

void Hy4Engine::Impl::PrepareBatchSpecState(State& state, std::uint32_t rows) {
    state.dfly_tap_base = 0;
    state.dfly_tap_rows = rows;
    state.dfly_tap_row = 0;
  }

void Hy4Engine::Impl::CommitBatchSpecState(State& state, std::size_t keep,
                            std::uint32_t accepted,
                            bool allow_corpus) {
    // Step 26 Track 2: the batched verify appended `1 + accepted` committed
    // rows (plus rejected drafts) from `base = keep - (1 + accepted)`. Stage
    // that accepted slice on Rank 0 before the truncation: BufferCorpusTokens
    // keeps it contiguous with this state's earlier commits and only lets it
    // reach shared_corpus_ once the stage spans >= 32 tokens, so a batched
    // 2..12-session pass never fences a 2-5 token commit into its own run.
    {
      const std::size_t rows = static_cast<std::size_t>(accepted) + 1u;
      const std::size_t base = keep > rows ? keep - rows : 0u;
      if (base < keep && keep <= state.tokens.size()) {
        const std::span<const std::int32_t> fed(
            state.tokens.data() + base, keep - base);
        if (allow_corpus || !Step42DualBranchPldEnabled()) {
          BufferCorpusTokens(state, base, fed);
        }
      }
    }
    if (state.tokens.size() > keep) state.tokens.resize(keep);
    if (accepted < state.dfly_tap_rows) {
      state.dfly_tap_row = accepted;
    } else {
      state.dfly_tap_rows = 0;
    }
    const std::uint32_t kpool =
        std::max<std::uint32_t>(1, config_.indexer_kpool);
    for (auto& ix : state.indexers) {
      ix.pool_count = static_cast<std::uint32_t>(keep / kpool);
      ix.pool_f16_synced = std::min(ix.pool_f16_synced, ix.pool_count);
    }
  }

void Hy4Engine::Impl::CopyBatchLogits(std::size_t tokens, std::span<float> out) const {
    if (tokens == 0 || out.size() < tokens * config_.vocab_size ||
        verify_logits_ == nullptr) {
      throw std::runtime_error("no batch logits to copy");
    }
    CopyVerifyLogitsToHost(out.data(), 0u, tokens);
  }

void Hy4Engine::Impl::CopyBatchLogitsRange(std::size_t row_offset, std::size_t rows,
                            std::span<float> out) const {
    if (rows == 0 || row_offset + rows > kMaxBatchVerifyRows ||
        out.size() < rows * config_.vocab_size || verify_logits_ == nullptr) {
      throw std::runtime_error("batch logits range out of bounds");
    }
    CopyVerifyLogitsToHost(out.data(), row_offset, rows);
  }

void Hy4Engine::Impl::SyncBatchVerifyDecisions(
      std::span<Hy4Engine::BatchVerifyDecision> decisions) {
    if (decisions.empty() || !comm_ || comm_->world_size() <= 1) return;
    const std::size_t words = decisions.size() * 3u;
    if (words > 2u * kMaxBatchVerifyRows) {
      throw std::runtime_error("batch verify sync size out of range");
    }
    if (batch_draft_ids_ == nullptr) {
      batch_draft_ids_ = NewDevice<float>(kMaxBatchSyncWords);
    }
    std::vector<float> pkt(words, 0.0F);
    if (rank_ == 0) {
      for (std::size_t i = 0; i < decisions.size(); ++i) {
        pkt[3u * i + 0u] = static_cast<float>(decisions[i].accepted);
        pkt[3u * i + 1u] = static_cast<float>(decisions[i].corrected);
        pkt[3u * i + 2u] = decisions[i].stopped ? 1.0F : 0.0F;
      }
    }
    AllReduceHostSpan(pkt.data(), static_cast<std::uint32_t>(words), kArSync,
                      batch_draft_ids_, "batch verify sync upload",
                      "batch verify sync download");
    if (rank_ != 0) {
      for (std::size_t i = 0; i < decisions.size(); ++i) {
        decisions[i].accepted =
            pkt[3u * i + 0u] >= 0.0F
                ? static_cast<std::uint32_t>(pkt[3u * i + 0u] + 0.5F)
                : 0u;
        decisions[i].corrected =
            pkt[3u * i + 1u] >= -0.5F
                ? static_cast<int>(pkt[3u * i + 1u] + 0.5F)
                : -1;
        decisions[i].stopped = pkt[3u * i + 2u] >= 0.5F;
      }
    }
  }

void Hy4Engine::Impl::SetNextVerifyLogitRows(std::span<const std::uint32_t> row_indices) {
    next_verify_logit_rows_.assign(row_indices.begin(), row_indices.end());
  }

void Hy4Engine::Impl::SyncBatchTrees(std::span<int> firsts,
                      std::span<Hy4Engine::DraftTree> trees) {
    if (firsts.empty() || !comm_ || comm_->world_size() <= 1) return;
    const std::size_t ns = firsts.size();
    if (ns > kMaxBatchTreeSessions || trees.size() != ns) {
      throw std::runtime_error("batch tree sync size out of range");
    }
    constexpr std::size_t kPerSessWords = 2u + 2u * kMaxTreeNodes;
    const std::size_t words = ns * kPerSessWords;
    static_assert(kMaxBatchTreeSessions * kPerSessWords <= kMaxBatchSyncWords);
    if (batch_draft_ids_ == nullptr) {
      batch_draft_ids_ = NewDevice<float>(kMaxBatchSyncWords);
    }
    std::vector<float> pkt(words, 0.0F);
    if (rank_ == 0) {
      for (std::size_t s = 0; s < ns; ++s) {
        const auto& tr = trees[s];
        const std::uint32_t m = std::max<std::uint32_t>(
            1u, std::min<std::uint32_t>(
                    static_cast<std::uint32_t>(tr.tokens.size()),
                    kMaxTreeNodes));
        const std::size_t off = s * kPerSessWords;
        pkt[off + 0u] = static_cast<float>(m);
        pkt[off + 1u] = static_cast<float>(firsts[s]);
        for (std::uint32_t u = 1u; u < m; ++u) {
          pkt[off + 2u + (u - 1u)] = static_cast<float>(tr.tokens[u]);
          pkt[off + 2u + kMaxTreeNodes + (u - 1u)] =
              static_cast<float>(tr.parents[u]);
        }
      }
    }
    AllReduceHostSpan(pkt.data(), static_cast<std::uint32_t>(words), kArSync,
                      batch_draft_ids_, "batch tree sync upload",
                      "batch tree sync download");
    for (std::size_t s = 0; s < ns; ++s) {
      const std::size_t off = s * kPerSessWords;
      const std::uint32_t m = std::max<std::uint32_t>(
          1u, std::min<std::uint32_t>(
                  static_cast<std::uint32_t>(pkt[off + 0u] + 0.5F),
                  kMaxTreeNodes));
      firsts[s] =
          pkt[off + 1u] >= 0.0F ? static_cast<int>(pkt[off + 1u] + 0.5F) : 0;
      auto& tr = trees[s];
      tr.tokens.resize(m, 0);
      tr.parents.resize(m, -1);
      tr.tokens[0] = firsts[s];
      tr.parents[0] = -1;
      for (std::uint32_t u = 1u; u < m; ++u) {
        const float tf = pkt[off + 2u + (u - 1u)];
        const float pf = pkt[off + 2u + kMaxTreeNodes + (u - 1u)];
        tr.tokens[u] = tf >= 0.0F ? static_cast<int>(tf + 0.5F) : 0;
        const std::int32_t raw_p =
            pf >= 0.0F ? static_cast<std::int32_t>(pf + 0.5F) : 0;
        tr.parents[u] =
            (raw_p >= 0 && raw_p < static_cast<std::int32_t>(u)) ? raw_p : 0;
      }
      RebuildDraftTreeMeta(&tr);
    }
  }

void Hy4Engine::Impl::SyncBatchTreeDecisions(
      std::span<Hy4Engine::BatchTreeDecision> decisions) {
    if (decisions.empty() || !comm_ || comm_->world_size() <= 1) return;
    const std::size_t ns = decisions.size();
    if (ns > kMaxBatchTreeSessions) {
      throw std::runtime_error("batch tree decision sync size out of range");
    }
    constexpr std::size_t kWordsPerSess = 3u + kMaxTreeNodes;
    const std::size_t words = ns * kWordsPerSess;
    static_assert(kMaxBatchTreeSessions * kWordsPerSess <= kMaxBatchSyncWords);
    static_assert(sizeof(Hy4Engine::BatchTreeDecision::path_nodes) /
                      sizeof(Hy4Engine::BatchTreeDecision::path_nodes[0]) ==
                  kMaxTreeNodes);
    if (batch_draft_ids_ == nullptr) {
      batch_draft_ids_ = NewDevice<float>(kMaxBatchSyncWords);
    }
    std::vector<float> pkt(words, 0.0F);
    if (rank_ == 0) {
      for (std::size_t s = 0; s < ns; ++s) {
        const std::size_t off = s * kWordsPerSess;
        const std::uint32_t acc = std::min<std::uint32_t>(
            decisions[s].accepted, kMaxTreeNodes - 1u);
        pkt[off + 0u] = static_cast<float>(acc);
        pkt[off + 1u] = static_cast<float>(decisions[s].corrected);
        pkt[off + 2u] = decisions[s].stopped ? 1.0F : 0.0F;
        for (std::uint32_t d = 0u; d <= acc && d < kMaxTreeNodes; ++d) {
          pkt[off + 3u + d] = static_cast<float>(decisions[s].path_nodes[d]);
        }
      }
    }
    AllReduceHostSpan(pkt.data(), static_cast<std::uint32_t>(words), kArSync,
                      batch_draft_ids_, "batch tree decision upload",
                      "batch tree decision download");
    if (rank_ != 0) {
      for (std::size_t s = 0; s < ns; ++s) {
        const std::size_t off = s * kWordsPerSess;
        const std::uint32_t acc = std::min<std::uint32_t>(
            kMaxTreeNodes - 1u,
            pkt[off + 0u] >= 0.0F
                ? static_cast<std::uint32_t>(pkt[off + 0u] + 0.5F)
                : 0u);
        decisions[s].accepted = acc;
        decisions[s].corrected =
            pkt[off + 1u] >= -0.5F
                ? static_cast<int>(pkt[off + 1u] + 0.5F)
                : -1;
        decisions[s].stopped = pkt[off + 2u] >= 0.5F;
        for (std::uint32_t d = 0u; d < kMaxTreeNodes; ++d) {
          decisions[s].path_nodes[d] =
              (d <= acc && pkt[off + 3u + d] >= 0.0F)
                  ? static_cast<std::uint32_t>(pkt[off + 3u + d] + 0.5F)
                  : 0u;
        }
      }
    }
  }

void Hy4Engine::Impl::PrefillBatchTreeRows(std::span<State*> states,
                            std::span<const Hy4Engine::DraftTree> trees,
                            std::vector<std::int32_t>* argmax,
                            bool need_full_logits,
                            bool rank0_only_logits) {
    struct VerifyRowsGuard {
      std::vector<std::uint32_t>* rows;
      ~VerifyRowsGuard() {
        if (rows != nullptr) rows->clear();
      }
    } verify_rows_guard{&next_verify_logit_rows_};
    const std::size_t ns = states.size();
    if (ns == 0 || ns > kMaxBatchTreeSessions || trees.size() != ns) {
      throw std::runtime_error("invalid batch tree prefill session count");
    }
    EnsureBatchTreeScratch();
    std::vector<int> flat_tokens;
    std::vector<std::uint32_t> flat_states;
    std::vector<std::uint32_t> flat_cache_pos;
    std::vector<std::uint32_t> flat_rope_pos;
    std::vector<std::uint32_t> start_pos_vec(ns, 0u);
    std::vector<std::array<std::uint32_t, 3>> tree_runs;
    tree_runs.reserve(ns);
    const std::uint32_t kpool =
        std::max<std::uint32_t>(1u, config_.indexer_kpool);
    for (std::size_t s = 0; s < ns; ++s) {
      State* st = states[s];
      const auto& tr = trees[s];
      const std::uint32_t m = static_cast<std::uint32_t>(tr.tokens.size());
      if (st == nullptr || m == 0u ||
          m > kMaxTreeNodes || tr.parents.size() != m ||
          tr.depths.size() != m || tr.anc_packed.size() != m) {
        throw std::runtime_error("invalid batch tree session state");
      }
      const std::uint32_t base = static_cast<std::uint32_t>(st->tokens.size());
      if (st->HasVisionRope() &&
          !(base >= st->rope_prefix_len &&
            ((base / kpool) * kpool) >= st->rope_prefix_len)) {
        throw std::runtime_error("invalid batch tree session state");
      }
      if (base + m > context_) {
        throw std::runtime_error("batch tree position exceeds context");
      }
      start_pos_vec[s] = base;
      const std::uint32_t begin = static_cast<std::uint32_t>(flat_tokens.size());
      for (std::uint32_t u = 0u; u < m; ++u) {
        flat_tokens.push_back(tr.tokens[u]);
        flat_states.push_back(static_cast<std::uint32_t>(s));
        flat_cache_pos.push_back(base + u);
        flat_rope_pos.push_back(st->TextRopePos(base + tr.depths[u]));
      }
      tree_runs.push_back({begin, begin + m, static_cast<std::uint32_t>(s)});
      st->dfly_batch_row = 0;
      st->dfly_tap_base = 0;
      st->dfly_tap_rows = std::min<std::uint32_t>(m, kHy4DflyTapRows);
      st->dfly_tap_row = 0;
    }
    if (flat_tokens.empty() || flat_tokens.size() > kMaxBatchVerifyRows) {
      throw std::runtime_error("batch tree total rows out of range");
    }
    batch_states_ = states;
    batch_token_state_ = std::move(flat_states);
    batch_token_pos_ = std::move(flat_cache_pos);
    batch_trees_ = trees;
    batch_tree_rope_pos_ = std::move(flat_rope_pos);
    batch_tree_start_pos_ = std::move(start_pos_vec);
    batch_tree_runs_ = std::move(tree_runs);
    current_ = states[0];
    try {
      ScopedSpecVerifyFlag verify_guard(spec_verify_pass_);
      PrefillChunk(flat_tokens, false, argmax, need_full_logits, 0, nullptr,
                   rank0_only_logits, false);
    } catch (...) {
      batch_states_ = {};
      batch_token_state_.clear();
      batch_token_pos_.clear();
      batch_trees_ = {};
      batch_tree_rope_pos_.clear();
      batch_tree_start_pos_.clear();
      batch_tree_runs_.clear();
      throw;
    }
    batch_states_ = {};
    batch_token_state_.clear();
    batch_token_pos_.clear();
    batch_trees_ = {};
    batch_tree_rope_pos_.clear();
    batch_tree_start_pos_.clear();
    batch_tree_runs_.clear();
  }

void Hy4Engine::Impl::CommitBatchTreeState(std::uint32_t sidx, State& state,
                            const Hy4Engine::DraftTree& tree,
                            std::span<const std::uint32_t> path_nodes,
                            std::uint32_t row0, bool allow_corpus) {
    if (sidx >= kMaxBatchTreeSessions || path_nodes.empty() ||
        path_nodes.size() > kMaxTreeNodes) {
      throw std::runtime_error("invalid batch tree commit arguments");
    }
    const std::uint32_t m = static_cast<std::uint32_t>(tree.tokens.size());
    const std::uint32_t base = static_cast<std::uint32_t>(state.tokens.size());
    const std::uint32_t count_acc =
        static_cast<std::uint32_t>(path_nodes.size());
    const std::uint32_t u_acc = path_nodes.back();
    if (u_acc >= m) {
      throw std::runtime_error("batch tree commit node out of range");
    }
    std::array<std::int32_t, kMaxTreeNodes> node_to_depth{};
    node_to_depth.fill(-1);
    bool non_linear = false;
    for (std::uint32_t d = 0u; d < count_acc; ++d) {
      const std::uint32_t u = path_nodes[d];
      if (u >= m) {
        throw std::runtime_error("batch tree path node out of range");
      }
      node_to_depth[u] = static_cast<std::int32_t>(d);
      if (u != d) non_linear = true;
    }
    if (non_linear) {
      if (run_layers_ > 64u) {
        throw std::runtime_error("too many layers for batch tree kv compact");
      }
      Hy4TreeKvCompactMeta kv_meta{};
      Hy4TreeKvCompactMeta kv_meta_q8{};
      std::uint32_t n_f16 = 0u;
      std::uint32_t n_q8 = 0u;
      for (std::uint32_t il = 0u; il < run_layers_; ++il) {
        if (LayerUsesQ8Kv(il)) {
          kv_meta_q8.caches[n_q8] = state.kv_cache[il];
          kv_meta_q8.ring_cap[n_q8] = 0u;
          ++n_q8;
        } else {
          kv_meta.caches[n_f16] = state.kv_cache[il];
          kv_meta.ring_cap[n_f16] = layers_[il].is_swa ? SwaRows() : 0u;
          ++n_f16;
        }
      }
      for (std::uint32_t d = 0u; d < count_acc; ++d) {
        kv_meta.accepted_nodes[d] = path_nodes[d];
        kv_meta_q8.accepted_nodes[d] = path_nodes[d];
      }
      if (n_f16 > 0u) {
        CheckKernel(hy4_compact_tree_kv_f16(&kv_meta, n_f16, base, count_acc,
                                            config_.kv_row_width),
                    "batch tree kv compact");
      }
      if (n_q8 > 0u) {
        CheckKernel(hy4_compact_tree_kv_q8kv(&kv_meta_q8, n_q8, base,
                                             count_acc),
                    "batch tree kv compact q8");
      }
    }
    const std::uint32_t keep = base + count_acc;
    const std::uint32_t kpool =
        std::max<std::uint32_t>(1u, config_.indexer_kpool);
    if (tree_idx_layers_ > 0u && std::getenv("HY4_NO_INDEXER") == nullptr) {
      if (tree_idx_layers_ > 32u) {
        throw std::runtime_error("too many indexer layers for batch tree commit");
      }
      const std::uint32_t idx_w = config_.indexer_head_dim;
      const std::uint32_t old_pools = base / kpool;
      const std::uint32_t new_total_pools = keep / kpool;
      const std::uint32_t new_pools =
          new_total_pools > old_pools ? (new_total_pools - old_pools) : 0u;
      Hy4IdxTreeCommitMeta cmeta{};
      SetCommitRopeDelta(cmeta, state.rope_delta);
      for (std::uint32_t d = 0u; d < count_acc; ++d) {
        cmeta.accepted_nodes[d] = path_nodes[d];
      }
      std::uint32_t lay = 0u;
      for (std::uint32_t il = 0u; il < run_layers_; ++il) {
        if (!layers_[il].owns_indexer) continue;
        IndexerState& ix = state.indexers[il];
        const std::size_t tree_off =
            batch_tree_fused_idx_layout_
                ? (static_cast<std::size_t>(lay) * kMaxBatchVerifyRows + row0) *
                      idx_w
                : (static_cast<std::size_t>(sidx) * tree_idx_layers_ + lay) *
                      kMaxTreeNodes * idx_w;
        cmeta.src_iv[lay] = batch_tree_idx_iv_ + tree_off;
        cmeta.src_ig[lay] = batch_tree_idx_ig_ + tree_off;
        cmeta.ape[lay] = layers_[il].indexer_kpool_ape.as<float>();
        cmeta.norm_weight[lay] = layers_[il].indexer_kpool_norm.as<float>();
        cmeta.dst_iv[lay] = ix.iv;
        cmeta.dst_ig[lay] = ix.ig;
        cmeta.pool_out[lay] =
            ix.pool + static_cast<std::size_t>(old_pools) * idx_w;
        cmeta.pool_f16_out[lay] =
            ix.pool_f16 != nullptr
                ? ix.pool_f16 + static_cast<std::size_t>(old_pools) * idx_w
                : nullptr;
        cmeta.pool_norm_out[lay] =
            ix.pool_norm != nullptr ? ix.pool_norm + old_pools : nullptr;
        cmeta.theta_base[lay] = config_.RopeThetaFor(il);
        ++lay;
      }
      CheckKernel(hy4_indexer_commit_tree(&cmeta, lay, count_acc, base,
                                          old_pools * kpool, new_pools, kpool,
                                          idx_w, config_.rotary_dim,
                                          config_.rms_eps, IndexerRingRows()),
                  "batch tree indexer commit");
      for (std::uint32_t il = 0u; il < run_layers_; ++il) {
        if (!layers_[il].owns_indexer) continue;
        IndexerState& ix = state.indexers[il];
        ix.pool_count = new_total_pools;
        const bool f16_ok =
            std::min(ix.pool_f16_synced, old_pools) == old_pools &&
            ix.pool_f16 != nullptr && ix.pool_norm != nullptr && idx_w == 128u;
        ix.pool_f16_synced =
            f16_ok ? new_total_pools
                   : std::min(ix.pool_f16_synced, new_total_pools);
      }
    } else {
      const std::uint32_t new_total_pools = keep / kpool;
      for (auto& ix : state.indexers) {
        ix.pool_count = new_total_pools;
        ix.pool_f16_synced = std::min(ix.pool_f16_synced, ix.pool_count);
      }
    }
    state.tokens.resize(base);
    for (std::uint32_t d = 0u; d < count_acc; ++d) {
      state.tokens.push_back(tree.tokens[path_nodes[d]]);
    }
    if (state.tokens.size() > base) {
      const std::span<const std::int32_t> fed(state.tokens.data() + base,
                                              state.tokens.size() - base);
      if (allow_corpus || !Step42DualBranchPldEnabled()) {
        BufferCorpusTokens(state, base, fed);
      }
    }
    if (!state.dfly_taps.empty() && u_acc < state.dfly_tap_rows) {
      state.dfly_tap_row = u_acc;
      if (non_linear) {
        for (std::size_t slot = 0u; slot < state.dfly_taps.size(); ++slot) {
          if (state.dfly_tap_has_sel[slot * kHy4DflyTapRows + u_acc] != 0) {
            CheckKernel(hy4_remap_tree_cells(
                            state.dfly_taps[slot] +
                                static_cast<std::size_t>(u_acc) *
                                    state.dfly_tap_stride,
                            state.dfly_tap_stride, base, m,
                            node_to_depth.data()),
                        "batch tree tap remap");
          }
        }
      }
    } else {
      state.dfly_tap_rows = 0u;
    }
    SaveBatchSpecRow(state, row0 + u_acc);
  }

void Hy4Engine::Impl::CommitBatchTreeStates(
      std::span<const Hy4Engine::BatchTreeCommitItem> items) {
    const auto fall_back = [&]() {
      for (const auto& item : items) {
        if (item.state == nullptr || item.tree == nullptr ||
            item.path_nodes.empty()) {
          continue;
        }
        CommitBatchTreeState(item.sidx, *item.state, *item.tree,
                             item.path_nodes, item.row0, item.allow_corpus);
      }
    };
    if (!Step29FusedTreeEnabled() || items.size() < 2 ||
        items.size() > Hy4TreeKvCompactBatchMeta::kMaxSessions ||
        run_layers_ > Hy4TreeKvCompactBatchMeta::kMaxLayers ||
        tree_idx_layers_ > Hy4IdxTreeCommitBatchMeta::kMaxLayers ||
        use_q8_kv_) {
      fall_back();
      return;
    }
    const std::uint32_t ns = static_cast<std::uint32_t>(items.size());
    const std::uint32_t kpool =
        std::max<std::uint32_t>(1u, config_.indexer_kpool);
    const std::uint32_t idx_w = config_.indexer_head_dim;
    std::array<std::uint32_t, Hy4TreeKvCompactBatchMeta::kMaxSessions> base{};
    std::array<std::uint32_t, Hy4TreeKvCompactBatchMeta::kMaxSessions>
        count_acc{};
    std::array<std::uint32_t, Hy4TreeKvCompactBatchMeta::kMaxSessions> u_acc{};
    std::array<std::uint32_t, Hy4TreeKvCompactBatchMeta::kMaxSessions>
        old_pools{};
    std::array<std::uint32_t, Hy4TreeKvCompactBatchMeta::kMaxSessions>
        new_pools{};
    std::array<std::uint32_t, Hy4TreeKvCompactBatchMeta::kMaxSessions> keep{};
    std::array<std::uint32_t, Hy4TreeKvCompactBatchMeta::kMaxSessions> node_m{};
    std::array<bool, Hy4TreeKvCompactBatchMeta::kMaxSessions> non_linear{};
    std::array<std::array<std::int32_t, kMaxTreeNodes>,
               Hy4TreeKvCompactBatchMeta::kMaxSessions>
        node_to_depth{};
    bool any_non_linear = false;
    std::uint32_t max_count = 0u;
    std::uint32_t max_new_pools = 0u;
    for (std::uint32_t s = 0u; s < ns; ++s) {
      const auto& item = items[s];
      if (item.state == nullptr || item.tree == nullptr ||
          item.path_nodes.empty() || item.sidx >= kMaxBatchTreeSessions ||
          item.path_nodes.size() > kMaxTreeNodes) {
        fall_back();
        return;
      }
      const std::uint32_t m =
          static_cast<std::uint32_t>(item.tree->tokens.size());
      base[s] = static_cast<std::uint32_t>(item.state->tokens.size());
      count_acc[s] = static_cast<std::uint32_t>(item.path_nodes.size());
      u_acc[s] = item.path_nodes.back();
      if (u_acc[s] >= m) {
        fall_back();
        return;
      }
      node_m[s] = m;
      node_to_depth[s].fill(-1);
      bool linear = true;
      for (std::uint32_t d = 0u; d < count_acc[s]; ++d) {
        const std::uint32_t u = item.path_nodes[d];
        if (u >= m) {
          fall_back();
          return;
        }
        node_to_depth[s][u] = static_cast<std::int32_t>(d);
        if (u != d) linear = false;
      }
      non_linear[s] = !linear;
      any_non_linear = any_non_linear || non_linear[s];
      keep[s] = base[s] + count_acc[s];
      old_pools[s] = base[s] / kpool;
      const std::uint32_t new_total_pools = keep[s] / kpool;
      new_pools[s] = new_total_pools > old_pools[s]
                         ? (new_total_pools - old_pools[s])
                         : 0u;
      max_count = std::max(max_count, count_acc[s]);
      max_new_pools = std::max(max_new_pools, new_pools[s]);
    }
    // 1. ONE fused KV compact over every non-linear session's accepted path.
    if (any_non_linear) {
      Hy4TreeKvCompactBatchMeta kv_meta{};
      for (std::uint32_t il = 0u; il < run_layers_; ++il) {
        kv_meta.ring_cap[il] = layers_[il].is_swa ? SwaRows() : 0u;
      }
      for (std::uint32_t s = 0u; s < ns; ++s) {
        for (std::uint32_t il = 0u; il < run_layers_; ++il) {
          kv_meta.caches[s][il] = items[s].state->kv_cache[il];
        }
        kv_meta.start_pos[s] = base[s];
        kv_meta.count[s] = non_linear[s] ? count_acc[s] : 0u;
        for (std::uint32_t d = 0u; d < count_acc[s]; ++d) {
          kv_meta.accepted_nodes[s][d] = items[s].path_nodes[d];
        }
      }
      CheckKernel(hy4_compact_tree_kv_batch_f16(&kv_meta, ns, run_layers_,
                                                config_.kv_row_width),
                  "batch tree kv compact batch");
    }
    // 2. ONE fused indexer tree commit for the whole batch.
    if (tree_idx_layers_ > 0u && std::getenv("HY4_NO_INDEXER") == nullptr) {
      Hy4IdxTreeCommitBatchMeta cmeta{};
      std::uint32_t lay = 0u;
      for (std::uint32_t il = 0u; il < run_layers_; ++il) {
        if (!layers_[il].owns_indexer) continue;
        if (lay >= Hy4IdxTreeCommitBatchMeta::kMaxLayers) {
          fall_back();
          return;
        }
        cmeta.ape[lay] = layers_[il].indexer_kpool_ape.as<float>();
        cmeta.norm_weight[lay] = layers_[il].indexer_kpool_norm.as<float>();
        cmeta.theta_base[lay] = config_.RopeThetaFor(il);
        for (std::uint32_t s = 0u; s < ns; ++s) {
          State& st = *items[s].state;
          IndexerState& ix = st.indexers[il];
          if (batch_tree_fused_idx_layout_) {
            const std::size_t fused_off =
                (static_cast<std::size_t>(lay) * kMaxBatchVerifyRows +
                 items[s].row0) *
                idx_w;
            cmeta.src_iv[s][lay] = batch_tree_idx_iv_ + fused_off;
            cmeta.src_ig[s][lay] = batch_tree_idx_ig_ + fused_off;
          } else {
            const std::size_t tree_off =
                (static_cast<std::size_t>(items[s].sidx) * tree_idx_layers_ +
                 lay) *
                kMaxTreeNodes * idx_w;
            cmeta.src_iv[s][lay] = batch_tree_idx_iv_ + tree_off;
            cmeta.src_ig[s][lay] = batch_tree_idx_ig_ + tree_off;
          }
          cmeta.dst_iv[s][lay] = ix.iv;
          cmeta.dst_ig[s][lay] = ix.ig;
          cmeta.pool_out[s][lay] =
              ix.pool + static_cast<std::size_t>(old_pools[s]) * idx_w;
          cmeta.pool_f16_out[s][lay] =
              ix.pool_f16 != nullptr
                  ? static_cast<void*>(ix.pool_f16 +
                                       static_cast<std::size_t>(old_pools[s]) *
                                           idx_w)
                  : nullptr;
          cmeta.pool_norm_out[s][lay] =
              ix.pool_norm != nullptr ? ix.pool_norm + old_pools[s] : nullptr;
        }
        ++lay;
      }
      for (std::uint32_t s = 0u; s < ns; ++s) {
        SetCommitBatchRopeDelta(cmeta, s, items[s].state->rope_delta);
        cmeta.start_pos[s] = base[s];
        cmeta.first_group_start[s] = old_pools[s] * kpool;
        cmeta.count[s] = count_acc[s];
        cmeta.new_pools[s] = new_pools[s];
        for (std::uint32_t d = 0u; d < count_acc[s]; ++d) {
          cmeta.accepted_nodes[s][d] = items[s].path_nodes[d];
        }
      }
      CheckKernel(hy4_indexer_commit_tree_batch(
                      &cmeta, ns, lay, max_count, max_new_pools, kpool, idx_w,
                      config_.rotary_dim, config_.rms_eps, IndexerRingRows()),
                  "batch tree indexer commit batch");
      for (std::uint32_t s = 0u; s < ns; ++s) {
        State& st = *items[s].state;
        const std::uint32_t new_total_pools = keep[s] / kpool;
        for (std::uint32_t il = 0u; il < run_layers_; ++il) {
          if (!layers_[il].owns_indexer) continue;
          IndexerState& ix = st.indexers[il];
          ix.pool_count = new_total_pools;
          const bool f16_ok =
              std::min(ix.pool_f16_synced, old_pools[s]) == old_pools[s] &&
              ix.pool_f16 != nullptr && ix.pool_norm != nullptr &&
              idx_w == 128u;
          ix.pool_f16_synced =
              f16_ok ? new_total_pools
                     : std::min(ix.pool_f16_synced, new_total_pools);
        }
      }
    } else {
      for (std::uint32_t s = 0u; s < ns; ++s) {
        const std::uint32_t new_total_pools = keep[s] / kpool;
        for (auto& ix : items[s].state->indexers) {
          ix.pool_count = new_total_pools;
          ix.pool_f16_synced = std::min(ix.pool_f16_synced, ix.pool_count);
        }
      }
    }
    // 3. Per-session host bookkeeping, exactly as the per-session commit does.
    for (std::uint32_t s = 0u; s < ns; ++s) {
      State& state = *items[s].state;
      const auto& tree = *items[s].tree;
      const auto path_nodes = items[s].path_nodes;
      state.tokens.resize(base[s]);
      for (std::uint32_t d = 0u; d < count_acc[s]; ++d) {
        state.tokens.push_back(tree.tokens[path_nodes[d]]);
      }
      if (state.tokens.size() > base[s]) {
        const std::span<const std::int32_t> fed(state.tokens.data() + base[s],
                                                state.tokens.size() - base[s]);
        if (items[s].allow_corpus || !Step42DualBranchPldEnabled()) {
          BufferCorpusTokens(state, base[s], fed);
        }
      }
      if (!state.dfly_taps.empty() && u_acc[s] < state.dfly_tap_rows) {
        state.dfly_tap_row = u_acc[s];
        if (non_linear[s]) {
          for (std::size_t slot = 0u; slot < state.dfly_taps.size(); ++slot) {
            if (state.dfly_tap_has_sel[slot * kHy4DflyTapRows + u_acc[s]] !=
                0) {
              CheckKernel(hy4_remap_tree_cells(
                              state.dfly_taps[slot] +
                                  static_cast<std::size_t>(u_acc[s]) *
                                      state.dfly_tap_stride,
                              state.dfly_tap_stride, base[s], node_m[s],
                              node_to_depth[s].data()),
                          "batch tree tap remap");
            }
          }
        }
      } else {
        state.dfly_tap_rows = 0u;
      }
      SaveBatchSpecRow(state, items[s].row0 + u_acc[s]);
    }
  }

std::vector<float> Hy4Engine::Impl::Evaluate(State& state, int token, bool want_logits) {
    current_ = &state;
    state.restored_logits.clear();
    RefreshStep5bToggles();
    const bool eval_trace =
        std::getenv("HY4_DETAIL_TIMING") != nullptr;
    if (eval_trace) {
      if (eval_start_ == nullptr) {
        Check(hipEventCreate(&eval_start_), "eval start event");
        Check(hipEventCreate(&eval_end_), "eval end event");
      }
      Check(hipEventRecord(eval_start_), "eval start");
    }
    const auto eval_start = std::chrono::steady_clock::now();
    const bool eval_prof =
        std::getenv("HY4_EVAL_PROFILE") != nullptr ||
        Hy4FileExists("/tmp/hy4-eval-profile");
    if (eval_prof && eval_ev_.empty()) {
      eval_ev_.resize(static_cast<std::size_t>(run_layers_) * 4 + 2);
      for (auto& ev : eval_ev_) Check(hipEventCreate(&ev), "eval event");
    }
    dbg_ar_ms_ = 0.0;
    dbg_ar_calls_ = 0;
    dbg_attn_ms_ = 0.0;
    dbg_moe_ms_ = 0.0;
    if (current_->tokens.size() >= context_) {
      throw std::runtime_error("context is full");
    }
    const std::uint32_t pos = static_cast<std::uint32_t>(current_->tokens.size());
    if (current_->on_overwrite) current_->on_overwrite(pos, context_);
    const int trace_pos = LayerTraceTargetPos();
    const bool ltrace =
        trace_pos >= 0 && pos == static_cast<std::uint32_t>(trace_pos);
    EnsureState(*current_, pos + 1);
    const std::uint32_t hc = config_.hc_mult;
    const std::uint32_t hidden = config_.hidden_size;
    const bool hc_fused = HcFused();

    CheckKernel(hy4_embedding(token_embd_.data, TypeCode(token_embd_.type),
                              token, config_.vocab_size, hidden, hc,
                              hc_state_),
                "embedding");

    for (std::uint32_t il = 0; il < run_layers_; ++il) {
      const DeviceLayer& l = layers_[il];
      if (l.engram_index >= 0 && std::getenv("HY4_NO_ENGRAM") == nullptr) {
        AddEngram(l, il, token, pos);
        if (ltrace) {
          LogLayerTrace("ltrace-eng", "eval", pos, 1, il, hc_state_,
                        hc * hidden);
        }
      }

      const std::uint32_t cur_pos = pos;
      const std::uint32_t graph_pos = cur_pos;
      (void)graph_pos;

      // Attention hyper-connection pre-mix.
      if (hc_fused) {
        CheckKernel(hy4_hc_norm_mix(hc_state_, l.hc_attn_fn.as<float>(),
                                    hc_mixes_, 1, hc * hidden, 2 * hc,
                                    config_.rms_eps),
                    "hc attn norm mix");
      } else {
        CheckKernel(hy4_rms_norm(hc_state_, nullptr, flat_norm_, 1,
                                 hc * hidden, config_.rms_eps),
                    "hc attn norm");
        DenseMatvec(l.hc_attn_fn, flat_norm_, hc_mixes_, 2 * hc,
                    hc * hidden);
      }
      CheckKernel(hy4_hc_mix(hc_mixes_, l.hc_attn_scale.as<float>(),
                             l.hc_attn_base.as<float>(), hc,
                             config_.hc_magnitude, config_.hc_eps, hc_pre_,
                             hc_post_),
                  "hc attn mix");
      CheckKernel(hy4_hc_reduce(hc_state_, hc_pre_, hc, hidden, cur_),
                  "hc attn reduce");
      CheckKernel(hy4_rms_norm(cur_, l.attn_norm.as<float>(), norm_, 1, hidden,
                               config_.rms_eps),
                  "attn norm");
      if (eval_prof) Check(hipEventRecord(eval_ev_[il * 4]), "eval ev");
      const auto attn_start = std::chrono::steady_clock::now();
      Attention(l, il, pos);
      if (eval_prof) Check(hipEventRecord(eval_ev_[il * 4 + 1]), "eval ev");
      dbg_attn_ms_ += std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - attn_start)
                          .count();

      CheckKernel(hy4_hc_post(hc_state_, attn_out_, hc_post_, hc, hidden,
                              hc_next_),
                  "hc attn post");
      std::swap(hc_state_, hc_next_);
      if (ltrace) {
        LogLayerTrace("ltrace-attn", "eval", pos, 1, il, hc_state_,
                      hc * hidden);
      }
      if (const char* layer_env = std::getenv("HY4_DUMP_ATTN_LAYER")) {
        if (il == static_cast<std::uint32_t>(std::atoi(layer_env))) {
          if (const char* path = std::getenv("HY4_DUMP_ATTN_FILE")) {
            DumpState(*current_, path);
          }
        }
      }

      // FFN hyper-connection pre-mix.
      if (hc_fused) {
        CheckKernel(hy4_hc_norm_mix(hc_state_, l.hc_ffn_fn.as<float>(),
                                    hc_mixes_, 1, hc * hidden, 2 * hc,
                                    config_.rms_eps),
                    "hc ffn norm mix");
      } else {
        CheckKernel(hy4_rms_norm(hc_state_, nullptr, flat_norm_, 1,
                                 hc * hidden, config_.rms_eps),
                    "hc ffn norm");
        DenseMatvec(l.hc_ffn_fn, flat_norm_, hc_mixes_, 2 * hc, hc * hidden);
      }
      CheckKernel(hy4_hc_mix(hc_mixes_, l.hc_ffn_scale.as<float>(),
                             l.hc_ffn_base.as<float>(), hc,
                             config_.hc_magnitude, config_.hc_eps, hc_pre_,
                             hc_post_),
                  "hc ffn mix");
      CheckKernel(hy4_hc_reduce(hc_state_, hc_pre_, hc, hidden, cur_),
                  "hc ffn reduce");
      CheckKernel(hy4_rms_norm(cur_, l.ffn_norm.as<float>(), norm_, 1, hidden,
                               config_.rms_eps),
                  "ffn norm");

      if (eval_prof) Check(hipEventRecord(eval_ev_[il * 4 + 2]), "eval ev");
      const auto ffn_start = std::chrono::steady_clock::now();
      if (l.dense_ffn) {
        DenseFfn(l, il);
      } else {
        MoE(l, il);
      }
      if (eval_prof) Check(hipEventRecord(eval_ev_[il * 4 + 3]), "eval ev");
      dbg_moe_ms_ += std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - ffn_start)
                         .count();

      CheckKernel(hy4_rms_norm(ffn_out_, l.ffn_post_norm.as<float>(), norm_, 1,
                               hidden, config_.rms_eps),
                  "ffn post norm");
      CheckKernel(hy4_hc_post(hc_state_, norm_, hc_post_, hc, hidden,
                              hc_next_),
                  "hc ffn post");
      std::swap(hc_state_, hc_next_);
      if (ltrace) {
        LogLayerTrace("ltrace", "eval", pos, 1, il, hc_state_, hc * hidden);
      }
      if (std::getenv("HY4_DEBUG_LAYERS") != nullptr) {
        Check(hipDeviceSynchronize(), "layer debug sync");
        std::vector<float> state(hc * hidden);
        Check(hipMemcpy(state.data(), hc_state_,
                        state.size() * sizeof(float), hipMemcpyDeviceToHost),
              "layer debug copy");
        std::uint64_t h = 1469598103934665603ULL;
        for (float v : state) {
          std::uint32_t bits = 0;
          std::memcpy(&bits, &v, sizeof(bits));
          h = (h ^ bits) * 1099511628211ULL;
        }
        std::fprintf(stderr, "[layer] rank%u il=%u hash=%016llx first=%.6f\n",
                     rank_, il, static_cast<unsigned long long>(h), state[0]);
      }
    }

    // Same output head as prefill, including the TP2 vocab split. The
    // previous decode path duplicated the unsplit head here, so the split
    // only ever helped prefill.
    if (eval_prof) {
      Check(hipEventRecord(eval_ev_[static_cast<std::size_t>(run_layers_) * 4]),
            "eval ev head in");
    }
    OutputHead(hc_state_);
    RememberSpecH();
    if (want_logits) DumpLogits("eval");
    if (eval_prof) {
      Check(hipEventRecord(
                eval_ev_[static_cast<std::size_t>(run_layers_) * 4 + 1]),
            "eval ev head out");
      Check(hipDeviceSynchronize(), "eval profile sync");
      double attn = 0.0, moe = 0.0, head = 0.0;
      for (std::uint32_t i = 0; i < run_layers_; ++i) {
        float a = 0.0F, m = 0.0F;
        Check(hipEventElapsedTime(&a, eval_ev_[i * 4], eval_ev_[i * 4 + 1]),
              "eval ev elapsed");
        Check(hipEventElapsedTime(&m, eval_ev_[i * 4 + 2],
                                  eval_ev_[i * 4 + 3]),
              "eval ev elapsed");
        attn += a;
        moe += m;
      }
      float h = 0.0F;
      Check(hipEventElapsedTime(
                &h, eval_ev_[static_cast<std::size_t>(run_layers_) * 4],
                eval_ev_[static_cast<std::size_t>(run_layers_) * 4 + 1]),
            "eval ev elapsed");
      head = h;
      std::fprintf(stderr,
                   "[eval] gpu attn=%.1f moe=%.1f head=%.1f total=%.1f ms\n",
                   attn, moe, head, attn + moe + head);
    }
    if (std::getenv("HY4_LAYER_TIMING") != nullptr ||
        Hy4FileExists("/tmp/hy4-layer-timing")) {
      const double total = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - eval_start)
                               .count();
      std::fprintf(stderr,
                   "[hy4] decode token %.1f ms: attn %.1f moe %.1f ar %.1f "
                   "(%llu calls)\n",
                   total, dbg_attn_ms_, dbg_moe_ms_, dbg_ar_ms_,
                   static_cast<unsigned long long>(dbg_ar_calls_));
    }
    if (eval_trace) Check(hipEventRecord(eval_end_), "eval end");
    current_->tokens.push_back(token);
    return {};
  }

void Hy4Engine::Impl::DumpLogits(const char* tag) {
    const char* path = std::getenv("HY4_DUMP_LOGITS");
    if (path == nullptr) return;
    std::vector<float> host(config_.vocab_size);
    if (hipMemcpy(host.data(), logits_,
                  host.size() * sizeof(float), hipMemcpyDeviceToHost) !=
        hipSuccess) {
      return;
    }
    FILE* f = std::fopen(path, "ab");
    if (f == nullptr) return;
    std::fwrite(tag, 1, std::strlen(tag), f);
    std::fwrite("\n", 1, 1, f);
    std::fwrite(host.data(), sizeof(float), host.size(), f);
    std::fclose(f);
  }

void Hy4Engine::Impl::DumpInt(const std::string& path, const std::int32_t* ptr,
               std::size_t count) {
    Check(hipDeviceSynchronize(), "dump int sync");
    std::vector<std::int32_t> data(count);
    Check(hipMemcpy(data.data(), ptr, count * sizeof(std::int32_t),
                    hipMemcpyDeviceToHost),
          "dump int copy");
    FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) throw std::runtime_error("cannot open int dump");
    std::fwrite(data.data(), sizeof(std::int32_t), data.size(), f);
    std::fclose(f);
  }

void Hy4Engine::Impl::DumpRaw(const std::string& path, const void* ptr, std::size_t bytes) {
    Check(hipDeviceSynchronize(), "dump raw sync");
    std::vector<std::uint8_t> data(bytes);
    Check(hipMemcpy(data.data(), ptr, bytes, hipMemcpyDeviceToHost),
          "dump raw copy");
    FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) throw std::runtime_error("cannot open raw dump");
    std::fwrite(data.data(), 1, data.size(), f);
    std::fclose(f);
  }

void Hy4Engine::Impl::DumpBuffer(const std::string& path, const void* ptr,
                  std::size_t count) {
    Check(hipDeviceSynchronize(), "dump buffer sync");
    std::vector<float> data(count);
    Check(hipMemcpy(data.data(), ptr, count * sizeof(float),
                    hipMemcpyDeviceToHost),
          "dump buffer copy");
    FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) throw std::runtime_error("cannot open buffer dump");
    std::fwrite(data.data(), sizeof(float), data.size(), f);
    std::fclose(f);
  }

void Hy4Engine::Impl::DumpBadLayer(std::uint32_t bad, std::uint32_t T) {
    if (row_heads_ == nullptr || current_ == nullptr) return;
    const std::string dir =
        std::string(std::getenv("HOME") ? std::getenv("HOME") : ".") +
        "/gufo-ops/hy4/dump-" + std::to_string(std::time(nullptr)) + "-r" +
        std::to_string(rank_);
    std::filesystem::create_directories(dir);
    const std::size_t layers = run_layers_;
    const auto write = [&](const std::string& file, const void* device,
                           std::size_t bytes) {
      std::vector<std::uint8_t> data(bytes);
      Check(hipMemcpy(data.data(), device, bytes, hipMemcpyDeviceToHost),
            "dump copy");
      FILE* f = std::fopen((dir + "/" + file).c_str(), "wb");
      if (f == nullptr) throw std::runtime_error("cannot open " + file);
      std::fwrite(data.data(), 1, bytes, f);
      std::fclose(f);
    };
    const std::uint32_t hidden = config_.hidden_size;
    const std::uint32_t width = config_.kv_row_width;
    const std::uint32_t latent = config_.kv_lora_rank;
    write("norm.f32", row_norm_, layers * hidden * sizeof(float));
    write("out.f32", row_out_, layers * hidden * sizeof(float));
    write("q.f16", row_q_,
          layers * archive_heads_ * width * sizeof(std::uint16_t));
    write("heads.f32", row_heads_,
          layers * archive_heads_ * latent * sizeof(float));
    write("cells.i32", row_cells_,
          layers * archive_cells_ * sizeof(std::int32_t));
    // A sliding-window layer keeps fewer rows than a long prompt has tokens.
    const std::size_t rows = current_->tokens.size() + T;
    for (std::uint32_t il = 0; il < run_layers_; ++il) {
      const std::size_t kept = layers_[il].is_swa ? SwaRows() : context_;
      write("kv-" + std::to_string(il) + ".f16", current_->kv_cache[il],
            std::min(rows, kept) * KvRowBytes(il));
    }
    FILE* f = std::fopen((dir + "/info.txt").c_str(), "w");
    if (f == nullptr) throw std::runtime_error("cannot open info");
    std::fprintf(f, "T %u\nstart %zu\nbad %u\nlayers %zu\nhidden %u\n"
                    "kv_row_width %u\nkv_lora_rank %u\nkey_length_mla %u\n"
                    "rotary_dim %u\narchive_heads %u\narchive_cells %u\n"
                    "kpool %u\ntop_k %u\nselect_tail %d\nvalue_length_mla %u\n"
                    "swa_rows %u\n",
                 T, current_->tokens.size(), bad, layers, hidden, width, latent,
                 config_.key_length_mla, config_.rotary_dim, archive_heads_,
                 archive_cells_, config_.indexer_kpool, config_.indexer_top_k,
                 config_.indexer_select_tail ? 1 : 0,
                 config_.value_length_mla, SwaRows());
    for (std::uint32_t il = 0; il < run_layers_; ++il) {
      std::fprintf(f, "layer %u heads %u indexer %d pool_count %u\n", il,
                   layers_[il].heads, layers_[il].owns_indexer ? 1 : 0,
                   current_->indexers[il].pool_count);
    }
    std::fclose(f);
    std::fprintf(stderr, "[nan] dumped layer %u to %s\n", bad, dir.c_str());
  }

void Hy4Engine::Impl::DumpState(State& state, const std::string& path) {
    current_ = &state;
    Check(hipDeviceSynchronize(), "dump state sync");
    std::vector<float> data(config_.hc_mult * config_.hidden_size);
    Check(hipMemcpy(data.data(), hc_state_,
                    data.size() * sizeof(float), hipMemcpyDeviceToHost),
          "dump state copy");
    FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) throw std::runtime_error("cannot open state dump");
    std::fwrite(data.data(), sizeof(float), data.size(), f);
    std::fclose(f);
  }

void Hy4Engine::Impl::PrintFinalStats() {
    Check(hipDeviceSynchronize(), "final stats sync");
    std::vector<float> data(config_.hidden_size);
    Check(hipMemcpy(data.data(), final_norm_,
                    data.size() * sizeof(float), hipMemcpyDeviceToHost),
          "final stats copy");
    float lo = data[0], hi = data[0];
    double sum = 0.0, sq = 0.0;
    for (float v : data) {
      lo = std::min(lo, v);
      hi = std::max(hi, v);
      sum += v;
      sq += static_cast<double>(v) * v;
    }
    const double mean = sum / data.size();
    std::fprintf(stderr,
                 "[hy4] final hidden min=%.5f max=%.5f mean=%.5f rms=%.5f\n",
                 lo, hi, mean, std::sqrt(sq / data.size()));
  }

void Hy4Engine::Impl::DebugOutputPipeline() {
    std::vector<float> x(config_.hidden_size);
    std::vector<float> gamma(config_.hidden_size);
    Check(hipMemcpy(x.data(), final_, x.size() * sizeof(float),
                    hipMemcpyDeviceToHost),
          "debug final copy");
    Check(hipMemcpy(gamma.data(), output_norm_.data,
                    gamma.size() * sizeof(float), hipMemcpyDeviceToHost),
          "debug norm copy");
    double ss = 0.0;
    for (float v : x) ss += static_cast<double>(v) * v;
    const float inv = 1.0F / std::sqrt(ss / x.size() + config_.rms_eps);
    std::vector<float> norm(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) norm[i] = x[i] * inv * gamma[i];
    std::vector<float> got(config_.hidden_size);
    Check(hipMemcpy(got.data(), final_norm_, got.size() * sizeof(float),
                    hipMemcpyDeviceToHost),
          "debug normed copy");
    double diff = 0.0;
    for (std::size_t i = 0; i < norm.size(); ++i) {
      diff = std::max(diff, static_cast<double>(std::abs(norm[i] - got[i])));
    }
    std::fprintf(stderr, "[hy4] norm ref-check maxdiff=%.6g\n", diff);

    const std::size_t row_bytes =
        static_cast<std::size_t>(config_.hidden_size) * sizeof(std::uint16_t);
    std::vector<std::uint16_t> w5(row_bytes * 5 / sizeof(std::uint16_t));
    Check(hipMemcpy(w5.data(), output_.data, row_bytes * 5,
                    hipMemcpyDeviceToHost),
          "debug output copy");
    auto bf16 = [](std::uint16_t h) {
      const std::uint32_t u = static_cast<std::uint32_t>(h) << 16;
      float f = 0.0F;
      std::memcpy(&f, &u, sizeof(f));
      return f;
    };
    for (int r = 0; r < 5; ++r) {
      double dot = 0.0;
      for (std::uint32_t i = 0; i < config_.hidden_size; ++i) {
        dot += static_cast<double>(got[i]) *
               bf16(w5[r * config_.hidden_size + i]);
      }
      std::fprintf(stderr, "[hy4] output row %d cpu=%.6f\n", r, dot);
    }
  }

void Hy4Engine::Impl::CheckQueuedExchanges(const char* where) const {
    if (comm_ && comm_->world_size() > 1) {
      std::string error;
      if (!comm_->CheckQueued(&error)) {
        throw std::runtime_error(std::string("TP2 queued exchange failed (") +
                                 where + "): " + error);
      }
    }
  }

void Hy4Engine::Impl::WaitGateAndStitchTp2Vocab(const Communicator::QueuedPartial& q_head,
                                 const float* local_half,
                                 const std::uint32_t* out_sel_rows,
                                 float* out_logits, std::uint32_t rows,
                                 std::uint32_t local_rows,
                                 const char* wait_msg, const char* gate_msg,
                                 const char* stitch_msg) {
    CheckKernel(hy4_wait_value(q_head.arrived, q_head.value,
                               q_head.wait_ticks, q_head.timed_out),
                wait_msg);
    if (ar_gate_on_ && ar_gate_counters_ != nullptr) {
      const std::size_t bytes =
          static_cast<std::size_t>(rows) * local_rows * sizeof(float);
      CheckKernel(hy4_gate(q_head.peer, static_cast<std::uint32_t>(bytes),
                           q_head.value, ar_gate_tries_, ar_note_,
                           ar_gate_counters_),
                  gate_msg);
    }
    CheckKernel(hy4_stitch_tp2_vocab_f32(local_half, q_head.peer,
                                         out_sel_rows, out_logits, rows,
                                         local_rows, rank_, nullptr),
                stitch_msg);
  }

std::vector<float> Hy4Engine::Impl::LogitsHost() {
    Check(hipDeviceSynchronize(), "sync logits");
    CheckQueuedExchanges("logits host");
    std::vector<float> out(config_.vocab_size);
    Check(hipMemcpy(out.data(), logits_, out.size() * sizeof(float),
                    hipMemcpyDeviceToHost),
          "copy logits");
    return out;
  }

std::vector<float> Hy4Engine::Impl::LogitsHost(const State& state) {
    if (state.restored_logits.size() == config_.vocab_size) {
      return state.restored_logits;
    }
    return LogitsHost();
  }

void Hy4Engine::Impl::SetStateLogits(State& state, std::span<const float> values) {
    state.restored_logits.assign(values.begin(), values.end());
  }

void Hy4Engine::Impl::PushToken(int token) { current_->tokens.push_back(token); }

bool Hy4Engine::Impl::SpeculationEnabled() {
    const char* v = std::getenv("HY4_SPEC_K");
    int n = v != nullptr ? std::atoi(v) : 0;
    if (std::FILE* f = std::fopen("/tmp/hy4-spec-k", "r")) {
      int file_n = 0;
      if (std::fscanf(f, "%d", &file_n) == 1) n = file_n;
      std::fclose(f);
    }
    return n > 0;
  }

void Hy4Engine::Impl::DebugStream(const char* tag) {
    if (std::getenv("HY4_DRAIN_DEBUG") != nullptr) {
      const hipError_t q = hipStreamQuery(nullptr);
      std::fprintf(stderr, "[drain] %s: %s\n", tag, hipGetErrorString(q));
    }
  }

void Hy4Engine::Impl::RememberSpecH() {
    // With no draft width the saved hidden row is never consumed. Skipping
    // the async copy also keeps the per-token Drain from waiting on an
    // otherwise idle stream (about 16 ms on this TP2 setup).
    if (current_ == nullptr || current_->spec_h == nullptr ||
        !SpeculationEnabled()) {
      DebugStream("spec-skip");
      return;
    }
    Check(hipMemcpyAsync(current_->spec_h, final_norm_,
                         static_cast<std::size_t>(config_.hidden_size) *
                             sizeof(float),
                         hipMemcpyDeviceToDevice, nullptr),
          "spec h store");
    current_->spec_valid = true;
  }

void Hy4Engine::Impl::IngestStateContinuation(State& state, std::uint64_t base,
                               std::span<const std::int32_t> fed) {
    if (rank_ != 0u || !Step26CorpusEnabled() || fed.empty()) return;
    std::lock_guard<std::mutex> corpus_lock(shared_corpus_mu_);
    if (Step42SlotIsolationEnabled() &&
        !shared_corpus_.Continues(&state, base) && base > 0u &&
        base <= state.tokens.size()) {
      constexpr std::size_t kSeedTail = 24u;
      const std::size_t seed_begin =
          base > kSeedTail ? base - kSeedTail : 0u;
      std::vector<std::int32_t> seeded;
      seeded.reserve((base - seed_begin) + fed.size());
      for (std::size_t i = seed_begin; i < base; ++i) {
        seeded.push_back(NgramTokenAt(state, static_cast<std::uint32_t>(i)));
      }
      seeded.insert(seeded.end(), fed.begin(), fed.end());
      shared_corpus_.IngestContinuation(&state, seed_begin, seeded);
      return;
    }
    shared_corpus_.IngestContinuation(&state, base, fed);
  }

void Hy4Engine::Impl::FlushCorpusBuffer(State& state) {
    if (state.corpus_buf.empty()) return;
    IngestStateContinuation(state, state.corpus_buf_base, state.corpus_buf);
    state.corpus_buf.clear();
    state.corpus_buf_base = 0u;
  }

void Hy4Engine::Impl::BufferCorpusTokens(State& state, std::uint64_t base,
                          std::span<const std::int32_t> toks) {
    if (rank_ != 0u || !Step26CorpusEnabled() || toks.empty()) return;
    if (!state.corpus_buf.empty() &&
        state.corpus_buf_base + state.corpus_buf.size() != base) {
      FlushCorpusBuffer(state);
    }
    if (state.corpus_buf.empty()) state.corpus_buf_base = base;
    state.corpus_buf.insert(state.corpus_buf.end(), toks.begin(), toks.end());
    if (state.corpus_buf.size() >= 32u) {
      FlushCorpusBuffer(state);
    }
  }

void Hy4Engine::Impl::ResetNgramIndex(State& s) noexcept {
    if (!s.ngram_head.empty()) {
      std::fill(s.ngram_head.begin(), s.ngram_head.end(), -1);
    }
    s.ngram_prev.clear();
    s.ngram_indexed = 0u;
    s.ngram_crc_pos = 0u;
    s.tokens_crc_acc = 2166136261u;
    s.tokens_crc6 = 0u;
    s.ngram_last_tok = -1;
    ResetSpecPldState(s);
    s.sam.Reset();
    s.byte_pld.Reset();
  }

std::uint32_t Hy4Engine::Impl::Hash3Gram(std::int32_t t0, std::int32_t t1,
                                 std::int32_t t2) noexcept {
    std::uint32_t h = static_cast<std::uint32_t>(t0) * 2654435761u;
    h ^= static_cast<std::uint32_t>(t1) * 2246822519u;
    h = (h << 13) | (h >> 19);
    h = (h + static_cast<std::uint32_t>(t2)) * 3266489917u;
    return h ^ (h >> 16);
  }

std::int32_t Hy4Engine::Impl::NgramTokenAt(const State& s, std::uint32_t idx) noexcept {
    if (s.HasVisionRope() && idx < s.rope_prefix_len &&
        s.rope.ContainsImageToken(idx)) {
      return -1;
    }
    return s.tokens[idx];
  }

void Hy4Engine::Impl::SyncNgramIndex(State& s) {
    const std::uint32_t n = static_cast<std::uint32_t>(s.tokens.size());
    if (n < s.ngram_crc_pos || s.ngram_indexed > n ||
        (s.ngram_crc_pos > 0u &&
         NgramTokenAt(s, s.ngram_crc_pos - 1u) != s.ngram_last_tok)) {
      const bool keep_spec_state = !Step42SlotIsolationEnabled();
      const std::uint32_t keep_cd = s.pld_cooldown;
      const std::uint32_t keep_st = s.pld_streak;
      const std::uint32_t keep_fs = s.pld_fail_shift;
      const std::uint32_t keep_ema = s.spec_acc_ema_milli;
      ResetNgramIndex(s);
      if (keep_spec_state) {
        s.pld_cooldown = keep_cd;
        s.pld_streak = keep_st;
        s.pld_fail_shift = keep_fs;
        s.spec_acc_ema_milli = keep_ema;
      }
    }
    if (n == 0u) return;
    if (Step39SamEnabled() && (!s.sam.Empty() || Step39SamEagerEnabled())) {
      s.sam.Sync(n, [&](std::uint32_t idx) { return NgramTokenAt(s, idx); });
    }
    if (s.ngram_head.empty()) {
      s.ngram_head.assign(State::kNgramBuckets, -1);
    }
    if (s.ngram_prev.size() < n) {
      s.ngram_prev.resize(n, -1);
    }
    for (std::uint32_t p = s.ngram_crc_pos; p < n; ++p) {
      const std::int32_t tok = NgramTokenAt(s, p);
      s.tokens_crc_acc =
          (s.tokens_crc_acc * 16777619u) ^
          static_cast<std::uint32_t>(tok + 1);
    }
    if (s.ngram_crc_pos < n) {
      s.tokens_crc6 =
          ((s.tokens_crc_acc >> 26) ^ (s.tokens_crc_acc >> 20) ^
           (s.tokens_crc_acc >> 12) ^ s.tokens_crc_acc) &
          0x3Fu;
      s.ngram_crc_pos = n;
      s.ngram_last_tok = NgramTokenAt(s, n - 1u);
    }
    const std::uint32_t start_i = std::max<std::uint32_t>(2u, s.ngram_indexed);
    for (std::uint32_t i = start_i; i + 1u < n; ++i) {
      const std::int32_t t0 = NgramTokenAt(s, i - 2u);
      const std::int32_t t1 = NgramTokenAt(s, i - 1u);
      const std::int32_t t2 = NgramTokenAt(s, i);
      if (t0 < 0 || t1 < 0 || t2 < 0) {
        s.ngram_prev[i] = -1;
        continue;
      }
      const std::uint32_t b =
          Hash3Gram(t0, t1, t2) & (State::kNgramBuckets - 1u);
      s.ngram_prev[i] = s.ngram_head[b];
      s.ngram_head[b] = static_cast<std::int32_t>(i);
    }
    if (n >= 3u && s.ngram_indexed < n - 1u) {
      s.ngram_indexed = n - 1u;
    }
  }

void Hy4Engine::Impl::LookupPromptNgram(State& s, std::span<const int> tail,
                         std::uint32_t max_out,
                         std::vector<int>* out_cont,
                         std::uint32_t* out_match_len,
                         std::vector<int>* out_alt_cont,
                         bool* out_from_byte_pld,
                         bool* out_subtoken_healed) {
    out_cont->clear();
    *out_match_len = 0u;
    if (out_alt_cont != nullptr) out_alt_cont->clear();
    if (out_from_byte_pld != nullptr) *out_from_byte_pld = false;
    if (out_subtoken_healed != nullptr) *out_subtoken_healed = false;
    const std::size_t hist_n = s.tokens.size();
    const std::size_t V = hist_n + tail.size();
    if (max_out == 0u || tail.empty() || hist_n < 4u || V < 3u) return;
    SyncNgramIndex(s);
    if (s.ngram_head.empty()) return;
    const auto at = [&](std::size_t idx) -> std::int32_t {
      if (idx >= hist_n) return static_cast<std::int32_t>(tail[idx - hist_n]);
      if (s.HasVisionRope() && idx < s.rope_prefix_len &&
          s.rope.ContainsImageToken(static_cast<std::uint32_t>(idx))) {
        return -1;
      }
      return s.tokens[idx];
    };
    const std::uint32_t max_mlen = Step26PldEnabled() ? 24u : 8u;
    const bool sam_on = Step39SamEnabled();
    const bool eager_sam = sam_on && Step39SamEagerEnabled();
    SessionSam::Match sam_match{};
    bool have_sam = false;
    if (eager_sam) {
      s.sam.Sync(static_cast<std::uint32_t>(hist_n),
                 [&](std::uint32_t idx) { return NgramTokenAt(s, idx); });
      const auto at_u32 = [&](std::uint32_t idx) -> std::int32_t {
        return at(static_cast<std::size_t>(idx));
      };
      sam_match = s.sam.Lookup(static_cast<std::uint32_t>(hist_n), at_u32,
                               tail, max_out, max_mlen, 4u);
      have_sam = sam_match.match_len > 0u && !sam_match.cont.empty();
    }
    const bool need_gram =
        !eager_sam ||
        (hist_n > SessionSam::kWindowTokens && sam_match.match_len < 6u);
    std::uint32_t best_mlen = 0u;
    std::int32_t best_pos = -1;
    std::uint32_t alt_mlen = 0u;
    std::int32_t alt_pos = -1;
    std::uint32_t probes = 0u;
    if (need_gram) {
      const std::int32_t q0 = at(V - 3u);
      const std::int32_t q1 = at(V - 2u);
      const std::int32_t q2 = at(V - 1u);
      if (!(q0 < 0 || q1 < 0 || q2 < 0)) {
        const std::uint32_t b =
            Hash3Gram(q0, q1, q2) & (State::kNgramBuckets - 1u);
        for (std::int32_t pos = s.ngram_head[b];
             pos >= 2 && probes < 64u;
             pos = s.ngram_prev[static_cast<std::size_t>(pos)], ++probes) {
          const std::size_t upos = static_cast<std::size_t>(pos);
          if (upos + 1u >= hist_n) continue;
          if (at(upos) != q2 || at(upos - 1u) != q1 || at(upos - 2u) != q0) {
            continue;
          }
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
            const bool valid_max_alt =
                alt_pos >= 0 &&
                (!Step42DualBranchPldEnabled() || alt_mlen >= max_mlen);
            if (best_mlen == max_mlen &&
                (out_alt_cont == nullptr || valid_max_alt)) {
              break;
            }
          } else if (out_alt_cont != nullptr && mlen >= 4u &&
                     mlen > alt_mlen && best_pos >= 0 &&
                     at(upos + 1u) !=
                         at(static_cast<std::size_t>(best_pos) + 1u)) {
            alt_mlen = mlen;
            alt_pos = pos;
          }
        }
      }
    }
    if (sam_on && !eager_sam && probes >= 64u && best_mlen < 8u) {
      s.sam.Sync(static_cast<std::uint32_t>(hist_n),
                 [&](std::uint32_t idx) { return NgramTokenAt(s, idx); });
      const auto at_u32 = [&](std::uint32_t idx) -> std::int32_t {
        return at(static_cast<std::size_t>(idx));
      };
      sam_match = s.sam.Lookup(static_cast<std::uint32_t>(hist_n), at_u32,
                               tail, max_out, max_mlen, 4u);
      have_sam = sam_match.match_len > 0u && !sam_match.cont.empty();
    }
    std::vector<int> sam_cont;
    std::vector<int> sam_alt_cont;
    bool use_sam = false;
    if (have_sam &&
        (best_pos < 0 || sam_match.match_len > best_mlen ||
         (eager_sam && sam_match.match_len >= best_mlen))) {
      use_sam = true;
      best_mlen = sam_match.match_len;
      sam_cont.reserve(sam_match.cont.size());
      for (std::int32_t t : sam_match.cont) {
        sam_cont.push_back(static_cast<int>(t));
      }
      if (sam_match.has_alt && !sam_match.alt_cont.empty()) {
        sam_alt_cont.reserve(sam_match.alt_cont.size());
        for (std::int32_t t : sam_match.alt_cont) {
          sam_alt_cont.push_back(static_cast<int>(t));
        }
      }
    }
    const bool have_local = use_sam || best_pos >= 0;
    // Step 43 Track A: token-healing byte-aligned PLD fallback when the token
    // 3-gram / SAM match is missing or short.
    if (Step43BytePldEnabled() && vocab_bytes_.Ready() &&
        (!have_local || best_mlen < 8u)) {
      s.byte_pld.Sync(vocab_bytes_, static_cast<std::uint32_t>(hist_n),
                      [&](std::uint32_t idx) { return NgramTokenAt(s, idx); });
      const std::uint32_t min_b = (s.pld_streak >= 1u) ? 28u : 32u;
      const auto bm = s.byte_pld.Lookup(
          vocab_bytes_, static_cast<std::uint32_t>(hist_n),
          [&](std::uint32_t idx) { return at(idx); }, tail, max_out, min_b,
          10u, /*require_bpe_divergence=*/true);
      const bool cold_byte_pld_ok =
          !Step44BytePldColdGuardEnabled() || s.pld_streak >= 1u ||
          bm.subtoken_healed || bm.match_bytes >= 48u;
      if (cold_byte_pld_ok && !bm.cont.empty() && bm.equiv_mlen > best_mlen) {
        *out_match_len = bm.equiv_mlen;
        *out_cont = bm.cont;
        if (s.pld_streak == 0u && out_cont->size() > 7u) {
          out_cont->resize(7u);
        }
        if (out_from_byte_pld != nullptr) *out_from_byte_pld = true;
        if (out_subtoken_healed != nullptr) {
          *out_subtoken_healed = bm.subtoken_healed;
        }
        if (out_alt_cont != nullptr) {
          out_alt_cont->clear();
          if (Step42DualBranchPldEnabled() && !bm.alt_cont.empty() &&
              bm.alt_cont.front() != bm.cont.front()) {
            *out_alt_cont = bm.alt_cont;
          }
        }
        return;
      }
    }
    // Cross-session corpus: only probed when the session cannot explain its own
    // tail, and only a >= 6-token match is trusted (3-5 token cross-session
    // collisions are noise).
    if (Step26CorpusEnabled() && (!have_local || best_mlen < 6u)) {
      std::lock_guard<std::mutex> corpus_lock(shared_corpus_mu_);
      if (shared_corpus_.Allocated()) {
        // Only the last max_mlen tokens can contribute to a backwards match, so
        // the probe never copies the whole session history.
        const std::size_t keep_n =
            std::min<std::size_t>(max_mlen, hist_n + tail.size());
        std::vector<std::int32_t> query;
        query.reserve(keep_n);
        for (std::size_t i = hist_n + tail.size() - keep_n;
             i < hist_n + tail.size(); ++i) {
          query.push_back(at(i));
        }
        const SharedNgramCorpus::Match m =
            shared_corpus_.Lookup(query, max_mlen,
                                  Step42DualBranchPldEnabled());
        if (m.match_len >= 6u &&
            (!have_local || m.match_len > best_mlen)) {
          std::vector<int> cont = shared_corpus_.Continuation(m.pos, max_out);
          if (!cont.empty()) {
            best_mlen = m.match_len;
            best_pos = -2;  // corpus hit: continuation already materialized
            *out_match_len = best_mlen;
            *out_cont = std::move(cont);
            if (out_alt_cont != nullptr) {
              out_alt_cont->clear();
              if (!m.Unique()) {
                std::vector<int> alt = shared_corpus_.Continuation(
                    m.alt_pos, std::min<std::uint32_t>(max_out, 3u));
                if (!alt.empty() && alt.front() != out_cont->front()) {
                  *out_alt_cont = std::move(alt);
                }
              }
            }
            return;
          }
        }
      }
    }
    if (use_sam) {
      *out_match_len = best_mlen;
      *out_cont = std::move(sam_cont);
      if (out_alt_cont != nullptr) {
        *out_alt_cont = std::move(sam_alt_cont);
      }
      return;
    }
    if (best_pos < 0) return;
    *out_match_len = best_mlen;
    const std::size_t bstart = static_cast<std::size_t>(best_pos) + 1u;
    const std::size_t bend = std::min<std::size_t>(hist_n, bstart + max_out);
    out_cont->reserve(bend - bstart);
    for (std::size_t p = bstart; p < bend; ++p) {
      const std::int32_t tok = at(p);
      if (tok < 0) break;
      out_cont->push_back(static_cast<int>(tok));
    }
    if (out_alt_cont != nullptr && alt_pos >= 0 &&
        (!Step42DualBranchPldEnabled() ||
         (alt_mlen >= 6u && alt_mlen >= best_mlen)) &&
        at(static_cast<std::size_t>(alt_pos) + 1u) != at(bstart)) {
      const std::size_t astart = static_cast<std::size_t>(alt_pos) + 1u;
      const std::size_t aend =
          std::min<std::size_t>(hist_n, astart + std::min<std::uint32_t>(max_out, 3u));
      out_alt_cont->reserve(aend - astart);
      for (std::size_t p = astart; p < aend; ++p) {
        const std::int32_t tok = at(p);
        if (tok < 0) break;
        out_alt_cont->push_back(static_cast<int>(tok));
      }
    }
  }

void Hy4Engine::Impl::SetStateMutationHooks(
      State& state,
      std::function<void(std::size_t, std::size_t)> on_overwrite,
      std::function<void()> on_reset) {
    state.on_overwrite = std::move(on_overwrite);
    state.on_reset = std::move(on_reset);
  }

std::uint32_t Hy4Engine::Impl::Context() const { return context_; }

std::uint32_t Hy4Engine::Impl::RunLayers() const { return run_layers_; }

std::size_t Hy4Engine::Impl::WeightBytes() const {
    return weight_bytes_ +
           (vision_encoder_ ? vision_encoder_->ResidentBytes() : 0) +
           (npu_offload_ ? npu_offload_->ResidentBytes() : 0);
  }

void Hy4Engine::Impl::SetVocabPieces(
      std::span<const std::string> pieces,
      std::span<const std::uint8_t> valid_mask,
      std::function<std::vector<int>(std::string_view)> raw_encode) {
    vocab_bytes_.Build(pieces, valid_mask, std::move(raw_encode));
  }

void Hy4Engine::Impl::ClearVocabPieces() noexcept { vocab_bytes_.Clear(); }

std::span<const std::int32_t> Hy4Engine::Impl::MaskEngramHistory(
      const State& s, std::vector<std::int32_t>* scratch) const {
    if (!s.HasVisionRope()) return s.tokens;
    *scratch = s.tokens;
    for (const auto& img : s.rope.images) {
      const std::size_t b = std::min<std::size_t>(img.offset, scratch->size());
      const std::size_t e = std::min<std::size_t>(
          std::uint64_t{img.offset} + img.TokenCount(), scratch->size());
      for (std::size_t p = b; p < e; ++p) (*scratch)[p] = -1;
    }
    return *scratch;
  }

std::span<const std::int32_t> Hy4Engine::Impl::MaskEngramSlice(
      const State& s, std::span<const std::int32_t> tokens,
      std::uint32_t start_pos, std::vector<std::int32_t>* scratch) const {
    if (!s.HasVisionRope() || start_pos >= s.rope_prefix_len) return tokens;
    scratch->assign(tokens.begin(), tokens.end());
    for (std::size_t t = 0; t < scratch->size(); ++t) {
      const std::uint64_t p = std::uint64_t{start_pos} + t;
      if (p < s.rope_prefix_len &&
          s.rope.ContainsImageToken(static_cast<std::uint32_t>(p))) {
        (*scratch)[t] = -1;
      }
    }
    return *scratch;
  }

void Hy4Engine::Impl::StoreKvRingF16(const State& s, const float* kv, const float* norm_weight,
                      void* cache, std::uint32_t n_tokens,
                      std::uint32_t kv_width, std::uint32_t v_width,
                      std::uint32_t rot, std::uint32_t pos0,
                      std::uint32_t cache_row0, std::uint32_t ring_capacity,
                      float theta, float eps, const char* what) const {
    if (s.HasVisionRope() && pos0 < s.rope_prefix_len) {
      CheckKernel(hy4_kv_store_ring_f16_mrope(
                      kv, norm_weight, cache, n_tokens, kv_width, v_width, rot,
                      pos0, cache_row0, ring_capacity, s.DeviceRope(), theta,
                      eps),
                  what);
    } else {
      CheckKernel(hy4_kv_store_ring_f16(kv, norm_weight, cache, n_tokens,
                                        kv_width, v_width, rot,
                                        s.TextRopePos(pos0), cache_row0,
                                        ring_capacity, theta, eps),
                  what);
    }
  }

void Hy4Engine::Impl::StoreKvRows(const State& s, std::uint32_t layer, const float* kv,
                   const float* norm_weight, void* cache,
                   std::uint32_t n_tokens, std::uint32_t kv_width,
                   std::uint32_t v_width, std::uint32_t rot,
                   std::uint32_t pos0, std::uint32_t cache_row0,
                   std::uint32_t ring_capacity, float theta, float eps,
                   const char* what) const {
    if (!LayerUsesQ8Kv(layer)) {
      StoreKvRingF16(s, kv, norm_weight, cache, n_tokens, kv_width, v_width,
                     rot, pos0, cache_row0, ring_capacity, theta, eps, what);
      return;
    }
    if (s.HasVisionRope() && pos0 < s.rope_prefix_len) {
      // `hy4_kv_store_q8kv_mrope` reads a host `Hy4DeviceRope` through the
      // opaque `rope_meta` pointer, so hand it a stable copy.
      const Hy4DeviceRope rope = s.DeviceRope();
      CheckKernel(hy4_kv_store_q8kv_mrope(
                      kv, norm_weight, cache, n_tokens, kv_width, v_width, rot,
                      pos0, cache_row0, ring_capacity,
                      static_cast<const void*>(&rope), theta, eps),
                  what);
    } else {
      CheckKernel(hy4_kv_store_q8kv(kv, norm_weight, cache, n_tokens, kv_width,
                                    v_width, rot, s.TextRopePos(pos0),
                                    cache_row0, ring_capacity, theta, eps),
                  what);
    }
  }

void Hy4Engine::Impl::IndexerPoolOne(const State& s, const float* iv, const float* ig,
                      const float* ape, const float* norm_weight,
                      float* pool_out, std::uint32_t group_start,
                      std::uint32_t kpool, std::uint32_t width,
                      std::uint32_t rot, float theta, float eps,
                      const char* what) const {
    if (s.HasVisionRope() && group_start < s.rope_prefix_len) {
      CheckKernel(hy4_indexer_pool_mrope(iv, ig, ape, norm_weight, pool_out,
                                         group_start, kpool, width, rot,
                                         s.DeviceRope(), theta, eps),
                  what);
    } else {
      CheckKernel(hy4_indexer_pool(iv, ig, ape, norm_weight, pool_out,
                                   s.TextRopePos(group_start), kpool, width,
                                   rot, theta, eps),
                  what);
    }
  }

const hy4::Config& Hy4Engine::Impl::config() const { return config_; }

const gufo::core::GgufReader* Hy4Engine::Impl::reader_for_tokenizer() const {
    return reader_.get();
  }

void Hy4Engine::Impl::DebugHash(const char* label, const void* ptr, std::size_t count) {
    if (std::getenv("HY4_DEBUG_ATTN") == nullptr) return;
    Check(hipDeviceSynchronize(), "debug attn sync");
    std::vector<float> data(count);
    Check(hipMemcpy(data.data(), ptr, count * sizeof(float),
                    hipMemcpyHostToDevice),
          "debug attn copy");
    std::uint64_t h = 1469598103934665603ULL;
    for (float v : data) {
      std::uint32_t bits = 0;
      std::memcpy(&bits, &v, sizeof(bits));
      h = (h ^ bits) * 1099511628211ULL;
    }
    std::fprintf(stderr, "[attn] rank%u %s hash=%016llx first=%.6f\n", rank_,
                 label, static_cast<unsigned long long>(h), data[0]);
  }

DeviceTensor Hy4Engine::Impl::UploadFull(const hy4::TensorRef& t, const char* label) {
    if (t.empty()) return {};
    const std::size_t bytes = t.SizeBytes();
    auto b = std::make_unique<GpuBuffer>(bytes);
    UploadMapped(t.data, b->ptr, bytes, label);
    if (fast_upload_ != nullptr && bytes >= (std::size_t{16} << 20)) {
      fast_upload_->EvictPageCache(t.data, bytes);
    }
    weight_bytes_ += bytes;
    DeviceTensor d;
    d.data = b->ptr;
    d.type = t.type;
    d.cols = static_cast<std::uint32_t>(t.cols);
    d.rows = static_cast<std::uint32_t>(t.rows);
    d.experts = static_cast<std::uint32_t>(t.experts);
    buffers_.push_back(std::move(b));
    return d;
  }

void Hy4Engine::Impl::UploadMapped(const void* source, void* dest, std::size_t bytes,
                    const char* label) {
    const auto* from = static_cast<const std::uint8_t*>(source);
    auto* to = static_cast<std::uint8_t*>(dest);
    if (fast_upload_ != nullptr) {
      constexpr std::size_t kPiece = FastUploadPool::kChunk;
      constexpr std::size_t kStripe = std::size_t{1} << 20;
      // Step 23 Track 3: read the shard file directly when this span lives in
      // a mapped region. The data still lands in pinned host memory, so the
      // SVM invariant (never a device copy straight from a file mapping) is
      // untouched. Any short read falls back to the mapping copy.
      int pread_fd = -1;
      std::uint64_t pread_base = 0;
      const bool pread_ok =
          fast_upload_->ResolveFileSpan(from, bytes, &pread_fd, &pread_base);
      for (std::size_t done = 0; done < bytes;) {
        const std::size_t n = std::min(kPiece, bytes - done);
        if (!pread_ok && done + n < bytes) {
          const std::size_t next_n = std::min(kPiece, bytes - (done + n));
          FastUploadPool::AdviseInterior(from + done + n, next_n,
                                         MADV_WILLNEED);
        }
        std::uint8_t* dst = fast_upload_->AcquireSlot(label);
        if (pread_ok) {
          if (n >= (std::size_t{2} << 20)) {
            const std::uint64_t stripes = (n + kStripe - 1u) / kStripe;
            fast_upload_->ParallelFor(
                stripes, [&](std::uint64_t s0, std::uint64_t s1) {
                  const std::size_t off =
                      static_cast<std::size_t>(s0) * kStripe;
                  const std::size_t end =
                      std::min(n, static_cast<std::size_t>(s1) * kStripe);
                  if (end <= off) return;
                  if (!FastUploadPool::PreadExact(pread_fd, dst + off,
                                                  end - off,
                                                  pread_base + done + off)) {
                    std::memcpy(dst + off, from + done + off, end - off);
                  }
                });
          } else if (!FastUploadPool::PreadExact(pread_fd, dst, n,
                                                 pread_base + done)) {
            std::memcpy(dst, from + done, n);
          }
        } else if (n >= (std::size_t{2} << 20)) {
          constexpr std::size_t kStripeMmap = std::size_t{256} << 10;
          const std::uint64_t stripes = (n + kStripeMmap - 1u) / kStripeMmap;
          fast_upload_->ParallelFor(
              stripes, [&](std::uint64_t s0, std::uint64_t s1) {
                const std::size_t off =
                    static_cast<std::size_t>(s0) * kStripeMmap;
                const std::size_t end =
                    std::min(n, static_cast<std::size_t>(s1) * kStripeMmap);
                if (end > off) {
                  std::memcpy(dst + off, from + done + off, end - off);
                }
              });
        } else {
          std::memcpy(dst, from + done, n);
        }
        fast_upload_->SubmitSlot(to + done, n, label);
        done += n;
      }
      return;
    }
    constexpr std::size_t kPiece = std::size_t{64} << 20;
    if (upload_staging_.size() != kPiece) upload_staging_.resize(kPiece);
    for (std::size_t done = 0; done < bytes;) {
      const std::size_t n = std::min(kPiece, bytes - done);
      std::memcpy(upload_staging_.data(), from + done, n);
      Check(hipMemcpy(to + done, upload_staging_.data(), n,
                      hipMemcpyHostToDevice),
            label);
      done += n;
    }
  }

DeviceTensor Hy4Engine::Impl::MakeQ8Mirror(const DeviceTensor& src, const char* label) {
    if (fast_upload_ != nullptr) {
      fast_upload_->Sync(label);
    }
    if (src.empty() ||
        (src.type != GgmlType::kBF16 && src.type != GgmlType::kF16 &&
         src.type != GgmlType::kF32) ||
        src.cols == 0 || src.cols % 32 != 0 || src.rows == 0) {
      return src;
    }
    const std::uint64_t elements = static_cast<std::uint64_t>(src.rows) *
                                   src.cols * src.experts;
    const std::size_t bytes =
        static_cast<std::size_t>(elements / 32) * 34;
    auto b = std::make_unique<GpuBuffer>(bytes);
    if (src.type == GgmlType::kF32) {
      CheckKernel(hy4_f32_to_q8_0(static_cast<const float*>(src.data), b->ptr,
                                 elements, nullptr),
                  label);
    } else if (src.type == GgmlType::kF16) {
      CheckKernel(hy4_f16_to_q8_0(src.data, b->ptr, elements, nullptr), label);
    } else {
      CheckKernel(hy4_bf16_to_q8_0(src.data, b->ptr, elements, nullptr),
                  label);
    }
    DeviceTensor d;
    d.data = b->ptr;
    d.type = GgmlType::kQ8_0;
    d.cols = src.cols;
    d.rows = src.rows;
    d.experts = src.experts;
    buffers_.push_back(std::move(b));
    return d;
  }

DeviceTensor Hy4Engine::Impl::MakeQ4KFromQ8Mirror(const DeviceTensor& src, const char* label) {
    if (src.empty() || src.type != GgmlType::kQ8_0 || src.cols == 0 ||
        src.cols % 256 != 0) {
      return {};
    }
    const std::uint64_t total_rows =
        static_cast<std::uint64_t>(src.rows) * src.experts;
    if (total_rows == 0 || total_rows > 0xffffffffULL) {
      return {};
    }
    const std::size_t bytes =
        static_cast<std::size_t>(total_rows) * (src.cols / 256) * 144;
    auto b = std::make_unique<GpuBuffer>(bytes);
    CheckKernel(hy4_q8_0_to_q4_k(src.data, b->ptr,
                                 static_cast<std::uint32_t>(total_rows),
                                 src.cols, nullptr),
                label);
    DeviceTensor d;
    d.data = b->ptr;
    d.type = GgmlType::kQ4_K;
    d.cols = src.cols;
    d.rows = src.rows;
    d.experts = src.experts;
    buffers_.push_back(std::move(b));
    return d;
  }

DeviceTensor Hy4Engine::Impl::UploadExpertRows(const hy4::TensorRef& t,
                                std::uint32_t ff_begin,
                                std::uint32_t ff_count, const char* label) {
    const std::size_t src_row = t.RowBytes();
    const std::size_t per_expert = src_row * ff_count;
    const std::size_t bytes = per_expert * t.experts;
    auto b = std::make_unique<GpuBuffer>(bytes);
    const auto* src = static_cast<const std::uint8_t*>(t.data);
    const std::size_t src_expert = src_row * t.rows;
    const bool step22_fast_load = Step22FastLoadEnabled();
    if (fast_upload_ != nullptr) {
      auto* dst_dev = static_cast<std::uint8_t*>(b->ptr);
      int pread_fd = -1;
      std::uint64_t pread_base = 0;
      const bool pread_ok = fast_upload_->ResolveFileSpan(
          src, t.SizeBytes(), &pread_fd, &pread_base);
      if (t.experts == 1u) {
        UploadMapped(src + ff_begin * src_row, dst_dev, bytes, label);
      } else if (per_expert > FastUploadPool::kChunk) {
        for (std::uint64_t e = 0; e < t.experts; ++e) {
          UploadMapped(src + e * src_expert + ff_begin * src_row,
                       dst_dev + e * per_expert, per_expert, label);
        }
      } else {
        const std::uint64_t per_chunk =
            std::max<std::uint64_t>(1u, FastUploadPool::kChunk / per_expert);
        for (std::uint64_t e0 = 0; e0 < t.experts; e0 += per_chunk) {
          const std::uint64_t e1 = std::min<std::uint64_t>(t.experts, e0 + per_chunk);
          if (!pread_ok && e1 < t.experts) {
            const std::uint64_t e2 =
                std::min<std::uint64_t>(t.experts, e1 + per_chunk);
            if (step22_fast_load) {
              // Touch only this rank's own row window of each expert: the
              // legacy span also faults in the peer rank's half.
              for (std::uint64_t e = e1; e < e2; ++e) {
                FastUploadPool::AdviseInterior(
                    src + e * src_expert + ff_begin * src_row, per_expert,
                    MADV_WILLNEED);
              }
            } else {
              FastUploadPool::AdviseInterior(src + e1 * src_expert,
                                             (e2 - e1) * src_expert,
                                             MADV_WILLNEED);
            }
          }
          std::uint8_t* dst = fast_upload_->AcquireSlot(label);
          fast_upload_->ParallelFor(
              e1 - e0, [&](std::uint64_t i0, std::uint64_t i1) {
                for (std::uint64_t i = i0; i < i1; ++i) {
                  const std::uint64_t e = e0 + i;
                  const std::uint64_t src_off =
                      e * src_expert + ff_begin * src_row;
                  if (pread_ok &&
                      FastUploadPool::PreadExact(pread_fd, dst + i * per_expert,
                                                 per_expert,
                                                 pread_base + src_off)) {
                    continue;
                  }
                  std::memcpy(dst + i * per_expert, src + src_off, per_expert);
                }
              });
          fast_upload_->SubmitSlot(dst_dev + e0 * per_expert,
                                   (e1 - e0) * per_expert, label);
        }
      }
      if (t.SizeBytes() >= (std::size_t{16} << 20)) {
        fast_upload_->EvictPageCache(t.data, t.SizeBytes());
      }
    } else {
      std::vector<std::uint8_t> staging(bytes);
      auto* dst = staging.data();
      for (std::uint64_t e = 0; e < t.experts; ++e) {
        std::memcpy(dst + e * per_expert,
                    src + e * src_expert + ff_begin * src_row, per_expert);
      }
      Check(hipMemcpy(b->ptr, staging.data(), bytes, hipMemcpyHostToDevice),
            label);
    }
    weight_bytes_ += bytes;
    DeviceTensor d;
    d.data = b->ptr;
    d.type = t.type;
    d.cols = static_cast<std::uint32_t>(t.cols);
    d.rows = ff_count;
    d.experts = static_cast<std::uint32_t>(t.experts);
    buffers_.push_back(std::move(b));
    return d;
  }

DeviceTensor Hy4Engine::Impl::UploadExpertCols(const hy4::TensorRef& t,
                                std::uint32_t ff_begin,
                                std::uint32_t ff_count, const char* label) {
    const std::size_t src_row = t.RowBytes();
    const std::size_t local_row = RowBytes(t.type, ff_count);
    const std::uint32_t block = BlockSize(t.type);
    if (ff_begin % block != 0) {
      throw std::runtime_error("expert column split is not block aligned");
    }
    const std::size_t byte_begin =
        static_cast<std::size_t>(ff_begin / block) * BlockBytes(t.type);
    const std::size_t bytes = local_row * t.rows * t.experts;
    auto b = std::make_unique<GpuBuffer>(bytes);
    const auto* src = static_cast<const std::uint8_t*>(t.data);
    if (fast_upload_ != nullptr) {
      auto* dst_dev = static_cast<std::uint8_t*>(b->ptr);
      int pread_fd = -1;
      std::uint64_t pread_base = 0;
      const bool pread_ok = fast_upload_->ResolveFileSpan(
          src, t.SizeBytes(), &pread_fd, &pread_base);
      const std::uint64_t total_rows =
          static_cast<std::uint64_t>(t.experts) * t.rows;
      if (local_row > FastUploadPool::kChunk) {
        for (std::uint64_t g = 0; g < total_rows; ++g) {
          UploadMapped(src + g * src_row + byte_begin, dst_dev + g * local_row,
                       local_row, label);
        }
      } else {
        const std::uint64_t rows_per_chunk =
            std::max<std::uint64_t>(1u, FastUploadPool::kChunk / local_row);
        for (std::uint64_t g0 = 0; g0 < total_rows; g0 += rows_per_chunk) {
          const std::uint64_t g1 =
              std::min<std::uint64_t>(total_rows, g0 + rows_per_chunk);
          if (!pread_ok && g1 < total_rows) {
            const std::uint64_t g2 =
                std::min<std::uint64_t>(total_rows, g1 + rows_per_chunk);
            FastUploadPool::AdviseInterior(src + g1 * src_row,
                                           (g2 - g1) * src_row, MADV_WILLNEED);
          }
          std::uint8_t* dst = fast_upload_->AcquireSlot(label);
          fast_upload_->ParallelForIndexed(
              g1 - g0, [&](std::size_t tid, std::uint64_t r0,
                           std::uint64_t r1) {
                if (!pread_ok) {
                  for (std::uint64_t r = r0; r < r1; ++r) {
                    const std::uint64_t g = g0 + r;
                    std::memcpy(dst + r * local_row,
                                src + g * src_row + byte_begin, local_row);
                  }
                  return;
                }
                // One pread per ~2 MiB batch of source rows: a per-row pread
                // (local_row is ~420 B for ffn_down_exps) would be pure
                // per-call overhead across 786k rows.
                constexpr std::size_t kIoBytes = std::size_t{2} << 20;
                const std::uint64_t rows_per_io =
                    std::max<std::uint64_t>(1u, kIoBytes / src_row);
                const std::uint64_t buf_rows =
                    std::min<std::uint64_t>(rows_per_io, r1 - r0);
                // Step 24 Track C: this thread's own reusable staging buffer.
                // One allocation per participant instead of one ~2 MiB
                // vector per 32 MiB chunk (~7,200 mmap/munmap pairs and
                // ~3.6M minor faults per LoadWeights()).
                std::vector<std::uint8_t>& buf =
                    fast_upload_->worker_scratch[tid];
                const std::size_t need =
                    static_cast<std::size_t>(buf_rows) * src_row;
                if (buf.size() < need) buf.resize(need);
                for (std::uint64_t rb = r0; rb < r1; rb += rows_per_io) {
                  const std::uint64_t cnt =
                      std::min<std::uint64_t>(rows_per_io, r1 - rb);
                  const std::uint64_t g = g0 + rb;
                  if (FastUploadPool::PreadExact(
                          pread_fd, buf.data(),
                          static_cast<std::size_t>(cnt) * src_row,
                          pread_base + g * src_row)) {
                    for (std::uint64_t k = 0; k < cnt; ++k) {
                      std::memcpy(dst + (rb + k) * local_row,
                                  buf.data() + k * src_row + byte_begin,
                                  local_row);
                    }
                  } else {
                    for (std::uint64_t k = 0; k < cnt; ++k) {
                      std::memcpy(dst + (rb + k) * local_row,
                                  src + (g + k) * src_row + byte_begin,
                                  local_row);
                    }
                  }
                }
              });
          fast_upload_->SubmitSlot(dst_dev + g0 * local_row,
                                   (g1 - g0) * local_row, label);
        }
      }
      if (t.SizeBytes() >= (std::size_t{16} << 20)) {
        fast_upload_->EvictPageCache(t.data, t.SizeBytes());
      }
    } else {
      std::vector<std::uint8_t> staging(bytes);
      auto* dst = staging.data();
      const std::size_t src_expert = src_row * t.rows;
      for (std::uint64_t e = 0; e < t.experts; ++e) {
        const std::uint8_t* expert = src + e * src_expert;
        for (std::uint64_t r = 0; r < t.rows; ++r) {
          std::memcpy(dst + (e * t.rows + r) * local_row,
                      expert + r * src_row + byte_begin, local_row);
        }
      }
      Check(hipMemcpy(b->ptr, staging.data(), bytes, hipMemcpyHostToDevice),
            label);
    }
    weight_bytes_ += bytes;
    DeviceTensor d;
    d.data = b->ptr;
    d.type = t.type;
    d.cols = ff_count;
    d.rows = static_cast<std::uint32_t>(t.rows);
    d.experts = static_cast<std::uint32_t>(t.experts);
    buffers_.push_back(std::move(b));
    return d;
  }

void Hy4Engine::Impl::LoadWeights() {
    const auto load_t0 = std::chrono::steady_clock::now();
    const bool use_fast_load = Step21FastLoadEnabled();
    const bool step22_fast_load = Step22FastLoadEnabled();
    if (use_fast_load) {
      auto pool = std::make_unique<FastUploadPool>();
      const bool pread = Step23PreadEnabled();
      if (pool->Init(pread)) {
        if (pread && reader_ != nullptr) {
          pool->SetRegions(reader_->GetMappedRegions());
        }
        fast_upload_ = std::move(pool);
      }
    }
    struct FastUploadCleanup {
      std::unique_ptr<FastUploadPool>* pool;
      ~FastUploadCleanup() {
        if (*pool) {
          (*pool)->Destroy();
          pool->reset();
        }
      }
    } fast_cleanup{&fast_upload_};
    std::fprintf(stderr, "[hy4] uploading weights (fast_load=%d, workers=%zu)\n",
                 fast_upload_ != nullptr ? 1 : 0,
                 fast_upload_ != nullptr ? fast_upload_->workers.size() : 0u);
    if (fast_upload_ != nullptr) {
      std::fprintf(stderr, "[hy4] step23 pread=%d regions=%zu\n",
                   fast_upload_->use_pread ? 1 : 0,
                   fast_upload_->regions_.size());
      std::fprintf(stderr, "[hy4] step24 scratch=%zu\n",
                   fast_upload_->worker_scratch.size());
    }
    token_embd_ = UploadFull(weights_->token_embd, "token_embd");
    output_ = UploadFull(weights_->output, "output");
    output_norm_ = UploadFull(weights_->output_norm, "output_norm");
    output_hc_fn_ = UploadFull(weights_->output_hc_fn, "output_hc_fn");
    output_hc_base_ = UploadFull(weights_->output_hc_base, "output_hc_base");
    output_hc_scale_ = UploadFull(weights_->output_hc_scale, "output_hc_scale");
    output_hc_scale_value_ =
        static_cast<const float*>(weights_->output_hc_scale.data)[0];
    std::fprintf(stderr,
                 "[hy4] hc_head out_fn=%s scale=%.6f\n",
                 std::string(gufo::core::ToString(output_hc_fn_.type)).c_str(),
                 output_hc_scale_value_);
    // Upload the MTP (nextn) block too: it is the draft head for speculative
    // decoding and is never part of the trunk loop.
    // Off by default until the MTP draft/verify loop lands; the block costs
    // ~2 GiB of device memory per rank.
    const bool has_draft =
        config_.nextn_layers > 0 && std::getenv("HY4_MTP") != nullptr;
    const char* dfly_env = std::getenv("HY4_DFLY_MODEL");
    const bool has_dfly_env = dfly_env != nullptr && dfly_env[0] != '\0' &&
                              std::getenv("HY4_NO_DFLY") == nullptr;
    const bool upload_mtp =
        has_draft &&
        (!has_dfly_env || std::getenv("HY4_KEEP_MTP_WEIGHTS") != nullptr);
    const char* draft_q8_env = std::getenv("HY4_DRAFT_Q8");
    const bool draft_q8 =
        (draft_q8_env != nullptr && draft_q8_env[0] != '0') ||
        Hy4FileExists("/tmp/hy4-draft-q8");
    std::vector<std::uint32_t> upload_idx;
    for (std::uint32_t il = 0; il < run_layers_; ++il) upload_idx.push_back(il);
    if (upload_mtp) upload_idx.push_back(config_.num_layers);
    layers_.resize(upload_mtp ? config_.num_layers + 1 : run_layers_);
    for (std::uint32_t u = 0; u < upload_idx.size(); ++u) {
      const std::uint32_t il = upload_idx[u];
      const hy4::LayerWeights& w = weights_->layers[il];
      DeviceLayer& d = layers_[il];
      d.is_swa = w.is_swa;
      d.dense_ffn = w.dense_ffn;
      d.owns_indexer = w.owns_indexer;
      d.heads = w.num_heads;
      d.engram_index = w.engram_index;
      d.attn_norm = UploadFull(w.attn_norm, "attn_norm");
      d.attn_sinks = UploadFull(w.attn_sinks, "attn_sinks");
      const bool local_attn =
          tp_attn_ && il < config_.num_layers && world_ == 2;
      const std::uint32_t head_begin =
          local_attn ? (w.num_heads / world_) * rank_ : 0;
      const std::uint32_t head_count =
          local_attn ? w.num_heads / world_ : w.num_heads;
      if (local_attn && (w.num_heads % world_ != 0 || head_count == 0)) {
        throw std::runtime_error("attention heads do not split across TP ranks");
      }
      d.heads = head_count;
      if (fast_upload_ != nullptr && !fast_upload_->HasPreadRegions() &&
          !w.dense_ffn && !w.ffn_gate_exps.empty()) {
        if (step22_fast_load && w.ffn_gate_exps.experts > 1u) {
          // Every rank maps the same shard file: advise exactly its own
          // expert rows so the first decode does not fault in the peer's.
          const std::size_t gate_row =
              RowBytes(w.ffn_gate_exps.type, w.ffn_gate_exps.cols);
          const std::uint64_t gate_src_expert = gate_row * w.ffn_gate_exps.rows;
          const std::uint64_t gate_per_expert =
              gate_row * plan_.experts.ff_count;
          const std::uint64_t gate_e_end = std::min<std::uint64_t>(
              w.ffn_gate_exps.experts,
              std::max<std::uint64_t>(
                  1u, FastUploadPool::kChunk /
                          std::max<std::size_t>(1u, gate_per_expert)));
          const auto* gate_src =
              static_cast<const std::uint8_t*>(w.ffn_gate_exps.data);
          for (std::uint64_t e = 0; e < gate_e_end; ++e) {
            FastUploadPool::AdviseInterior(
                gate_src + e * gate_src_expert +
                    plan_.experts.ff_begin * gate_row,
                gate_per_expert, MADV_WILLNEED);
          }
        } else {
          FastUploadPool::AdviseInterior(
              w.ffn_gate_exps.data,
              std::min<std::size_t>(w.ffn_gate_exps.SizeBytes(),
                                    FastUploadPool::kChunk),
              MADV_WILLNEED);
        }
      }
      d.wq_a = UploadFull(w.wq_a, "wq_a");
      d.q_a_norm = UploadFull(w.q_a_norm, "q_a_norm");
      d.wq_b = local_attn
                   ? UploadExpertRows(w.wq_b, head_begin * config_.key_length_mla,
                                      head_count * config_.key_length_mla,
                                      "wq_b")
                   : UploadFull(w.wq_b, "wq_b");
      d.wkv_a_mqa = UploadFull(w.wkv_a_mqa, "wkv_a_mqa");
      d.kv_a_norm = UploadFull(w.kv_a_norm, "kv_a_norm");
      d.wk_b = UploadFull(w.wk_b, "wk_b");
      d.wv_b = UploadFull(w.wv_b, "wv_b");
      d.wo = local_attn
                 ? UploadExpertCols(w.wo,
                                    head_begin * config_.value_length_mla,
                                    head_count * config_.value_length_mla,
                                    "wo")
                 : UploadFull(w.wo, "wo");
      d.attn_gate =
          local_attn
              ? UploadExpertRows(w.attn_gate,
                                 head_begin * config_.value_length_mla,
                                 head_count * config_.value_length_mla,
                                 "attn_gate")
              : UploadFull(w.attn_gate, "attn_gate");
      d.attn_sinks = UploadFull(w.attn_sinks, "attn_sinks");
      if (local_attn) {
        const std::size_t wk_head =
            RowBytes(w.wk_b.type, config_.NopeDim()) * config_.kv_lora_rank;
        const std::size_t wv_head =
            RowBytes(w.wv_b.type, config_.kv_lora_rank) *
            config_.value_length_mla;
        d.wk_b.data =
            static_cast<char*>(d.wk_b.data) + head_begin * wk_head;
        d.wv_b.data =
            static_cast<char*>(d.wv_b.data) + head_begin * wv_head;
        d.attn_sinks.data =
            static_cast<float*>(d.attn_sinks.data) + head_begin;
        d.attn_sinks.rows = head_count;
      }
      d.attn_post_norm = UploadFull(w.attn_post_norm, "attn_post_norm");
      if (w.owns_indexer) {
        d.indexer_attn_k = UploadFull(w.indexer_attn_k, "indexer_attn_k");
        d.indexer_k_norm = UploadFull(w.indexer_k_norm, "indexer_k_norm");
        d.indexer_kpool_value =
            UploadFull(w.indexer_kpool_value, "indexer_kpool_value");
        d.indexer_kpool_gate =
            UploadFull(w.indexer_kpool_gate, "indexer_kpool_gate");
        d.indexer_kpool_ape =
            UploadFull(w.indexer_kpool_ape, "indexer_kpool_ape");
        d.indexer_kpool_norm =
            UploadFull(w.indexer_kpool_norm, "indexer_kpool_norm");
        d.indexer_attn_q_b =
            UploadFull(w.indexer_attn_q_b, "indexer_attn_q_b");
        d.indexer_proj = UploadFull(w.indexer_proj, "indexer_proj");
      }
      d.ffn_norm = UploadFull(w.ffn_norm, "ffn_norm");
      d.ffn_post_norm = UploadFull(w.ffn_post_norm, "ffn_post_norm");
      if (w.dense_ffn) {
        d.dense_gate = UploadFull(w.ffn_gate, "ffn_gate");
        d.dense_up = UploadFull(w.ffn_up, "ffn_up");
        d.dense_down = UploadFull(w.ffn_down, "ffn_down");
      } else {
        d.router = UploadFull(w.router, "router");
        // Keep the exact F32/BF16-valued router for wide prompt passes. The
        // Q8 mirror remains the decode/small-batch copy: its smaller reads
        // matter there, while a prompt pass benefits from the exact tiled
        // FP32 GEMM.
        d.router_f32 = d.router;
        d.router = MakeQ8Mirror(d.router, "router q8");
        d.router_bias = UploadFull(w.router_bias, "router_bias");
        d.routed_down = UploadFull(w.routed_down, "routed_down");
        d.routed_up = UploadFull(w.routed_up, "routed_up");
        d.gate_exps = UploadExpertRows(
            w.ffn_gate_exps, plan_.experts.ff_begin, plan_.experts.ff_count,
            "ffn_gate_exps");
        d.up_exps = UploadExpertRows(w.ffn_up_exps, plan_.experts.ff_begin,
                                     plan_.experts.ff_count, "ffn_up_exps");
        d.down_exps = UploadExpertCols(w.ffn_down_exps,
                                       plan_.experts.ff_begin,
                                       plan_.experts.ff_count, "ffn_down_exps");
        d.gate_shexp = UploadFull(w.ffn_gate_shexp, "ffn_gate_shexp");
        d.up_shexp = UploadFull(w.ffn_up_shexp, "ffn_up_shexp");
        d.down_shexp = UploadFull(w.ffn_down_shexp, "ffn_down_shexp");
      }
      if (w.engram_index >= 0) {
        d.engram_kv = UploadFull(w.engram_kv, "engram_kv");
        d.engram_kv_b = UploadFull(w.engram_kv_b, "engram_kv_b");
        d.engram_gate = UploadFull(w.engram_gate, "engram_gate");
        d.engram_lookup_norm =
            UploadFull(w.engram_lookup_norm, "engram_lookup_norm");
        d.engram_pre_gamma = UploadFull(w.engram_pre_gamma, "engram_pre_gamma");
        d.engram_hc_scale = UploadFull(w.engram_hc_scale, "engram_hc_scale");
      }
      if (w.is_draft) {
        std::fprintf(stderr,
                     "[hy4] draft layer: heads=%u is_swa=%d engram=%d sinks=%zu "
                     "nope=%u rot=%u kvw=%u\n",
                     w.num_heads, static_cast<int>(w.is_swa), w.engram_index,
                     static_cast<std::size_t>(w.attn_sinks.rows) *
                         w.attn_sinks.cols,
                     config_.NopeDim(), config_.rotary_dim,
                     config_.kv_row_width);
        std::fprintf(stderr,
                     "[hy4] draft layer types: wq_a=%s wq_b=%s wkv=%s wo=%s "
                     "gate_exps=%s up_exps=%s down_exps=%s shexp=%s eh=%s\n",
                     std::string(gufo::core::ToString(w.wq_a.type)).c_str(),
                     std::string(gufo::core::ToString(w.wq_b.type)).c_str(),
                     std::string(gufo::core::ToString(w.wkv_a_mqa.type)).c_str(),
                     std::string(gufo::core::ToString(w.wo.type)).c_str(),
                     std::string(gufo::core::ToString(w.ffn_gate_exps.type)).c_str(),
                     std::string(gufo::core::ToString(w.ffn_up_exps.type)).c_str(),
                     std::string(gufo::core::ToString(w.ffn_down_exps.type)).c_str(),
                     std::string(gufo::core::ToString(w.ffn_gate_shexp.type)).c_str(),
                     std::string(gufo::core::ToString(w.nextn_eh_proj.type)).c_str());
        d.nextn_eh_proj = UploadFull(w.nextn_eh_proj, "nextn_eh_proj");
        d.nextn_enorm = UploadFull(w.nextn_enorm, "nextn_enorm");
        d.nextn_hnorm = UploadFull(w.nextn_hnorm, "nextn_hnorm");
        d.nextn_shared_head_norm =
            UploadFull(w.nextn_shared_head_norm, "nextn_shared_head_norm");
        // The draft block is run densely: at the contexts the draft is useful
        // for (<= indexer_top_k keys) the indexer selects every pool anyway.
        d.owns_indexer = false;
        // Draft weights are BF16 in the checkpoint.  The draft only proposes
        // tokens (the target verifies them), so quantize it to Q8_0: the
        // decode GEMV/MoE kernels then run the same fast paths as the trunk.
        if (draft_q8) MirrorDraftLayerToQ8(d);
      }
      d.hc_attn_fn = UploadFull(w.hc_attn_fn, "hc_attn_fn");
      d.hc_attn_base = UploadFull(w.hc_attn_base, "hc_attn_base");
      d.hc_attn_scale = UploadFull(w.hc_attn_scale, "hc_attn_scale");
      d.hc_ffn_fn = UploadFull(w.hc_ffn_fn, "hc_ffn_fn");
      d.hc_ffn_base = UploadFull(w.hc_ffn_base, "hc_ffn_base");
      d.hc_ffn_scale = UploadFull(w.hc_ffn_scale, "hc_ffn_scale");
      if (((u + 1) % 8) == 0 || u + 1 == upload_idx.size()) {
        std::fprintf(stderr, "[hy4] loaded layer %u/%u\n", u + 1,
                     upload_idx.size());
      }
    }
    if (fast_upload_ != nullptr) {
      fast_upload_->Sync("weight upload drain");
      fast_upload_.reset();
    }
    upload_staging_.clear();
    upload_staging_.shrink_to_fit();
    const double upload_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      load_t0)
            .count();
    std::fprintf(stderr,
                 "[hy4] weights uploaded in %.2f s (%.2f GiB, %.0f MiB/s)\n",
                 upload_s,
                 static_cast<double>(weight_bytes_) / (1024.0 * 1024.0 * 1024.0),
                 upload_s > 0.0
                     ? static_cast<double>(weight_bytes_) /
                           (1024.0 * 1024.0 * upload_s)
                     : 0.0);
    // The weights are on the device; let the host copy go. The page cache
    // holding the model is memory the session pages cannot get, and those
    // pages need free, contiguous 2 MiB: made beside a full page cache,
    // each one costs a reclaim and a compaction, and a compaction next to
    // running work evicts the GPU queues. A rank then trails the other
    // for as long as its page pool keeps making pages, half a second each:
    // tens of minutes after its load.
    //
    // Letting the mapping's pages go is safe because the upload copies
    // through host memory (UploadMapped): the GPU never touched them, so
    // the driver's shared virtual memory has nothing to fault back in.
    // Only a device copy straight from the mapping registers the pages
    // that way, and letting go of those made the driver read the whole
    // model back (100-400 MB/s for tens of minutes). Whatever reads the
    // mapping later, the tokenizer's header, faults its pages in again.
    // Only the tensor data: the tokenizer, made after this, reads the header
    // and metadata ahead of it, and whatever reads the mapping later faults
    // its pages in again.
    const auto regions = reader_->GetMappedRegions();
    for (std::size_t s = 0; s < regions.size(); ++s) {
      const auto& region = regions[s];
      const std::uint64_t start =
          s < weights_->data_start.size() ? weights_->data_start[s] : 0;
      if (region.data != nullptr && region.size > start) {
        constexpr std::uint64_t kHostPage = 4096;
        const std::uint64_t first = start / kHostPage * kHostPage;
        (void)madvise(
            const_cast<std::uint8_t*>(static_cast<const std::uint8_t*>(
                            region.data) +
                        first),
            region.size - first, MADV_DONTNEED);
      }
      if (region.file_descriptor >= 0) {
        (void)posix_fadvise(region.file_descriptor, 0, 0,
                            POSIX_FADV_DONTNEED);
      }
    }
    if (!dfly_loaded_ && std::getenv("HY4_NO_DFLY") == nullptr) {
      if (const char* path = std::getenv("HY4_DFLY_MODEL")) {
        LoadDfly(path);
      }
    }
    if ((upload_mtp || dfly_loaded_) && draft_q8) {
      draft_head_ = MakeQ8Mirror(output_, "draft head q8");
      if (dfly_loaded_ && !draft_head_.empty()) {
        dfly_head_q4k_ = MakeQ4KFromQ8Mirror(draft_head_, "dfly head q4k");
      }
      Check(hipStreamSynchronize(nullptr), "draft head mirrors sync");
      std::fprintf(stderr, "[hy4] draft head: %s%s\n",
                   std::string(gufo::core::ToString(draft_head_.type)).c_str(),
                   (!dfly_head_q4k_.empty() &&
                    dfly_head_q4k_.type == GgmlType::kQ4_K)
                       ? " (dfly=Q4_K)"
                       : "");
    }
    BuildStep41HeadSketch();
  }

void Hy4Engine::Impl::AllocateScratch() {
    const std::uint32_t hc = config_.hc_mult;
    const std::uint32_t hidden = config_.hidden_size;
    const std::uint32_t max_heads = *std::max_element(config_.heads.begin(),
                                                       config_.heads.end());
    const std::uint32_t q_dim = max_heads * config_.key_length_mla;
    const std::uint32_t v_dim = max_heads * config_.value_length_mla;
    const std::uint32_t nope = config_.NopeDim();
    const std::uint32_t rot = config_.rotary_dim;
    const std::uint32_t kv_width = config_.kv_row_width;
    const std::uint32_t v_head = config_.value_length_mla;
    const std::uint32_t engram_rows =
        config_.engram_columns * config_.engram_head_dim;

    hc_state_ = NewDevice<float>(hc * hidden);
    hc_next_ = NewDevice<float>(hc * hidden);
    flat_norm_ = NewDevice<float>(hc * hidden);
    hc_mixes_ = NewDevice<float>(2 * hc);
    hc_pre_ = NewDevice<float>(hc);
    hc_post_ = NewDevice<float>(hc);
    cur_ = NewDevice<float>(hidden);
    norm_ = NewDevice<float>(hidden);
    qr_ = NewDevice<float>(config_.q_lora_rank);
    qr_norm_ = NewDevice<float>(config_.q_lora_rank);
    q_ = NewDevice<float>(q_dim);
    q_nope_ = NewDevice<float>(max_heads * nope);
    q_pe_ = NewDevice<float>(max_heads * rot);
    q_abs_ = NewDevice<float>(max_heads * kv_width);
    kv_ = NewDevice<float>(kv_width);
    attn_heads_ = NewDevice<float>(max_heads * config_.kv_lora_rank);
    attn_out_ = NewDevice<float>(v_dim);
    attn_gate_ = NewDevice<float>(v_dim);
    attn_proj_ = NewDevice<float>(v_dim);
    ffn_out_ = NewDevice<float>(hidden);
    router_logits_ = NewDevice<float>(config_.num_experts);
    selected_ = NewDevice<std::int32_t>(config_.experts_used);
    router_weights_ = NewDevice<float>(config_.experts_used);
    routed_in_ = NewDevice<float>(config_.expert_latent);
    expert_gate_ = NewDevice<float>(
        static_cast<std::size_t>(config_.experts_used) *
            plan_.experts.ff_count);
    expert_up_ = NewDevice<float>(
        static_cast<std::size_t>(config_.experts_used) *
            plan_.experts.ff_count);
    expert_mid_ = NewDevice<float>(
        static_cast<std::size_t>(config_.experts_used) *
            plan_.experts.ff_count);
    expert_down_ = NewDevice<float>(
        static_cast<std::size_t>(config_.experts_used) *
            config_.expert_latent);
    moe_latent_ = NewDevice<float>(config_.expert_latent);
    shared_gate_ = NewDevice<float>(config_.expert_ff);
    shared_up_ = NewDevice<float>(config_.expert_ff);
    shared_mid_ = NewDevice<float>(config_.expert_ff);
    shared_out_ = NewDevice<float>(hidden);
    dense_gate_ = NewDevice<float>(config_.dense_ff);
    dense_up_ = NewDevice<float>(config_.dense_ff);
    dense_mid_ = NewDevice<float>(config_.dense_ff);
    engram_rows_dev_ = NewDevice<float>(engram_rows);
    engram_valid_dev_ = NewDevice<float>(config_.engram_columns);
    engram_kv_dev_ = NewDevice<float>(hidden * (hc + 1));
    final_ = NewDevice<float>(hidden);
    final_norm_ = NewDevice<float>(hidden);
    logits_ = NewDevice<float>(config_.vocab_size);
    const std::uint32_t idx_width = config_.indexer_head_dim;
    const std::uint32_t max_pool = (context_ + config_.indexer_kpool - 1) /
                                   config_.indexer_kpool;
    scores_ = NewDevice<float>(
        static_cast<std::size_t>(max_heads) *
        std::max<std::uint32_t>(context_, 2048));
    idx_ik_ = NewDevice<float>(idx_width);
    idx_iv_ = NewDevice<float>(idx_width);
    idx_ig_ = NewDevice<float>(idx_width);
    idx_iq_ = NewDevice<float>(config_.indexer_heads * idx_width);
    idx_weights_ = NewDevice<float>(config_.indexer_heads);
    idx_scores_ = NewDevice<float>(std::max<std::uint32_t>(max_pool, 1));
    idx_selected_ = NewDevice<std::int32_t>(
        std::max<std::uint32_t>(config_.indexer_top_k / config_.indexer_kpool,
                                1));
    idx_used_ = NewDevice<std::uint8_t>(std::max<std::uint32_t>(max_pool, 1));
    idx_cells_ = NewDevice<std::int32_t>(config_.indexer_top_k + config_.indexer_kpool);
    const std::uint32_t B = scratch_chunk_tokens();
    b_tokens_ = NewDevice<std::int32_t>(B);
    b_rope_pos_ = NewDevice<std::uint32_t>(B);
    b_hc_state_ = NewDevice<float>(static_cast<std::size_t>(B) * hc * hidden);
    b_hc_next_ = NewDevice<float>(static_cast<std::size_t>(B) * hc * hidden);
    b_flat_ = NewDevice<float>(static_cast<std::size_t>(B) * hc * hidden);
    b_hc_mixes_ = NewDevice<float>(static_cast<std::size_t>(B) * 2 * hc);
    b_hc_pre_ = NewDevice<float>(static_cast<std::size_t>(B) * hc);
    b_hc_post_ = NewDevice<float>(static_cast<std::size_t>(B) * hc);
    b_cur_ = NewDevice<float>(static_cast<std::size_t>(B) * hidden);
    b_norm_ = NewDevice<float>(static_cast<std::size_t>(B) * hidden);
    b_qr_ = NewDevice<float>(static_cast<std::size_t>(B) * config_.q_lora_rank);
    b_qr_norm_ = NewDevice<float>(static_cast<std::size_t>(B) * config_.q_lora_rank);
    b_q_ = NewDevice<float>(static_cast<std::size_t>(B) * q_dim);
    b_q_nope_ = NewDevice<float>(static_cast<std::size_t>(B) * max_heads * nope);
    b_q_pe_ = NewDevice<float>(static_cast<std::size_t>(B) * max_heads * rot);
    b_q_abs_ = NewDevice<float>(static_cast<std::size_t>(B) * max_heads * kv_width);
    b_q_abs_half_ =
        NewDevice<__half>(static_cast<std::size_t>(B) * max_heads * kv_width);
    const std::uint64_t gemv_scratch_bytes = hy4_gemv_scratch_bytes();
    gemv_scratch_ = NewDevice<std::uint8_t>(gemv_scratch_bytes);
    Check(hipMemset(gemv_scratch_, 0, gemv_scratch_bytes),
          "gemv scratch zero");
    b_kv_ = NewDevice<float>(static_cast<std::size_t>(B) * kv_width);
    b_attn_heads_ = NewDevice<float>(
        static_cast<std::size_t>(B) * max_heads * config_.kv_lora_rank);
    b_attn_proj_ = NewDevice<float>(static_cast<std::size_t>(B) * v_dim);
    b_attn_gate_ = NewDevice<float>(static_cast<std::size_t>(B) * v_dim);
    b_attn_out_ = NewDevice<float>(static_cast<std::size_t>(B) * hidden);
    b_ffn_out_ = NewDevice<float>(static_cast<std::size_t>(B) * hidden);
    b_router_logits_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.num_experts);
    b_selected_ = NewDevice<std::int32_t>(
        static_cast<std::size_t>(B) * config_.experts_used);
    b_router_weights_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.experts_used);
    b_routed_in_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.expert_latent);
    b_expert_down_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.experts_used *
        config_.expert_latent);
    b_moe_latent_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.expert_latent);
    // Routed F16-WMMA scratch. The compact map pads every expert bucket to 16
    // rows; a 128-token tile map needs at most one entry per bucket plus one.
    const std::size_t moe_slots =
        static_cast<std::size_t>(B) * config_.experts_used;
    const std::size_t moe_compact =
        qrocm::RoutedCompactRows(moe_slots, config_.num_experts);
    moe_counts_ = NewDevice<std::uint32_t>(config_.num_experts);
    moe_pad_bounds_ = NewDevice<std::int32_t>(config_.num_experts + 1);
    moe_cursors_ = NewDevice<std::int32_t>(config_.num_experts + 1);
    moe_rows_token_ = NewDevice<std::int32_t>(moe_compact);
    moe_rows_slot_ = NewDevice<std::int32_t>(moe_compact);
    moe_tiles_ = NewDevice<std::int32_t>(
        std::max(moe_compact + config_.num_experts + 16,
                 static_cast<std::size_t>(64u * config_.experts_used +
                                          config_.num_experts + 16)));
    moe_x_half_ = NewDevice<__half>(
        static_cast<std::size_t>(B) * config_.expert_latent);
    moe_up_half_ = NewDevice<__half>(moe_slots * plan_.experts.ff_count);
    b_shared_gate_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.expert_ff);
    b_shared_up_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.expert_ff);
    b_shared_mid_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.expert_ff);
    // Step 30 Track 3 (arena 2): the NPU writes the shared-expert SwiGLU mid in
    // FP16 (`FinishShexpGateUp`) and consumes it in the same form for
    // `down_shexp`, so the co-executed path needs its own FP16 buffer beside
    // the FP32 one the GPU path fills.
    b_shared_mid_f16_ = NewDevice<__half>(
        static_cast<std::size_t>(B) * config_.expert_ff);
    b_shared_out_ = NewDevice<float>(static_cast<std::size_t>(B) * hidden);
    b_dense_gate_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.dense_ff);
    b_dense_up_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.dense_ff);
    b_dense_mid_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.dense_ff);
    b_engram_rows_ = NewDevice<float>(
        static_cast<std::size_t>(B) * engram_rows);
    b_engram_valid_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.engram_columns);
    b_engram_kv_ = NewDevice<float>(
        static_cast<std::size_t>(B) * hidden * (hc + 1));
    b_idx_ik_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.indexer_head_dim);
    b_idx_iv_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.indexer_head_dim);
    b_idx_ig_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.indexer_head_dim);
    b_idx_iq_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.indexer_heads *
        config_.indexer_head_dim);
    b_idx_weights_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.indexer_heads);
    b_scores_ = NewDevice<float>(
        static_cast<std::size_t>(kScoreTokens) * max_heads *
        std::max<std::uint32_t>(config_.sliding_window, 2048));
    // Masked indexer attention: per-token cell lists plus a dense key mask.
    const std::uint32_t mask_cells =
        std::max<std::uint32_t>(1, config_.indexer_top_k / config_.indexer_kpool -
                                      (config_.indexer_select_tail ? 1U : 0U)) *
            config_.indexer_kpool +
        config_.indexer_kpool;
    b_mask_cells_ = NewDevice<std::int32_t>(
        static_cast<std::size_t>(B) * mask_cells);
    b_cell_counts_ = NewDevice<std::uint32_t>(B);
    const std::uint32_t idx_max_pools = std::max<std::uint32_t>(
        1, config_.indexer_top_k / config_.indexer_kpool -
               (config_.indexer_select_tail ? 1U : 0U));
    b_idx_pool_counts_ = NewDevice<std::uint32_t>(B);
    b_idx_selected_batch_ =
        NewDevice<std::int32_t>(static_cast<std::size_t>(B) * idx_max_pools);
    b_key_mask_ = NewDevice<std::uint32_t>(
        static_cast<std::size_t>(B) * kMaskedKeyLimit);
    if (layers_.size() > config_.num_layers) {
      mtp_e_ = NewDevice<float>(hidden);
      mtp_en_ = NewDevice<float>(hidden);
      mtp_hn_ = NewDevice<float>(hidden);
      mtp_cat_ = NewDevice<float>(2 * hidden);
      draft_kv_ = NewDevice<__half>(
          static_cast<std::size_t>(context_) * config_.kv_row_width);
      spec_h_ = NewDevice<float>(hidden);
      // Rows the draft head never writes must read as zeros: an uninitialised
      // row produces an arbitrary attention score and swamps the softmax.
      Check(hipMemset(draft_kv_, 0,
                      static_cast<std::size_t>(context_) *
                          config_.kv_row_width * sizeof(__half)),
            "draft kv zero");
    }
    moe_gidx_ = NewDevice<std::int32_t>(
        static_cast<std::size_t>(config_.num_experts) * 256);
    moe_gcnt_ = NewDevice<std::uint32_t>(config_.num_experts);
  }

std::uint32_t Hy4Engine::Impl::MaxIndexerPools() const {
    return std::max<std::uint32_t>(
        1, context_ / std::max<std::uint32_t>(1, config_.indexer_kpool));
  }

std::uint32_t Hy4Engine::Impl::IndexerRingRows() const {
    const std::uint32_t kpool =
        std::max<std::uint32_t>(1, config_.indexer_kpool);
    // Sized for the widest pass a chunk may reach, not for chunk_tokens_:
    // the rows of a pass are pooled after it, so the ring has to hold every
    // row of an elastic chunk as well.
    const std::uint32_t rows = scratch_chunk_tokens() + kpool;
    return (rows + kpool - 1) / kpool * kpool;
  }

std::uint32_t Hy4Engine::Impl::scratch_chunk_tokens() const {
    if (chunk_tokens_ < 4096u) return chunk_tokens_;
    return std::min<std::uint32_t>(
        kMaxChunkTokens,
        std::max<std::uint32_t>(chunk_tokens_, kElasticChunkTokens));
  }

std::size_t Hy4Engine::Impl::RingRow(std::uint32_t pos) const {
    return pos % IndexerRingRows();
  }

std::size_t Hy4Engine::Impl::TokensBytes() const {
    return sizeof(std::uint64_t) +
           static_cast<std::size_t>(context_) * sizeof(std::int32_t);
  }

std::size_t Hy4Engine::Impl::KvBytesFor(std::uint32_t il) const {
    const std::uint32_t rows = layers_[il].is_swa ? SwaRows() : context_;
    return static_cast<std::size_t>(rows) * KvRowBytes(il);
  }

std::uint32_t Hy4Engine::Impl::ElasticChunkTokens() const {
    return std::min<std::uint32_t>(scratch_chunk_tokens(), SwaRows());
  }

std::size_t Hy4Engine::Impl::LayerCount() const { return run_layers_; }

bool Hy4Engine::Impl::LayerIsSwa(std::uint32_t layer) const {
    return layer < run_layers_ && layers_[layer].is_swa;
  }

bool Hy4Engine::Impl::LayerHasIndexer(std::uint32_t layer) const {
    return layer < run_layers_ && layers_[layer].owns_indexer;
  }

std::size_t Hy4Engine::Impl::KvRowBytes() const {
    return static_cast<std::size_t>(config_.kv_row_width) * sizeof(__half);
  }

bool Hy4Engine::Impl::Q8KvEnabled() const { return use_q8_kv_; }

bool Hy4Engine::Impl::SwaCheckpointTrimEnabled() const { return swa_checkpoint_trim_; }

bool Hy4Engine::Impl::LayerUsesQ8Kv(std::uint32_t layer) const {
    return use_q8_kv_ && layer < run_layers_ && !layers_[layer].is_swa;
  }

std::size_t Hy4Engine::Impl::KvRowBytes(std::uint32_t layer) const {
    return LayerUsesQ8Kv(layer)
               ? kQ8KvRowBytes
               : static_cast<std::size_t>(config_.kv_row_width) *
                     sizeof(__half);
  }

bool Hy4Engine::Impl::Q8KvGeometryOk() const {
    if (config_.kv_lora_rank != 512u || config_.rotary_dim != 64u ||
        config_.kv_row_width != 576u) {
      return false;
    }
    for (std::uint32_t il = 0; il < run_layers_ && il < layers_.size(); ++il) {
      if (layers_[il].is_swa) continue;
      if (layers_[il].heads != 16u && layers_[il].heads != 32u) return false;
    }
    return true;
  }

std::uint32_t Hy4Engine::Impl::SwaCheckpointRows() const {
    return static_cast<std::uint32_t>(std::min<std::size_t>(
        SwaRows(), std::max<std::size_t>(1, config_.sliding_window)));
  }

std::uint32_t Hy4Engine::Impl::SwaRows() const {
    const std::uint32_t chunk = std::max<std::uint32_t>(chunk_tokens_, 512);
    return std::max<std::uint32_t>(config_.sliding_window,
                                   chunk + config_.sliding_window - 1);
  }

std::size_t Hy4Engine::Impl::KvRows(std::uint32_t layer) const {
    return layers_[layer].is_swa ? SwaRows() : context_;
  }

std::size_t Hy4Engine::Impl::IndexerRowBytes() const {
    return static_cast<std::size_t>(config_.indexer_head_dim) * sizeof(float);
  }

std::size_t Hy4Engine::Impl::IndexerPoolRows() const { return MaxIndexerPools(); }

std::uint32_t Hy4Engine::Impl::IndexerRingRowCount() const { return IndexerRingRows(); }

std::size_t Hy4Engine::Impl::FixedStateBytes() const { return FixedStateBytesImpl(); }

std::size_t Hy4Engine::Impl::DemandStateBytes() const { return DemandStateBytesImpl(); }

std::uint32_t Hy4Engine::Impl::IndexerCellCapacity() const {
    const std::uint32_t kpool =
        std::max<std::uint32_t>(1, config_.indexer_kpool);
    const std::uint32_t max_pools = std::max<std::uint32_t>(
        1, config_.indexer_top_k / kpool -
               (config_.indexer_select_tail ? 1U : 0U));
    return max_pools * kpool + kpool;
  }

double Hy4Engine::Impl::EnsureIndexerScores(std::size_t bytes) {
    if (bytes <= b_idx_scores_batch_cap_) return 0.0;
    const auto alloc0 = std::chrono::steady_clock::now();
    if (b_idx_scores_batch_ != nullptr) {
      Check(hipFree(b_idx_scores_batch_), "free indexer scores");
    }
    constexpr std::size_t kScoresStep = std::size_t{256} << 20;
    const std::size_t room =
        Hy4FileExists("/tmp/hy4-scores-alloc-exact")
            ? bytes
            : (bytes + kScoresStep - 1) / kScoresStep * kScoresStep;
    Check(hipMalloc(&b_idx_scores_batch_, room), "alloc indexer scores");
    b_idx_scores_batch_cap_ = room;
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - alloc0)
        .count();
  }

void Hy4Engine::Impl::QuantizeX(const float* x, std::uint32_t cols) {
    const std::size_t bytes = qfn_mmq_q8_1_bytes(1, static_cast<int>(cols));
    if (bytes > x_q8_cap_) {
      if (x_q8_ != nullptr) Check(hipFree(x_q8_), "free q8 scratch");
      Check(hipMalloc(&x_q8_, bytes), "alloc q8 scratch");
      x_q8_cap_ = bytes;
    }
    if (qfn_mmq_quantize_q8_1(x, x_q8_, 1, static_cast<int>(cols), nullptr) != 0) {
      throw std::runtime_error("q8 activation quantize");
    }
  }

void Hy4Engine::Impl::NanProbe(std::uint32_t slot, const float* x, std::uint32_t n) {
    if (!layer_probes_) return;
    CheckKernel(hy4_check_finite(x, n, nan_flags_ + slot), "nan probe");
    if (FocusSlot(slot) != nullptr) {
      CheckKernel(hy4_check_finite_note(x, n, 0, FocusSlot(slot), 0,
                                        focus_maxabs_),
                  "nan probe focus");
    }
  }

void Hy4Engine::Impl::NanProbeHalf(std::uint32_t slot, const void* x, std::uint32_t n) {
    if (!layer_probes_) return;
    CheckKernel(hy4_check_finite_half(x, n, nan_flags_ + slot), "nan probe");
    if (FocusSlot(slot) != nullptr) {
      CheckKernel(hy4_check_finite_note(x, n, 1, FocusSlot(slot), 0,
                                        focus_maxabs_),
                  "nan probe focus");
    }
  }

std::uint32_t* Hy4Engine::Impl::FocusSlot(std::uint32_t slot) {
    const std::uint32_t layer = slot / kNanProbes;
    if (focus_ == nullptr || layer >= focus_index_.size() ||
        focus_index_[layer] < 0 ||
        ((focus_mask_ >> (slot % kNanProbes)) & 1u) == 0) {
      return nullptr;
    }
    return focus_ + (static_cast<std::size_t>(focus_index_[layer]) * kNanProbes +
                     slot % kNanProbes) * 3;
  }

std::uint32_t Hy4Engine::Impl::NanProbeRows(std::uint32_t count, std::uint32_t il,
                             std::uint32_t probe) const {
    static const bool all = [] {
      const char* mode = std::getenv("HY4_NAN_CHECK");
      return mode != nullptr && std::strcmp(mode, "all") == 0;
    }();
    return all || (il < focus_index_.size() && focus_index_[il] >= 0 &&
                   ((focus_mask_ >> probe) & 1u) != 0)
               ? count
               : 1;
  }

void Hy4Engine::Impl::DenseMatvec(const DeviceTensor& w, const float* x, float* out,
                   std::uint32_t rows, std::uint32_t cols) {
    if (w.type == GgmlType::kQ8_0) {
      if (std::getenv("HY4_SIMPLE_Q8") != nullptr || rows <= 16) {
        CheckKernel(hy4_q8_matvec(w.data, x, out, rows, cols), "q8 matvec");
      } else if (std::getenv("HY4_Q8_MMQ") == nullptr) {
        QuantizeX(x, cols);
        if (qfn_mmq_q8_0_dense_vec_preq(w.data, nullptr, x_q8_, out,
                                        static_cast<int>(rows), 1,
                                        static_cast<int>(cols), nullptr) != 0) {
          throw std::runtime_error("q8 dense matvec (mmvq)");
        }
      } else if (qfn_mmq_q8_0_dense(w.data, x, out, static_cast<int>(rows), 1,
                                    static_cast<int>(cols), nullptr) != 0) {
        throw std::runtime_error("q8 dense matvec");
      }
    } else if (hy4_dense_matvec_coalesced(w.data, TypeCode(w.type), x, out,
                                          rows, cols) != 0) {
      // Wide BF16/F16/F32 projection: one block per row reads coalesced.
    } else {
      CheckKernel(hy4_dense_matvec(w.data, TypeCode(w.type), x, out, rows, cols),
                  "dense matvec");
    }
  }

void Hy4Engine::Impl::RunIndexer(const DeviceLayer& l, std::uint32_t il,
                  std::uint32_t pos) {
    IndexerState& st = current_->indexers[il];
    const std::uint32_t hidden = config_.hidden_size;
    const std::uint32_t width = config_.indexer_head_dim;
    const std::uint32_t heads = config_.indexer_heads;
    const std::uint32_t kpool = config_.indexer_kpool;
    const std::uint32_t rot = config_.rotary_dim;
    const float theta = config_.RopeThetaFor(il);

    DenseMatvec(l.indexer_attn_k, norm_, idx_ik_, width, hidden);
    if (!NoStep9() && !NoStep9Idx() && width == 128u &&
        l.indexer_kpool_value.type == GgmlType::kQ8_0 &&
        l.indexer_kpool_gate.type == GgmlType::kQ8_0) {
      CheckKernel(hy4_indexer_kv_fused_q8(
                      idx_ik_, l.indexer_k_norm.as<float>(),
                      l.indexer_kpool_value.data, l.indexer_kpool_gate.data,
                      idx_iv_, idx_ig_, nullptr, nullptr, 1u, width,
                      config_.rms_eps),
                  "indexer kv fused q8");
    } else {
      CheckKernel(hy4_rms_norm(idx_ik_, l.indexer_k_norm.as<float>(), idx_ik_, 1,
                               width, config_.rms_eps),
                  "indexer k norm");
      DenseMatvec(l.indexer_kpool_value, idx_ik_, idx_iv_, width, width);
      DenseMatvec(l.indexer_kpool_gate, idx_ik_, idx_ig_, width, width);
    }
    Check(hipMemcpy(st.iv + RingRow(pos) * width, idx_iv_,
                    width * sizeof(float), hipMemcpyDeviceToDevice),
          "indexer iv store");
    Check(hipMemcpy(st.ig + RingRow(pos) * width, idx_ig_,
                    width * sizeof(float), hipMemcpyDeviceToDevice),
          "indexer ig store");

    DenseMatvec(l.indexer_attn_q_b, qr_norm_, idx_iq_, heads * width,
                config_.q_lora_rank);
    RopeTailTokens(*current_, idx_iq_, 1, heads, width, rot, pos, theta,
                   "indexer q rope");
    DenseMatvec(l.indexer_proj, norm_, idx_weights_, heads, hidden);

    const std::uint32_t group_start = pos - (pos % kpool);
    if ((pos % kpool) == kpool - 1) {
      const std::uint32_t pool_row = st.pool_count;
      IndexerPoolOne(*current_, st.iv + RingRow(group_start) * width,
                     st.ig + RingRow(group_start) * width,
                     l.indexer_kpool_ape.as<float>(),
                     l.indexer_kpool_norm.as<float>(),
                     st.pool + static_cast<std::size_t>(pool_row) * width,
                     group_start, kpool, width, rot, theta, config_.rms_eps,
                     "indexer pool");
      ++st.pool_count;
    }

    const std::uint32_t n_pool = st.pool_count;
    const std::uint32_t max_pools = std::max<std::uint32_t>(
        1, config_.indexer_top_k / kpool -
               (config_.indexer_select_tail ? 1U : 0U));
    const std::uint32_t n_top = std::min(n_pool, max_pools);
    const std::uint32_t max_cells =
        max_pools * kpool + kpool;
    if (n_top > 0) {
      CheckKernel(hy4_indexer_scores(
                      idx_iq_, idx_weights_, st.pool, n_pool, heads, width,
                      1.0F / std::sqrt(static_cast<float>(width * heads)),
                      idx_scores_),
                  "indexer scores");
      CheckKernel(hy4_indexer_topk(idx_scores_, idx_used_, idx_selected_,
                                   n_pool, n_top),
                  "indexer topk");
    }
    CheckKernel(hy4_indexer_cells(idx_selected_, n_top, kpool, group_start, pos,
                                  idx_cells_, max_cells),
                "indexer cells");
    CheckKernel(
        (LayerUsesQ8Kv(il) ? hy4_mla_attention_cells_q8kv_buf
                           : hy4_mla_attention_cells_f16_buf)(
            q_abs_, current_->kv_cache[il], l.attn_sinks.as<float>(), 1,
            max_cells, idx_cells_, l.heads, config_.kv_row_width,
            config_.kv_lora_rank,
            1.0F / std::sqrt(static_cast<float>(config_.key_length_mla)),
            attn_heads_, scores_),
        "indexed mla attention");
    CaptureDflySelection(*current_, il, idx_cells_, true);
  }

const DeviceTensor& Hy4Engine::Impl::RouterFor(const DeviceLayer& l,
                                 std::uint32_t tokens) const {
    if (tokens >= 64 && !l.router_f32.empty() &&
        (std::getenv("HY4_F32_ROUTER") != nullptr ||
         Hy4FileExists("/tmp/hy4-f32-router"))) {
      return l.router_f32;
    }
    return l.router;
  }

const void* Hy4Engine::Impl::QuantizeOnce(const float* x, void** buffer, std::size_t* capacity,
                           std::uint32_t tokens, std::uint32_t cols) {
    if (q8_hoist_off_ || !w8a8_enabled_ || tokens < 64) {
      return nullptr;
    }
    const std::size_t bytes = qrocm::Q8TiledBytes(tokens, cols);
    if (bytes > *capacity) {
      if (*buffer != nullptr) {
        Check(hipFree(*buffer), "free tiled q8");
      }
      Check(hipMalloc(buffer, bytes), "alloc tiled q8");
      *capacity = bytes;
    }
    qrocm::QuantizeQ8Tiled(x, *buffer, tokens, cols, nullptr);
    return *buffer;
  }

void* Hy4Engine::Impl::EnsureFp16Buf(void** buffer, std::size_t* capacity,
                      std::size_t elements) {
    const std::size_t bytes = elements * sizeof(__half);
    if (bytes > *capacity) {
      DestroyDflyGraphs();
      if (*buffer != nullptr) {
        Check(hipFree(*buffer), "free hoisted f16");
      }
      Check(hipMalloc(buffer, bytes), "alloc hoisted f16");
      *capacity = bytes;
    }
    return *buffer;
  }

Hy4Engine::Impl::PinnedEngramSlot& Hy4Engine::Impl::AcquirePinnedEngramSlot(std::uint32_t gen,
                                            std::size_t slot_idx,
                                            std::size_t n_rows,
                                            std::size_t n_valid) {
    auto& vec = eng_pinned_[gen & 1u];
    if (slot_idx >= vec.size()) vec.resize(slot_idx + 1u);
    PinnedEngramSlot& s = vec[slot_idx];
    if (s.ev != nullptr) {
      Check(hipEventSynchronize(s.ev), "sync engram pinned slot");
    } else {
      Check(hipEventCreateWithFlags(&s.ev, hipEventDisableTiming),
            "create engram pinned event");
    }
    if (n_rows > s.rows_cap) {
      if (s.rows != nullptr) Check(hipHostFree(s.rows), "free engram pin rows");
      Check(hipHostMalloc(&s.rows, n_rows * sizeof(float)),
            "alloc engram pin rows");
      s.rows_cap = n_rows;
    }
    if (n_valid > s.valid_cap) {
      if (s.valid != nullptr)
        Check(hipHostFree(s.valid), "free engram pin valid");
      Check(hipHostMalloc(&s.valid, n_valid * sizeof(float)),
            "alloc engram pin valid");
      s.valid_cap = n_valid;
    }
    return s;
  }

void Hy4Engine::Impl::UploadEngramPrefetch(const EngramPrefetch& pf) {
    if (pf.pinned_rows != nullptr && pf.pinned_valid != nullptr) {
      Check(hipMemcpyAsync(b_engram_rows_, pf.pinned_rows,
                           pf.rows_count * sizeof(float),
                           hipMemcpyHostToDevice, nullptr),
            "engram pinned rows async");
      Check(hipMemcpyAsync(b_engram_valid_, pf.pinned_valid,
                           pf.valid_count * sizeof(float),
                           hipMemcpyHostToDevice, nullptr),
            "engram pinned valid async");
      if (pf.upload_ev != nullptr) {
        Check(hipEventRecord(pf.upload_ev, nullptr), "engram upload event");
      }
    } else {
      Check(hipMemcpy(b_engram_rows_, pf.rows.data(),
                      pf.rows.size() * sizeof(float), hipMemcpyHostToDevice),
            "engram rows");
      Check(hipMemcpy(b_engram_valid_, pf.valid.data(),
                      pf.valid.size() * sizeof(float), hipMemcpyHostToDevice),
            "engram valid");
    }
  }

const void* Hy4Engine::Impl::ConvertFp16Once(const float* x, void** buffer,
                                std::size_t* capacity, std::uint32_t tokens,
                                std::uint32_t cols) {
    if (!up16_enabled_ || tokens < 9 || cols % 256 != 0) {
      return nullptr;
    }
    const std::size_t bytes =
        static_cast<std::size_t>(tokens) * cols * sizeof(__half);
    if (bytes > *capacity) {
      if (*buffer != nullptr) {
        Check(hipFree(*buffer), "free hoisted f16");
      }
      Check(hipMalloc(buffer, bytes), "alloc hoisted f16");
      *capacity = bytes;
    }
    gufo::hip::LaunchFloatToFp16(
        x, *buffer, static_cast<std::size_t>(tokens) * cols, nullptr);
    return *buffer;
  }

void Hy4Engine::Impl::EnsureExpertMid(std::size_t elems) {
    if (elems <= b_expert_mid_cap_) return;
    if (b_expert_mid_ != nullptr) {
      Check(hipFree(b_expert_mid_), "free expert mid");
    }
    Check(hipMalloc(&b_expert_mid_, elems * sizeof(float)), "alloc expert mid");
    b_expert_mid_cap_ = elems;
  }

void Hy4Engine::Impl::EnsureExpertGateUp(std::size_t elems) {
    if (elems <= b_expert_gate_up_cap_) return;
    if (b_expert_gate_ != nullptr) {
      Check(hipFree(b_expert_gate_), "free expert gate");
    }
    if (b_expert_up_ != nullptr) {
      Check(hipFree(b_expert_up_), "free expert up");
    }
    Check(hipMalloc(&b_expert_gate_, elems * sizeof(float)),
          "alloc expert gate");
    Check(hipMalloc(&b_expert_up_, elems * sizeof(float)), "alloc expert up");
    b_expert_gate_up_cap_ = elems;
  }

DeviceTensor Hy4Engine::Impl::MaybeMirrorF32AsQ8(DeviceTensor w, std::uint32_t rows,
                                  std::uint32_t tokens, std::uint32_t cols) {
    if (w.type == GgmlType::kF32 && rows >= 64 && rows <= 16384 &&
        tokens >= 64 && cols <= 16384 && cols % 32 == 0) {
      void* mirror = nullptr;
      auto it = f32_q8_cache_.find(w.data);
      if (it == f32_q8_cache_.end()) {
        const std::size_t bytes =
            static_cast<std::size_t>(rows) * cols / 32 * 34;
        Check(hipMalloc(&mirror, bytes), "f32 mirror alloc");
        CheckKernel(hy4_f32_to_q8_0(static_cast<const float*>(w.data), mirror,
                                    static_cast<std::uint64_t>(rows) * cols,
                                    nullptr),
                    "f32 mirror quantize");
        f32_q8_cache_.emplace(w.data, mirror);
      } else {
        mirror = it->second;
      }
      w.data = mirror;
      w.type = GgmlType::kQ8_0;
    }
    return w;
  }

void Hy4Engine::Impl::DenseMatmulN(const DeviceTensor& w_in, const float* x, float* out,
                    std::uint32_t rows, std::uint32_t tokens,
                    std::uint32_t cols, const void* x_q8t,
                    const void* x_f16,
                    hipStream_t stream) {
    // F32 projections that only rank or mix values (the MoE router) do not
    // need the three-pass f32 emulation.  Mirror them once as Q8_0 blocks and
    // let the W8A8 path run, which is several times faster at these shapes.
    DeviceTensor w = MaybeMirrorF32AsQ8(w_in, rows, tokens, cols);
    if (std::getenv("HY4_TRACE_MM") != nullptr) {
      std::fprintf(stderr, "[mm] rows=%u tokens=%u cols=%u type=%s\n", rows,
                   tokens, cols,
                   std::string(gufo::core::ToString(w.type)).c_str());
    }
    // 1-16 token decode/verify projections: one lane decodes each weight
    // once and contracts it with every token's FP32 activation.  The MMQ
    // dense path used above is tuned for wider prefill tiles.
    const bool use_gemv_dense =
        x != nullptr && tokens > 0 &&
        (tokens <= 8 ||
         (tokens <= 16 && rows <= 256 && !NoStep9() && !NoStep9Idx())) &&
        !(rows >= 32768 && tokens >= 4) &&
        std::getenv("HY4_NO_GEMV_DENSE") == nullptr &&
        !Hy4FileExists("/tmp/hy4-no-gemv-dense");
    if (use_gemv_dense &&
        (w.type == GgmlType::kQ8_0 || w.type == GgmlType::kQ4_K ||
         w.type == GgmlType::kQ6_K) &&
        hy4_gemv(static_cast<int>(w.type), w.data, x, out, rows, cols, tokens,
                 gemv_scratch_, stream) == 0) {
      return;
    }
    const bool trace_mm2 = Hy4FileExists("/tmp/hy4-trace-mm2");
    const bool small_f16 = Hy4FileExists("/tmp/hy4-f16-dense-small");
    const std::uint32_t mid_min_rows =
        Hy4FileExists("/tmp/hy4-no-f16-small")
            ? 1536u
            : (step5b_idx_prep_opt_ ? 128u : 512u);
    const bool f16_mid_batch =
        tokens >= 9 && tokens <= 128 && rows >= mid_min_rows &&
        !Hy4FileExists("/tmp/hy4-no-f16-dense-mid");
    const bool use_f16_dense =
        (f16_mid_batch ||
         ((tokens >= 64 || (small_f16 && tokens >= 2)) &&
          (std::getenv("HY4_F16_DENSE") != nullptr ||
           Hy4FileExists("/tmp/hy4-f16-dense") || small_f16))) &&
        std::getenv("HY4_NO_F16_DENSE") == nullptr;
    const auto mm2_start = std::chrono::steady_clock::now();
    if (use_f16_dense &&
        (w.type == GgmlType::kQ8_0 || w.type == GgmlType::kQ4_K ||
         w.type == GgmlType::kQ6_K) &&
        rows % 16 == 0 && cols % 256 == 0) {
      const void* x_in = x_f16 != nullptr ? x_f16 : static_cast<const void*>(x);
      const std::uint32_t io_mode = x_f16 != nullptr ? 1u : 0u;
      if (hy4_f16_dense(static_cast<int>(w.type), w.data, x_in, out, rows,
                        tokens, cols, 1, io_mode, stream) == 0) {
        if (trace_mm2 && stream == nullptr) {
          Check(hipStreamSynchronize(nullptr), "mm2 trace sync");
          std::fprintf(stderr,
                       "[mm2] rows=%u tokens=%u cols=%u type=%d f16=1 ms=%.3f\n",
                       rows, tokens, cols, static_cast<int>(w.type),
                       std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - mm2_start)
                           .count());
        }
        return;
      }
    }
    if (stream != nullptr) {
      if ((w.type == GgmlType::kQ4_K || w.type == GgmlType::kQ6_K) &&
          hy4_f16_dense(static_cast<int>(w.type), w.data, x, out, rows, tokens,
                        cols, 1u, 0u, stream) == 0) {
        return;
      }
      throw std::runtime_error("DenseMatmulN non-null stream fallback");
    }
    const bool use_up16 =
        (tokens >= 9 || (x == nullptr && x_f16 != nullptr && tokens >= 1)) &&
        cols % 256 == 0 &&
        (w.type == GgmlType::kQ8_0 || w.type == GgmlType::kQ4_K ||
         w.type == GgmlType::kQ6_K) &&
        (x == nullptr || (std::getenv("HY4_NO_UP16_DENSE") == nullptr &&
                          !Hy4FileExists("/tmp/hy4-no-up16-dense")));
    if (use_up16) {
      const void* xf = x_f16;
      if (xf == nullptr) {
        const std::size_t bytes =
            static_cast<std::size_t>(tokens) * cols * sizeof(__half);
        if (bytes > dense_x_f16_cap_) {
          if (dense_x_f16_ != nullptr) {
            Check(hipFree(dense_x_f16_), "free dense f16");
          }
          Check(hipMalloc(&dense_x_f16_, bytes), "alloc dense f16");
          dense_x_f16_cap_ = bytes;
        }
        gufo::hip::LaunchFloatToFp16(
            x, dense_x_f16_, static_cast<std::size_t>(tokens) * cols, nullptr);
        xf = dense_x_f16_;
      }
      gufo::hip::LaunchBatchedQuantGEMMFp16(w.type, w.data, xf, out, tokens,
                                            rows, cols, nullptr);
      return;
    }
    if (trace_mm2) {
      std::fprintf(stderr,
                   "[mm2] rows=%u tokens=%u cols=%u type=%d f16=0\n", rows,
                   tokens, cols, static_cast<int>(w.type));
    }
    if (w.type == GgmlType::kQ4_K || w.type == GgmlType::kQ6_K) {
      // Step 30 Track 1B: a Q4_K mirror that missed the GEMV, FP16-tile and
      // upcast routes above still needs a real dense launch. `TypeCode()` only
      // names the F32/F16/BF16/Q8_0 kernels, so route the block format through
      // the FP16-input dense kernel (io = 0: FP32 in and out) instead of
      // letting the type code raise "unsupported dense format".
      if (hy4_f16_dense(static_cast<int>(w.type), w.data, x, out, rows, tokens,
                        cols, 1u, 0u, nullptr) != 0) {
        std::fprintf(stderr,
                     "[hy4] dense matmul failed type=%s rows=%u tokens=%u "
                     "cols=%u\n",
                     std::string(gufo::core::ToString(w.type)).c_str(), rows,
                     tokens, cols);
        throw std::runtime_error("dense matmul");
      }
    } else if (w.type == GgmlType::kQ8_0) {
      if (w8a8_enabled_ && tokens >= 64 && rows <= 16384 &&
          cols <= 16384) {
        const void* x_tiled = x_q8t;
        if (x_tiled == nullptr) {
          const std::size_t bytes = qrocm::Q8TiledBytes(tokens, cols);
          if (bytes > dense_x_q8t_cap_) {
            if (dense_x_q8t_ != nullptr) {
              Check(hipFree(dense_x_q8t_), "free tiled q8");
            }
            Check(hipMalloc(&dense_x_q8t_, bytes), "alloc tiled q8");
            dense_x_q8t_cap_ = bytes;
          }
          qrocm::QuantizeQ8Tiled(x, dense_x_q8t_, tokens, cols, nullptr);
          x_tiled = dense_x_q8t_;
        }
        if (qrocm::W8A8Gemm(w.data, x_tiled, out, tokens, rows, cols,
                            nullptr)) {
          return;
        }
      }
      if (qfn_mmq_q8_0_dense(w.data, x, out, static_cast<int>(rows),
                             static_cast<int>(tokens), static_cast<int>(cols),
                             nullptr) != 0) {
        throw std::runtime_error("q8 dense matmul");
      }
    } else if (w.type == GgmlType::kF32 && tokens >= 64 && rows <= 1024 &&
               hy4_attn_gemm_f32(x, static_cast<const float*>(w.data), out, tokens,
                                 rows, cols, rows >= 8,
                                 nullptr) != 0) {
      // Wide F32 projections (hc mixes, router) as one tiled GEMM.
    } else if (w.type == GgmlType::kF32 && step5b_f32_proj_fast_ &&
               tokens < 64 && rows <= 64 &&
               hy4_dense_matmul_f32_small(static_cast<const float*>(w.data), x,
                                          out, rows, tokens, cols) != 0) {
      // Small-row F32 projections (indexer.proj, hc mixes, small routers).
    } else if (hy4_dense_matmul_coalesced(w.data, TypeCode(w.type), x, out,
                                          rows, tokens, cols) != 0) {
      // Warp-per-row tiled kernel: reads each weight once for all T tokens.
    } else if (hy4_dense_matmul(w.data, TypeCode(w.type), x, out, rows, tokens,
                                cols) == 0) {
      std::fprintf(stderr,
                   "[hy4] dense matmul failed type=%s rows=%u tokens=%u cols=%u\n",
                   std::string(gufo::core::ToString(w.type)).c_str(), rows,
                   tokens, cols);
      throw std::runtime_error("dense matmul");
    }
  }

const DeviceTensor& Hy4Engine::Impl::TargetHead() const {
    if (!draft_head_.empty() &&
        (std::getenv("HY4_Q8_OUTPUT_HEAD") != nullptr ||
         Hy4FileExists("/tmp/hy4-q8-output-head"))) {
      return draft_head_;
    }
    return output_;
  }

void Hy4Engine::Impl::BuildStep41HeadSketch() {
    if (!Step41HeadScreenEnabled()) return;
    if (head_sketch_ != nullptr) {
      (void)hipFree(head_sketch_);
      head_sketch_ = nullptr;
    }
    if (head_screen_scratch_ != nullptr) {
      (void)hipFree(head_screen_scratch_);
      head_screen_scratch_ = nullptr;
    }
    head_sketch_bytes_ = 0;
    head_screen_scratch_bytes_ = 0;
    head_sketch_w_ptr_ = nullptr;
    head_sketch_rows_ = 0;
    head_sketch_cols_ = 0;
    const DeviceTensor& head = TargetHead();
    if (head.type != GgmlType::kQ8_0 || head.empty() ||
        config_.hidden_size < 64u || (config_.hidden_size % 64u) != 0u) {
      return;
    }
    const std::uint32_t cols = config_.hidden_size;
    std::uint32_t sketch_rows = config_.vocab_size;
    const void* sketch_w = head.data;
    if (comm_ && comm_->world_size() == 2 &&
        (config_.vocab_size % 2u == 0u) &&
        !Hy4FileExists("/tmp/hy4-no-tp-head")) {
      sketch_rows = config_.vocab_size / 2u;
      sketch_w = static_cast<const char*>(head.data) +
                 static_cast<std::size_t>(rank_) * sketch_rows *
                     RowBytes(head.type, cols);
    }
    const std::size_t sb =
        hy4_head_sketch_bytes(static_cast<int>(GgmlType::kQ8_0), sketch_rows,
                              cols);
    const std::size_t scb = hy4_head_screen_scratch_bytes(sketch_rows, cols);
    if (sb == 0 || scb == 0) return;
    void* sketch = nullptr;
    void* scratch = nullptr;
    if (hipMalloc(&sketch, sb) != hipSuccess ||
        hipMalloc(&scratch, scb) != hipSuccess) {
      if (sketch != nullptr) (void)hipFree(sketch);
      if (scratch != nullptr) (void)hipFree(scratch);
      (void)hipGetLastError();
      std::fprintf(stderr,
                   "[hy4] step41 head_screen: alloc failed (rows=%u cols=%u)\n",
                   sketch_rows, cols);
      return;
    }
    const int rc = hy4_head_sketch_build(
        static_cast<int>(GgmlType::kQ8_0), sketch_w, sketch_rows, cols, sketch,
        nullptr);
    const hipError_t sync_err = hipStreamSynchronize(nullptr);
    if (rc != 0 || sync_err != hipSuccess) {
      (void)hipFree(sketch);
      (void)hipFree(scratch);
      (void)hipGetLastError();
      std::fprintf(stderr,
                   "[hy4] step41 head_screen: build failed (rc=%d sync=%s)\n",
                   rc, hipGetErrorString(sync_err));
      return;
    }
    head_sketch_ = sketch;
    head_sketch_bytes_ = sb;
    head_screen_scratch_ = scratch;
    head_screen_scratch_bytes_ = scb;
    head_sketch_w_ptr_ = sketch_w;
    head_sketch_rows_ = sketch_rows;
    head_sketch_cols_ = cols;
    std::fprintf(stderr,
                 "[hy4] step41 head_screen: rows=%u cols=%u sketch_mib=%.1f "
                 "scratch_mib=%.2f\n",
                 sketch_rows, cols,
                 static_cast<double>(sb) / (1024.0 * 1024.0),
                 static_cast<double>(scb) / (1024.0 * 1024.0));
  }

void Hy4Engine::Impl::EnsureHeadTpScratch(std::uint32_t rows) {
    if (rows <= head_tp_cap_) return;
    DestroyDflyGraphs();
    if (head_argmax_idx_ != nullptr) {
      Check(hipFree(head_argmax_idx_), "free head argmax idx");
    }
    if (head_argmax_val_ != nullptr) {
      Check(hipFree(head_argmax_val_), "free head argmax val");
    }
    if (head_tp_buf_ != nullptr) {
      Check(hipFree(head_tp_buf_), "free head tp buf");
    }
    const std::size_t alloc_rows =
        std::max<std::uint32_t>(rows, kMaxBatchVerifyRows);
    Check(hipMalloc(&head_argmax_idx_, alloc_rows * sizeof(std::int32_t)),
          "alloc head argmax idx");
    Check(hipMalloc(&head_argmax_val_, alloc_rows * sizeof(float)),
          "alloc head argmax val");
    Check(hipMalloc(&head_tp_buf_, (16 * alloc_rows + 32) * sizeof(float)),
          "alloc head tp buf");
    head_tp_cap_ = static_cast<std::uint32_t>(alloc_rows);
  }

void Hy4Engine::Impl::EnsureTreeScratch() {
    if (tree_meta_dev_ != nullptr) return;
    std::uint32_t n_idx = 0u;
    for (std::uint32_t il = 0u; il < run_layers_; ++il) {
      if (layers_[il].owns_indexer) ++n_idx;
    }
    tree_idx_layers_ = n_idx;
    const std::uint32_t idx_w = std::max<std::uint32_t>(1u, config_.indexer_head_dim);
    if (n_idx > 0u) {
      const std::size_t elems =
          static_cast<std::size_t>(n_idx) * kMaxTreeNodes * idx_w;
      tree_idx_iv_ = NewDevice<float>(elems);
      tree_idx_ig_ = NewDevice<float>(elems);
    }
    tree_meta_dev_ = NewDevice<Hy4IdxTreeMeta>(1);
    tree_q_pos_dev_ = NewDevice<std::int32_t>(kMaxTreeNodes);
    tree_anc_dev_ = NewDevice<std::uint64_t>(kMaxTreeNodes);
    tree_top2_idx1_ = NewDevice<std::int32_t>(kMaxTreeNodes);
    tree_top2_idx2_ = NewDevice<std::int32_t>(kMaxTreeNodes);
    tree_top2_val1_ = NewDevice<float>(kMaxTreeNodes);
    tree_top2_val2_ = NewDevice<float>(kMaxTreeNodes);
    // Step 30 Track 2: single-GPU sampled tree scratch, s-major like the
    // `hy4_head_top4` single-GPU output.
    tree_top4_idx_ = NewDevice<std::int32_t>(4u * kMaxTreeNodes);
    tree_top4_val_ = NewDevice<float>(4u * kMaxTreeNodes);
    Check(hipHostMalloc(&dfly_tree_pinned_,
                        (16u * kMaxTreeFrontier + kMaxTreeFrontier + 64u) *
                            sizeof(float)),
          "alloc dfly tree pinned");
    // Step 30 Track 2: at k == 1 (`na == 1`) the fused TP2 head packet carries
    // 16 floats (two Top-4 shards) plus at most 32 control words, and it is
    // staged in this pinned buffer before the host merge.
    static_assert(16u + 32u <=
                      16u * kMaxTreeFrontier + kMaxTreeFrontier + 64u,
                  "sampled Top-4 packet must fit the DFly2 tree pinned buffer");
    static_assert(16u * kMaxTreeFrontier + kMaxTreeFrontier + 32u <=
                      16u * kMaxTreeFrontier + kMaxTreeFrontier + 64u,
                  "Step 39 local slot packet must fit the tree pinned buffer");
    Check(hipHostMalloc(&dfly_prev_pinned_,
                        kMaxTreeFrontier * sizeof(std::int32_t)),
          "alloc dfly prev pinned");
  }

void Hy4Engine::Impl::EnsureBatchTreeScratch() {
    EnsureTreeScratch();
    if (batch_tree_meta_dev_ != nullptr) return;
    const std::uint32_t idx_w =
        std::max<std::uint32_t>(1u, config_.indexer_head_dim);
    if (tree_idx_layers_ > 0u) {
      const std::size_t elems =
          static_cast<std::size_t>(kMaxBatchTreeSessions) * tree_idx_layers_ *
          kMaxTreeNodes * idx_w;
      batch_tree_idx_iv_ = NewDevice<float>(elems);
      batch_tree_idx_ig_ = NewDevice<float>(elems);
    }
    batch_tree_meta_dev_ = NewDevice<Hy4IdxTreeMeta>(kMaxBatchTreeSessions);
    batch_tree_q_pos_dev_ = NewDevice<std::int32_t>(kMaxBatchVerifyRows);
    batch_tree_anc_dev_ = NewDevice<std::uint64_t>(kMaxBatchVerifyRows);
  }

bool Hy4Engine::Impl::Top2HostBetter(float av, std::int32_t ai, float bv,
                             std::int32_t bi) {
    if (bi < 0) return ai >= 0;
    if (ai < 0) return false;
    return av > bv || (av == bv && ai < bi);
  }

void Hy4Engine::Impl::Top2HostMerge(float& v1, std::int32_t& i1, float& v2,
                            std::int32_t& i2, float cv, std::int32_t ci) {
    if (ci < 0 || ci == i1) return;
    if (Top2HostBetter(cv, ci, v1, i1)) {
      v2 = v1;
      i2 = i1;
      v1 = cv;
      i1 = ci;
    } else if (ci != i2 && Top2HostBetter(cv, ci, v2, i2)) {
      v2 = cv;
      i2 = ci;
    }
  }

bool Hy4Engine::Impl::HeadTop2Supports(GgmlType type, std::uint32_t rows,
                               std::uint32_t tokens, std::uint32_t cols) {
    if (rows == 0u || tokens == 0u || tokens > 16u || cols == 0u) {
      return false;
    }
    if (type == GgmlType::kBF16 || type == GgmlType::kF16) {
      if ((cols % 64u) != 0u) return false;
    } else if (type == GgmlType::kQ8_0 || type == GgmlType::kQ4_K ||
               type == GgmlType::kQ6_K) {
      if ((cols % 256u) != 0u) return false;
    } else {
      return false;
    }
    const std::uint32_t row_tile =
        (type == GgmlType::kQ4_K && tokens <= 6u) ? 32u : 64u;
    const std::uint32_t blocks = (rows + row_tile - 1u) / row_tile;
    return blocks > 0u && blocks <= 4096u;
  }

void Hy4Engine::Impl::HeadTop2Rows(const DeviceTensor& head, const float* x,
                    float* logits_buf, std::uint32_t head_rows,
                    std::uint32_t rows, std::uint32_t hidden,
                    std::int32_t* out_idx1_host, float* out_val1_host,
                    std::int32_t* out_idx2_host, float* out_val2_host,
                    bool allow_tp_shard) {
    const bool tp_shard = allow_tp_shard && comm_ &&
                          comm_->world_size() == 2 && (head_rows % 2 == 0) &&
                          HeadTop2Supports(head.type, head_rows / 2u, rows,
                                           hidden) &&
                          !Hy4FileExists("/tmp/hy4-no-tp-head");
    if (tp_shard) {
      EnsureHeadTpScratch(rows);
      const std::uint32_t local_rows = head_rows / 2u;
      const std::size_t row_bytes = RowBytes(head.type, hidden);
      DeviceTensor local = head;
      local.data = static_cast<char*>(head.data) +
                   static_cast<std::size_t>(rank_) * local_rows * row_bytes;
      local.rows = local_rows;
      if (hy4_head_top2(static_cast<int>(local.type), local.data, x, local_rows,
                        rows, hidden, nullptr, nullptr, nullptr, nullptr,
                        head_tp_buf_, rank_, nullptr) != 0) {
        throw std::runtime_error("hy4_head_top2 tp failed");
      }
      AllReduce(head_tp_buf_, 8u * rows, kArLogits);
      std::vector<float> tp(8u * rows, 0.0f);
      Check(hipMemcpy(tp.data(), head_tp_buf_, tp.size() * sizeof(float),
                      hipMemcpyDeviceToHost),
            "head top2 tp host");
      auto dec = [](float f, std::int32_t off) -> std::int32_t {
        return f >= 0.0f ? static_cast<std::int32_t>(f + 0.5f) + off : -1;
      };
      for (std::uint32_t t = 0u; t < rows; ++t) {
        float v1 = -std::numeric_limits<float>::infinity();
        float v2 = -std::numeric_limits<float>::infinity();
        std::int32_t i1 = -1;
        std::int32_t i2 = -1;
        Top2HostMerge(v1, i1, v2, i2, tp[0u * rows + t],
                      dec(tp[1u * rows + t], 0));
        Top2HostMerge(v1, i1, v2, i2, tp[2u * rows + t],
                      dec(tp[3u * rows + t], 0));
        Top2HostMerge(v1, i1, v2, i2, tp[4u * rows + t],
                      dec(tp[5u * rows + t], static_cast<std::int32_t>(local_rows)));
        Top2HostMerge(v1, i1, v2, i2, tp[6u * rows + t],
                      dec(tp[7u * rows + t], static_cast<std::int32_t>(local_rows)));
        out_idx1_host[t] = i1;
        out_val1_host[t] = v1;
        out_idx2_host[t] = i2;
        out_val2_host[t] = v2;
      }
      return;
    }
    EnsureTreeScratch();
    if (hy4_head_top2(static_cast<int>(head.type), head.data, x, head_rows,
                      rows, hidden, tree_top2_idx1_, tree_top2_val1_,
                      tree_top2_idx2_, tree_top2_val2_, nullptr, 0u,
                      nullptr) == 0) {
      Check(hipMemcpy(out_idx1_host, tree_top2_idx1_,
                      rows * sizeof(std::int32_t), hipMemcpyDeviceToHost),
            "top2 idx1");
      Check(hipMemcpy(out_val1_host, tree_top2_val1_, rows * sizeof(float),
                      hipMemcpyDeviceToHost),
            "top2 val1");
      Check(hipMemcpy(out_idx2_host, tree_top2_idx2_,
                      rows * sizeof(std::int32_t), hipMemcpyDeviceToHost),
            "top2 idx2");
      Check(hipMemcpy(out_val2_host, tree_top2_val2_, rows * sizeof(float),
                      hipMemcpyDeviceToHost),
            "top2 val2");
      return;
    }
    DenseMatmulN(head, x, logits_buf, head_rows, rows, hidden);
    std::vector<float> host_logits(static_cast<std::size_t>(rows) * head_rows);
    Check(hipMemcpy(host_logits.data(), logits_buf,
                    host_logits.size() * sizeof(float), hipMemcpyDeviceToHost),
          "top2 logits fallback");
    for (std::uint32_t t = 0u; t < rows; ++t) {
      float v1 = -std::numeric_limits<float>::infinity();
      float v2 = -std::numeric_limits<float>::infinity();
      std::int32_t i1 = -1;
      std::int32_t i2 = -1;
      const float* row = host_logits.data() + static_cast<std::size_t>(t) * head_rows;
      for (std::uint32_t r = 0u; r < head_rows; ++r) {
        Top2HostMerge(v1, i1, v2, i2, row[r], static_cast<std::int32_t>(r));
      }
      out_idx1_host[t] = i1;
      out_val1_host[t] = v1;
      out_idx2_host[t] = i2;
      out_val2_host[t] = v2;
    }
  }

float Hy4Engine::Impl::SampleFloatFile(const char* path, float fallback) {
    float value = fallback;
    if (std::FILE* f = std::fopen(path, "r")) {
      float parsed = 0.0F;
      if (std::fscanf(f, "%f", &parsed) == 1) value = parsed;
      std::fclose(f);
    }
    return value;
  }

std::uint32_t Hy4Engine::Impl::SampleUintFile(const char* path,
                                      std::uint32_t fallback) {
    std::uint32_t value = fallback;
    if (std::FILE* f = std::fopen(path, "r")) {
      unsigned parsed = 0u;
      if (std::fscanf(f, "%u", &parsed) == 1 && parsed > 0u) value = parsed;
      std::fclose(f);
    }
    return value;
  }

bool Hy4Engine::Impl::HeadTop4Rows(const DeviceTensor& head, const float* x,
                    std::uint32_t head_rows, std::uint32_t rows,
                    std::uint32_t hidden, std::vector<std::int32_t>* out_idx,
                    std::vector<float>* out_val) {
    if (!HeadTop2Supports(head.type, head_rows, rows, hidden)) return false;
    EnsureTreeScratch();
    if (tree_top4_idx_ == nullptr || tree_top4_val_ == nullptr) return false;
    if (hy4_head_top4(static_cast<int>(head.type), head.data, x, head_rows,
                      rows, hidden, tree_top4_idx_, tree_top4_val_, nullptr,
                      0u, nullptr) != 0) {
      return false;
    }
    for (std::uint32_t s = 0u; s < 4u; ++s) {
      Check(hipMemcpy(out_idx->data() + static_cast<std::size_t>(s) * rows,
                      tree_top4_idx_ + static_cast<std::size_t>(s) * rows,
                      rows * sizeof(std::int32_t), hipMemcpyDeviceToHost),
            "top4 idx");
      Check(hipMemcpy(out_val->data() + static_cast<std::size_t>(s) * rows,
                      tree_top4_val_ + static_cast<std::size_t>(s) * rows,
                      rows * sizeof(float), hipMemcpyDeviceToHost),
            "top4 val");
    }
    return true;
  }

void Hy4Engine::Impl::HeadArgmaxRows(const DeviceTensor& head, const float* x,
                      float* logits_buf, std::uint32_t head_rows,
                      std::uint32_t rows, std::uint32_t hidden,
                      std::int32_t* out_idx_dev, bool allow_tp_shard) {
    const bool step6_head =
        allow_tp_shard && !NoStep6() &&
        std::getenv("HY4_NO_HEAD_ARGMAX_WMMA") == nullptr &&
        !Hy4FileExists("/tmp/hy4-no-head-argmax-wmma") &&
        !Hy4FileExists("/tmp/hy4-dfly-dump") && rows >= 1u &&
        rows <= kMaxBatchVerifyRows &&
        !(rows == 1u && Hy4FileExists("/tmp/hy4-no-head-argmax-t1"));
    const bool tp_shard = allow_tp_shard && comm_ &&
                          comm_->world_size() == 2 && (head_rows % 2 == 0) &&
                          !Hy4FileExists("/tmp/hy4-no-tp-head");
    if (tp_shard) {
      EnsureHeadTpScratch(rows);
      const std::uint32_t local_rows = head_rows / 2;
      const std::size_t row_bytes = RowBytes(head.type, hidden);
      DeviceTensor local = head;
      local.data = static_cast<char*>(head.data) +
                   static_cast<std::size_t>(rank_) * local_rows * row_bytes;
      local.rows = local_rows;
      if (step6_head && Step41HeadScreenEnabled() && rows <= 16u &&
          head_sketch_ != nullptr && head_screen_scratch_ != nullptr &&
          local.type == GgmlType::kQ8_0 && local.data == head_sketch_w_ptr_ &&
          local_rows == head_sketch_rows_ && hidden == head_sketch_cols_ &&
          hy4_head_argmax_screened(
              static_cast<int>(GgmlType::kQ8_0), local.data, head_sketch_,
              head_screen_scratch_, head_screen_scratch_bytes_, x, local_rows,
              rows, hidden, nullptr, head_tp_buf_, rank_, nullptr, nullptr) ==
              0) {
        AllReduce(head_tp_buf_, 4 * rows, kArLogits);
        CheckKernel(hy4_argmax_pick_tp2(head_tp_buf_, rows, local_rows,
                                        out_idx_dev),
                    "tp head argmax pick");
        return;
      }
      if (step6_head &&
          hy4_head_argmax(static_cast<int>(local.type), local.data, x,
                          local_rows, rows, hidden, nullptr, head_tp_buf_,
                          rank_, nullptr) == 0) {
        AllReduce(head_tp_buf_, 4 * rows, kArLogits);
        CheckKernel(hy4_argmax_pick_tp2(head_tp_buf_, rows, local_rows,
                                        out_idx_dev),
                    "tp head argmax pick");
        return;
      }
      DenseMatmulN(local, x, logits_buf, local_rows, rows, hidden);
      CheckKernel(hy4_argmax_rows_val(logits_buf, rows, local_rows,
                                      head_argmax_idx_, head_argmax_val_),
                  "tp head argmax val");
      CheckKernel(hy4_argmax_stage_tp2(head_argmax_idx_, head_argmax_val_,
                                       head_tp_buf_, rows, rank_),
                  "tp head argmax stage");
      AllReduce(head_tp_buf_, 4 * rows, kArLogits);
      CheckKernel(hy4_argmax_pick_tp2(head_tp_buf_, rows, local_rows,
                                      out_idx_dev),
                  "tp head argmax pick");
      return;
    }
    if (step6_head && Step41HeadScreenEnabled() && rows <= 16u &&
        head_sketch_ != nullptr && head_screen_scratch_ != nullptr &&
        head.type == GgmlType::kQ8_0 && head.data == head_sketch_w_ptr_ &&
        head_rows == head_sketch_rows_ && hidden == head_sketch_cols_ &&
        hy4_head_argmax_screened(
            static_cast<int>(GgmlType::kQ8_0), head.data, head_sketch_,
            head_screen_scratch_, head_screen_scratch_bytes_, x, head_rows,
            rows, hidden, out_idx_dev, nullptr, 0u, nullptr, nullptr) == 0) {
      return;
    }
    if (step6_head &&
        hy4_head_argmax(static_cast<int>(head.type), head.data, x, head_rows,
                        rows, hidden, out_idx_dev, nullptr, 0u, nullptr) == 0) {
      return;
    }
    DenseMatmulN(head, x, logits_buf, head_rows, rows, hidden);
    CheckKernel(hy4_argmax_rows(logits_buf, rows, head_rows, out_idx_dev),
                "head argmax");
  }

void Hy4Engine::Impl::OutputHead(const float* state) {
    const DeviceTensor& head = TargetHead();
    const std::uint32_t hc = config_.hc_mult;
    const std::uint32_t hidden = config_.hidden_size;
    CheckKernel(hy4_rms_norm(state, nullptr, flat_norm_, 1, hc * hidden,
                             config_.rms_eps),
                "hc head norm");
    DenseMatvec(output_hc_fn_, flat_norm_, hc_mixes_, hc, hc * hidden);
    CheckKernel(hy4_hc_head_gate(hc_mixes_, output_hc_scale_value_,
                                 output_hc_base_.as<float>(), hc,
                                 config_.hc_eps, hc_pre_),
                "hc head gate");
    CheckKernel(hy4_hc_reduce(state, hc_pre_, hc, hidden, final_),
                "hc head reduce");
    CheckKernel(hy4_rms_norm(final_, output_norm_.as<float>(), final_norm_, 1,
                             hidden, config_.rms_eps),
                "output norm");
    if (layer_probes_) {
      const std::uint32_t probe = static_cast<std::uint32_t>(run_layers_) * kNanProbes;
      CheckKernel(hy4_check_finite(final_norm_, hidden, nan_flags_ + probe),
                  "nan probe final norm");
      std::uint32_t bad = 0;
      Check(hipMemcpy(&bad, nan_flags_ + probe, sizeof(bad),
                      hipMemcpyDeviceToHost),
            "nan final norm copy");
      if (bad != 0) {
        std::fprintf(stderr, "[nan] final norm non-finite\n");
        ReportArProbes("decode");
        bad = 0;
        Check(hipMemcpy(nan_flags_ + probe, &bad, sizeof(bad),
                        hipMemcpyHostToDevice),
              "nan probe reset");
      }
    }
    const std::uint32_t world =
        comm_ && comm_->world_size() > 1 ? comm_->world_size() : 1;
    if (world > 1 && config_.vocab_size % world == 0) {
      // The output head is the largest single weight read per decode token.
      // Split its rows across TP ranks, then exchange the two partial vocab
      // halves. Each rank still ends with the complete logits vector, but
      // reads half the 120k x 3072 table.
      const std::uint32_t local_rows = config_.vocab_size / world;
      const std::size_t row_bytes = RowBytes(head.type, hidden);
      DeviceTensor local = head;
      local.data = static_cast<char*>(head.data) +
                   static_cast<std::size_t>(rank_) * local_rows * row_bytes;
      local.rows = local_rows;
      if (world == 2u && (config_.vocab_size % 2u == 0u) &&
          Step34HeadStitchEnvEnabled()) {
        EnsureHeadLocalHalf();
        DenseMatvec(local, final_norm_, head_local_half_, local_rows, hidden);
        Communicator::QueuedPartial q_head{};
        StartSliced(head_local_half_, local_rows, &q_head, /*half=*/false);
        WaitGateAndStitchTp2Vocab(q_head, head_local_half_, nullptr, logits_,
                                  1u, local_rows, "output head wait",
                                  "output head gate", "output head stitch");
        Check(hipStreamSynchronize(nullptr), "output head stitch sync");
        CheckQueuedExchanges("output head");
      } else {
        Check(hipMemsetAsync(logits_, 0,
                             static_cast<std::size_t>(config_.vocab_size) *
                                 sizeof(float),
                             nullptr),
              "output logits clear");
        DenseMatvec(
            local, final_norm_,
            logits_ + static_cast<std::size_t>(rank_) * local_rows, local_rows,
            hidden);
        AllReduce(logits_, config_.vocab_size, kArLogits);
      }
    } else if (head.type == GgmlType::kQ8_0) {
      DenseMatvec(head, final_norm_, logits_, config_.vocab_size, hidden);
    } else {
      if (hy4_dense_matvec_coalesced(head.data, TypeCode(head.type),
                                     final_norm_, logits_,
                                     config_.vocab_size, hidden) == 0) {
        CheckKernel(hy4_dense_matvec(head.data, TypeCode(head.type),
                                     final_norm_, logits_,
                                     config_.vocab_size, hidden),
                    "output matvec");
      }
    }
    if (layer_probes_) {
      const std::uint32_t probe =
          static_cast<std::uint32_t>(run_layers_) * kNanProbes + 1;
      CheckKernel(hy4_check_finite(logits_, config_.vocab_size,
                                   nan_flags_ + probe),
                  "nan probe logits");
      std::uint32_t bad = 0;
      Check(hipMemcpy(&bad, nan_flags_ + probe, sizeof(bad),
                      hipMemcpyDeviceToHost),
            "nan logits copy");
      if (bad != 0) {
        std::fprintf(stderr, "[nan] output logits non-finite\n");
        ReportArProbes("decode");
        bad = 0;
        Check(hipMemcpy(nan_flags_ + probe, &bad, sizeof(bad),
                        hipMemcpyHostToDevice),
              "nan probe reset");
      }
    }
    Check(hipDeviceSynchronize(), "sync logits");
    DebugStream("after-output-head");
  }

int Hy4Engine::Impl::MtpPredictFrom(const float* h_host, int token, std::uint32_t pos) {
    if (self_h_ == nullptr) {
      self_h_ = NewDevice<float>(config_.hidden_size);
    }
    Check(hipMemcpy(self_h_, h_host,
                    static_cast<std::size_t>(config_.hidden_size) * sizeof(float),
                    hipMemcpyHostToDevice),
          "mtp h upload");
    return MtpPredictNextImpl(token, pos, self_h_);
  }

int Hy4Engine::Impl::MtpPredictNext(int token, std::uint32_t pos) {
    return MtpPredictNextImpl(token, pos, final_norm_);
  }

int Hy4Engine::Impl::MtpPredictNextImpl(int token, std::uint32_t pos, const float* h_state,
                         bool want_host_logits) {
    if (layers_.size() <= config_.num_layers || mtp_e_ == nullptr) return -1;
    const DeviceLayer& d = layers_[config_.num_layers];
    const std::uint32_t hidden = config_.hidden_size;
    CheckKernel(hy4_embedding(token_embd_.data, TypeCode(token_embd_.type),
                              token, config_.vocab_size, hidden, 1, mtp_e_),
                "mtp embed");
    CheckKernel(hy4_rms_norm(mtp_e_, d.nextn_enorm.as<float>(), mtp_en_, 1,
                             hidden, config_.rms_eps),
                "mtp enorm");
    // llama.cpp's graph_mtp feeds hnorm the state *after* output_norm
    // (t_h_nextn), not the raw hc-reduced hidden.
    CheckKernel(hy4_rms_norm(h_state, d.nextn_hnorm.as<float>(), mtp_hn_, 1,
                             hidden, config_.rms_eps),
                "mtp hnorm");
    const bool hidden_first = std::getenv("HY4_MTP_HF") != nullptr;
    const float* first = hidden_first ? mtp_hn_ : mtp_en_;
    const float* second = hidden_first ? mtp_en_ : mtp_hn_;
    Check(hipMemcpyAsync(mtp_cat_, first,
                         static_cast<std::size_t>(hidden) * sizeof(float),
                         hipMemcpyDeviceToDevice, nullptr),
          "mtp cat first");
    Check(hipMemcpyAsync(mtp_cat_ + hidden, second,
                         static_cast<std::size_t>(hidden) * sizeof(float),
                         hipMemcpyDeviceToDevice, nullptr),
          "mtp cat second");
    if (std::getenv("HY4_MTP_NOEHP") != nullptr) {
      Check(hipMemcpyAsync(cur_, mtp_hn_,
                           static_cast<std::size_t>(hidden) * sizeof(float),
                           hipMemcpyDeviceToDevice, nullptr),
            "mtp skip eh");
    } else {
      DenseMatvec(d.nextn_eh_proj, mtp_cat_, cur_, hidden, 2 * hidden);
    }
    CheckKernel(hy4_rms_norm(cur_, d.attn_norm.as<float>(), norm_, 1, hidden,
                             config_.rms_eps),
                "mtp attn norm");
    if (std::getenv("HY4_MTP_NOATTN") == nullptr) {
      Attention(d, config_.num_layers, pos, draft_kv_);
      CheckKernel(hy4_add_rows(cur_, attn_out_, hidden), "mtp attn residual");
    }
    if (std::getenv("HY4_MTP_DEBUG") != nullptr) {
      auto rms = [&](const float* p, std::uint32_t n) {
        std::vector<float> h(n);
        Check(hipMemcpy(h.data(), p, n * sizeof(float), hipMemcpyDeviceToHost),
              "mtp dbg");
        double sq = 0;
        for (float v : h) sq += static_cast<double>(v) * v;
        return std::sqrt(sq / n);
      };
      std::fprintf(stderr,
                   "[mtp] rms cur=%.3f attn_out=%.3f ffn_out=%s\n",
                   rms(cur_, hidden), rms(attn_out_, hidden), "-");
    }
    CheckKernel(hy4_rms_norm(cur_, d.ffn_norm.as<float>(), norm_, 1, hidden,
                             config_.rms_eps),
                "mtp ffn norm");
    if (std::getenv("HY4_MTP_NOFFN") == nullptr) {
      if (d.dense_ffn) {
        DenseFfn(d, config_.num_layers);
      } else if ((d.gate_exps.type == GgmlType::kBF16 ||
                  d.gate_exps.type == GgmlType::kF16) &&
                 d.up_exps.type == d.gate_exps.type &&
                 d.down_exps.type == d.gate_exps.type) {
        MoeBf16(d, config_.num_layers);
      } else {
        MoE(d, config_.num_layers);
      }
      CheckKernel(hy4_rms_norm(ffn_out_, d.ffn_post_norm.as<float>(), ffn_out_,
                               1, hidden, config_.rms_eps),
                  "mtp ffn post norm");
      CheckKernel(hy4_add_rows(cur_, ffn_out_, hidden), "mtp ffn residual");
    }
    if (std::getenv("HY4_MTP_DEBUG") != nullptr) {
      std::vector<float> h(hidden);
      Check(hipMemcpy(h.data(), cur_, hidden * sizeof(float),
                      hipMemcpyDeviceToHost),
            "mtp dbg2");
      double sq = 0;
      for (float v : h) sq += static_cast<double>(v) * v;
      std::fprintf(stderr, "[mtp] rms cur_after_ffn=%.3f\n",
                   std::sqrt(sq / hidden));
    }
    CheckKernel(hy4_rms_norm(cur_, d.nextn_shared_head_norm.as<float>(),
                             final_norm_, 1, hidden, config_.rms_eps),
                "mtp head norm");
    if (std::getenv("HY4_MTP_DEBUG") != nullptr) {
      std::vector<float> hn(hidden);
      Check(hipMemcpy(hn.data(), final_norm_, hidden * sizeof(float),
                      hipMemcpyDeviceToHost),
            "mtp head hidden");
      double sq = 0;
      for (float v : hn) sq += static_cast<double>(v) * v;
      std::fprintf(stderr, "[mtp] head hidden rms=%.4f\n",
                   std::sqrt(sq / hidden));
    }
    const DeviceTensor& draft_head =
        draft_head_.empty() ? output_ : draft_head_;
    DenseMatvec(draft_head, final_norm_, logits_, config_.vocab_size, hidden);
    const bool copy_logits =
        want_host_logits || std::getenv("HY4_MTP_DEBUG") != nullptr;
    std::vector<float> host;
    std::size_t best = 0;
    if (copy_logits) {
      host.resize(config_.vocab_size);
      Check(hipMemcpy(host.data(), logits_,
                      host.size() * sizeof(float), hipMemcpyDeviceToHost),
            "mtp logits");
      mtp_logits_ = host;
      for (std::size_t i = 1; i < host.size(); ++i) {
        if (host[i] > host[best]) best = i;
      }
    } else {
      if (step_argmax_ == nullptr) {
        step_argmax_ = NewDevice<std::int32_t>(1);
      }
      CheckKernel(hy4_argmax_rows(logits_, 1, config_.vocab_size,
                                  step_argmax_),
                  "mtp argmax");
      std::int32_t best32 = 0;
      Check(hipMemcpy(&best32, step_argmax_, sizeof(best32),
                      hipMemcpyDeviceToHost),
            "mtp argmax host");
      best = static_cast<std::size_t>(best32);
    }
    if (std::getenv("HY4_MTP_DEBUG") != nullptr) {
      double sum = 0.0, sq = 0.0;
      for (float v : host) {
        sum += v;
        sq += static_cast<double>(v) * v;
      }
      std::fprintf(stderr,
                   "[mtp] pos=%u token=%d top=%zu %.3f mean=%.3f rms=%.3f\n",
                   pos, token, best, host[best], sum / host.size(),
                   std::sqrt(sq / host.size()));
    }
    return static_cast<int>(best);
  }

std::size_t Hy4Engine::Impl::ElemBytes(GgmlType type) const {
    switch (type) {
      case GgmlType::kF32: return 4;
      case GgmlType::kF16:
      case GgmlType::kBF16: return 2;
      default: return 0;
    }
  }

void Hy4Engine::Impl::AbsorbQ(const DeviceLayer& l, const float* q_nope, const float* q_pe,
               float* out) {
    const std::uint32_t heads = l.heads;
    const std::uint32_t nope = config_.NopeDim();
    const std::uint32_t kv_lora = config_.kv_lora_rank;
    const std::uint32_t rot = config_.rotary_dim;
    const std::uint32_t width = config_.kv_row_width;
    if (l.wk_b.type == GgmlType::kQ8_0) {
      CheckKernel(hy4_absorb_q(q_nope, q_pe, l.wk_b.data, 1, heads, nope,
                               kv_lora, rot, out),
                  "absorb q");
      return;
    }
    const std::size_t elem = ElemBytes(l.wk_b.type);
    if (elem == 0) throw std::runtime_error("unsupported wk_b type");
    const std::size_t per_head =
        static_cast<std::size_t>(kv_lora) * nope * elem;
    const auto* base = static_cast<const char*>(l.wk_b.data);
    for (std::uint32_t h = 0; h < heads; ++h) {
      if (hy4_dense_matvec_coalesced(
              base + static_cast<std::size_t>(h) * per_head,
              TypeCode(l.wk_b.type), q_nope + static_cast<std::size_t>(h) * nope,
              out + static_cast<std::size_t>(h) * width, kv_lora, nope) == 0) {
        throw std::runtime_error("absorb q (dense) failed");
      }
      Check(hipMemcpyAsync(out + static_cast<std::size_t>(h) * width + kv_lora,
                           q_pe + static_cast<std::size_t>(h) * rot,
                           static_cast<std::size_t>(rot) * sizeof(float),
                           hipMemcpyDeviceToDevice, nullptr),
            "absorb q rope copy");
    }
  }

void Hy4Engine::Impl::ApplyWv(const DeviceLayer& l, const float* attn, float* out) {
    const std::uint32_t heads = l.heads;
    const std::uint32_t kv_lora = config_.kv_lora_rank;
    const std::uint32_t v_head = config_.value_length_mla;
    if (l.wv_b.type == GgmlType::kQ8_0) {
      CheckKernel(hy4_apply_wv(attn, l.wv_b.data, 1, heads, kv_lora, v_head,
                               out),
                  "apply wv");
      return;
    }
    const std::size_t elem = ElemBytes(l.wv_b.type);
    if (elem == 0) throw std::runtime_error("unsupported wv_b type");
    const std::size_t per_head =
        static_cast<std::size_t>(v_head) * kv_lora * elem;
    const auto* base = static_cast<const char*>(l.wv_b.data);
    for (std::uint32_t h = 0; h < heads; ++h) {
      if (hy4_dense_matvec_coalesced(
              base + static_cast<std::size_t>(h) * per_head,
              TypeCode(l.wv_b.type),
              attn + static_cast<std::size_t>(h) * kv_lora,
              out + static_cast<std::size_t>(h) * v_head, v_head, kv_lora) == 0) {
        throw std::runtime_error("apply wv (dense) failed");
      }
    }
  }

void Hy4Engine::Impl::Attention(const DeviceLayer& l, std::uint32_t il, std::uint32_t pos,
                 void* kv_override) {
    void* kv = kv_override != nullptr ? kv_override : current_->kv_cache[il];
    const std::uint32_t hidden = config_.hidden_size;
    const std::uint32_t heads = l.heads;
    const std::uint32_t nope = config_.NopeDim();
    const std::uint32_t rot = config_.rotary_dim;
    const std::uint32_t kv_width = config_.kv_row_width;
    const std::uint32_t v_head = config_.value_length_mla;
    const std::uint32_t q_dim = heads * config_.key_length_mla;
    const std::uint32_t v_dim = heads * v_head;

    DenseMatvec(l.wq_a, norm_, qr_, config_.q_lora_rank, hidden);
    CheckKernel(hy4_rms_norm(qr_, l.q_a_norm.as<float>(), qr_norm_, 1,
                             config_.q_lora_rank, config_.rms_eps),
                "q_a norm");
    DenseMatvec(l.wq_b, qr_norm_, q_, q_dim, config_.q_lora_rank);
    CheckKernel(hy4_split_q(q_, q_nope_, q_pe_, 1, heads,
                            config_.key_length_mla, nope, rot),
                "split q");
    ApplyRopePairs(*current_, q_pe_, 1, heads, rot, pos,
                   config_.RopeThetaFor(il), "q rope");
    AbsorbQ(l, q_nope_, q_pe_, q_abs_);
    DebugHash("q_abs", q_abs_, heads * kv_width);
    DenseMatvec(l.wkv_a_mqa, norm_, kv_, kv_width, hidden);
    const std::uint32_t rows = l.is_swa ? SwaRows() : context_;
    const std::uint32_t cache_row = l.is_swa ? pos % rows : pos;
    StoreKvRows(*current_, il, kv_, l.kv_a_norm.as<float>(), kv, 1, kv_width,
                config_.kv_lora_rank, rot, pos, cache_row,
                l.is_swa ? rows : 0, config_.RopeThetaFor(il),
                config_.rms_eps, "kv store");
    const std::uint32_t n_raw =
        l.is_swa ? std::min<std::uint32_t>(pos + 1, config_.sliding_window)
                 : pos + 1;
    const std::uint32_t start = pos + 1 - n_raw;
    if (l.owns_indexer && std::getenv("HY4_NO_INDEXER") == nullptr) {
      RunIndexer(l, il, pos);
    } else {
      CheckKernel(
          (LayerUsesQ8Kv(il) ? hy4_mla_attention_ring_q8kv_buf
                             : hy4_mla_attention_ring_f16_buf)(
              q_abs_, kv, l.attn_sinks.as<float>(), 1, n_raw, pos, start, heads,
              kv_width, config_.kv_lora_rank, 0, l.is_swa ? rows : 0,
              1.0F / std::sqrt(static_cast<float>(config_.key_length_mla)),
              attn_heads_, scores_),
          "mla attention");
    }
    DebugHash("attn_heads", attn_heads_, heads * config_.kv_lora_rank);
    ApplyWv(l, attn_heads_, attn_proj_);
    DebugHash("attn_proj", attn_proj_, heads * v_head);
    DenseMatvec(l.attn_gate, norm_, attn_gate_, v_dim, hidden);
    CheckKernel(hy4_sigmoid_mul(attn_proj_, attn_gate_, v_dim), "attn gate");
    DenseMatvec(l.wo, attn_proj_, attn_out_, hidden, v_dim);
    if (tp_attn_ && il < config_.num_layers) AllReduce(attn_out_, hidden, kArAttnRow);
    CheckKernel(hy4_rms_norm(attn_out_, l.attn_post_norm.as<float>(), attn_out_,
                             1, hidden, config_.rms_eps),
                "attn post norm");
    DebugHash("attn_out", attn_out_, hidden);
  }

void Hy4Engine::Impl::HashEngramTree(const DeviceLayer& l, const DraftTree& tree,
                      std::uint32_t start_pos,
                      std::vector<hy4::EngramHash>* hashes) const {
    const std::uint32_t count = static_cast<std::uint32_t>(tree.tokens.size());
    hashes->resize(count);
    std::vector<std::int32_t> hist_scratch;
    const auto masked_hist = MaskEngramHistory(*current_, &hist_scratch);
    std::vector<std::int32_t> path_toks;
    std::vector<std::int32_t> tok_scratch;
    std::vector<hy4::EngramHash> path_hashes;
    for (std::uint32_t u = 0u; u < count; ++u) {
      const std::uint32_t d_u = tree.depths[u];
      path_toks.resize(d_u + 1u);
      for (std::uint32_t d = 0u; d <= d_u; ++d) {
        const std::uint32_t anc = static_cast<std::uint32_t>(
            (tree.anc_packed[u] >> (4u * d)) & 0xFULL);
        path_toks[d] = static_cast<std::int32_t>(tree.tokens[anc]);
      }
      hasher_->HashBatch(
          static_cast<std::uint32_t>(l.engram_index),
          MaskEngramSlice(*current_, path_toks, start_pos, &tok_scratch),
          masked_hist, start_pos, &path_hashes);
      (*hashes)[u] = std::move(path_hashes[d_u]);
    }
  }

void Hy4Engine::Impl::AddEngramBatch(const DeviceLayer& l, std::uint32_t il,
                      std::span<const int> tokens, std::uint32_t start_pos,
                      const DraftTree* tree) {
    const std::uint32_t hc = config_.hc_mult;
    const std::uint32_t hidden = config_.hidden_size;
    const std::uint32_t count = static_cast<std::uint32_t>(tokens.size());
    const auto gather_t0 = std::chrono::steady_clock::now();
    std::vector<float> rows;
    std::vector<float> valid;
    hy4::EngramGatherStats gather_stats;
    std::vector<hy4::EngramHash> hashes;
    double pf_gather_ms = -1.0;
    std::shared_ptr<EngramPrefetch> used_pf;
    if (il < engram_prefetch_.size() && engram_prefetch_[il] != nullptr) {
      used_pf = engram_prefetch_[il];
      used_pf->ready_future.get();
      hashes = std::move(used_pf->hashes);
      gather_stats = used_pf->stats;
      pf_gather_ms = used_pf->gather_ms;
      engram_prefetch_[il].reset();
    } else {
      if (tree != nullptr) {
        HashEngramTree(l, *tree, start_pos, &hashes);
      } else {
        std::vector<int32_t> token_ids(tokens.begin(), tokens.end());
        std::vector<std::int32_t> tok_scratch;
        std::vector<std::int32_t> hist_scratch;
        const auto masked_toks =
            MaskEngramSlice(*current_, token_ids, start_pos, &tok_scratch);
        const auto masked_hist = MaskEngramHistory(*current_, &hist_scratch);
        hasher_->HashBatch(static_cast<std::uint32_t>(l.engram_index),
                           masked_toks, masked_hist, start_pos, &hashes);
      }
      engram_store_->GatherBatch(hashes, &rows, &gather_stats);
      valid.resize(static_cast<std::size_t>(count) * config_.engram_columns);
      for (std::uint32_t t = 0; t < count; ++t) {
        for (std::uint32_t c = 0; c < config_.engram_columns; ++c) {
          valid[static_cast<std::size_t>(t) * config_.engram_columns + c] =
              hashes[t].valid[c];
        }
      }
    }
    if (std::getenv("HY4_DUMP_ENGRAM") != nullptr) {
      std::fprintf(stderr, "[eng] rank=%u range=[%llu,%llu)", rank_,
                   static_cast<unsigned long long>(plan_.engram.row_begin),
                   static_cast<unsigned long long>(plan_.engram.row_begin +
                                                   plan_.engram.row_count));
      for (std::size_t c = 0; c < hashes[0].ids.size(); ++c)
        std::fprintf(stderr, " %d", hashes[0].ids[c]);
      std::fprintf(stderr, "\n");
    }
    const auto gather_t1 = std::chrono::steady_clock::now();
    if (used_pf != nullptr) {
      UploadEngramPrefetch(*used_pf);
    } else {
      Check(hipMemcpy(b_engram_rows_, rows.data(), rows.size() * sizeof(float),
                      hipMemcpyHostToDevice),
            "engram batch rows");
      Check(hipMemcpy(b_engram_valid_, valid.data(),
                      valid.size() * sizeof(float), hipMemcpyHostToDevice),
            "engram batch valid");
    }
    CheckKernel(hy4_engram_rows_norm_batch(
                    b_engram_rows_, l.engram_lookup_norm.as<float>(),
                    b_engram_valid_, count, config_.engram_columns,
                    config_.engram_head_dim, 1.1920929e-07F),
                "engram batch norm");
    if (layer_probes_) {
      const std::uint32_t rows = NanProbeRows(count, il, 4);
      const std::uint32_t width = config_.engram_columns * config_.engram_head_dim;
      NanProbe(il * kNanProbes + 4,
               b_engram_rows_ + static_cast<std::size_t>(count - rows) * width,
               rows * width);
    }
    const bool slice_engram = SlicedExchangeEligible(count, 1024u);
    if (slice_engram) {
      ProjectEngramSliced(l, il, count);
    } else {
      // engram_kv is Q8_0 in this checkpoint: route it through the quantized
      // MMQ path instead of the scalar dense kernel (which read the same row
      // once per token).
      DenseMatmulN(l.engram_kv, b_engram_rows_, b_engram_kv_, hidden * (hc + 1),
                   count, config_.engram_columns * config_.engram_head_dim);
      if (layer_probes_) {
        // 15: the Engram KV as the projection left it, before its reduce.
        const std::uint32_t probe_rows = NanProbeRows(count, il, 15);
        const std::uint32_t width = hidden * (hc + 1);
        NanProbe(il * kNanProbes + 15,
                 b_engram_kv_ +
                     static_cast<std::size_t>(count - probe_rows) * width,
                 probe_rows * width);
      }
      if (const char* p = std::getenv("HY4_DUMP_ENGRAM")) {
        DumpBuffer((std::string(p) + ".pre").c_str(), b_engram_kv_,
                   count * hidden * (hc + 1));
        DumpBuffer((std::string(p) + ".rows").c_str(), b_engram_rows_,
                   count * config_.engram_columns * config_.engram_head_dim);
        DumpBuffer((std::string(p) + ".valid").c_str(), b_engram_valid_,
                   count * config_.engram_columns);
      }
      if (std::getenv("HY4_SPEC_DEBUG") != nullptr) {
        std::fprintf(stderr, "[eng] batch il=%u n=%u ar=%llu\n", il, count,
                     static_cast<unsigned long long>(ar_count_));
      }
      if (tp_attn_) {
        if (std::getenv("HY4_EXPERT_TIMING") != nullptr) {
          const auto ar0 = std::chrono::steady_clock::now();
          AllReduce(b_engram_kv_, count * hidden * (hc + 1), kArEngram,
                    static_cast<std::int32_t>(il));
          if (hipStreamSynchronize(nullptr) != hipSuccess) {
            throw std::runtime_error("ar timing sync");
          }
          ar_engram_ms_ += std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - ar0)
                               .count();
        } else {
          AllReduce(b_engram_kv_, count * hidden * (hc + 1), kArEngram,
                    static_cast<std::int32_t>(il));
        }
      }
      if (const char* p = std::getenv("HY4_DUMP_ENGRAM")) {
        DumpBuffer((std::string(p) + ".post").c_str(), b_engram_kv_,
                   count * hidden * (hc + 1));
      }
      CheckKernel(hy4_add_bias_batch(b_engram_kv_, l.engram_kv_b.as<float>(),
                                     count, hidden * (hc + 1)),
                  "engram batch bias");
      if (layer_probes_) {
        const std::uint32_t rows = NanProbeRows(count, il, 5);
        const std::uint32_t width = hidden * (hc + 1);
        NanProbe(il * kNanProbes + 5,
                 b_engram_kv_ + static_cast<std::size_t>(count - rows) * width,
                 rows * width);
      }
      CheckKernel(hy4_engram_gate_batch(
                      b_hc_state_, b_engram_kv_, l.engram_gate.as<float>(),
                      l.engram_hc_scale.as<float>(),
                      l.engram_pre_gamma.as<float>(), hc, hidden, count,
                      1.1920929e-07F),
                  "engram batch gate");
    }
    if (layer_probes_) {
      const std::uint32_t rows = NanProbeRows(count, il, 6);
      const std::uint32_t width = hc * hidden;
      NanProbe(il * kNanProbes + 6,
               b_hc_state_ + static_cast<std::size_t>(count - rows) * width,
               rows * width);
      EngramKeepLayer(il, count);
    }
    if (std::getenv("HY4_DETAIL_TIMING") != nullptr ||
        Hy4FileExists("/tmp/hy4-detail-timing")) {
      const auto gather_t2 = std::chrono::steady_clock::now();
      const auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
      };
      const double gather_wait = ms(gather_t0, gather_t1);
      const double io_ms = pf_gather_ms >= 0.0 ? pf_gather_ms : gather_wait;
      std::fprintf(stderr,
                   "[hy4] engram batch: il=%u io=%.1f gather=%.1f total=%.1f "
                   "ms rows=%llu/%llu hits=%llu/%llu reads=%llu bytes=%llu\n",
                   il, io_ms, gather_wait, ms(gather_t0, gather_t2),
                   static_cast<unsigned long long>(gather_stats.unique_rows),
                   static_cast<unsigned long long>(gather_stats.requested_rows),
                   static_cast<unsigned long long>(gather_stats.cache_hits),
                   static_cast<unsigned long long>(gather_stats.unique_rows),
                   static_cast<unsigned long long>(gather_stats.read_ops),
                   static_cast<unsigned long long>(gather_stats.bytes_read));
    }
    (void)il;
  }

void Hy4Engine::Impl::HashEngramRuns(const DeviceLayer& l, std::span<const int> tokens,
                      const std::vector<std::uint32_t>& tok_state,
                      const std::vector<std::uint32_t>& tok_pos,
                      std::vector<hy4::EngramHash>* hashes) const {
    const std::uint32_t count = static_cast<std::uint32_t>(tokens.size());
    hashes->resize(count);
    std::uint32_t t = 0;
    while (t < count) {
      const std::uint32_t sidx = tok_state[t];
      std::uint32_t end = t + 1;
      while (end < count && tok_state[end] == sidx) ++end;
      State& s = *batch_states_[sidx];
      std::vector<hy4::EngramHash> run_hashes;
      const auto sub = tokens.subspan(t, end - t);
      std::vector<std::int32_t> sub_i32(sub.begin(), sub.end());
      std::vector<std::int32_t> tok_scratch;
      std::vector<std::int32_t> hist_scratch;
      hasher_->HashBatch(
          static_cast<std::uint32_t>(l.engram_index),
          MaskEngramSlice(s, sub_i32, tok_pos[t], &tok_scratch),
          MaskEngramHistory(s, &hist_scratch), tok_pos[t], &run_hashes);
      for (std::uint32_t i = 0; i < end - t; ++i) {
        (*hashes)[t + i] = std::move(run_hashes[i]);
      }
      t = end;
    }
  }

void Hy4Engine::Impl::ProjectEngramSliced(const DeviceLayer& l, std::uint32_t il,
                           std::uint32_t count) {
    const std::uint32_t hc = config_.hc_mult;
    const std::uint32_t hidden = config_.hidden_size;
    const std::uint32_t out_w = hidden * (hc + 1);
    const std::uint32_t in_w =
        config_.engram_columns * config_.engram_head_dim;
    const std::uint32_t chunk = std::min(ArChunkFloats(), 24u << 20);
    const std::uint32_t slice_rows =
        std::max<std::uint32_t>(128u, (chunk / out_w) & ~63u);
    std::vector<std::uint32_t> sizes, first;
    std::vector<std::uint8_t> halves;
    for (std::uint32_t row = 0; row < count; row += slice_rows) {
      const std::uint32_t n = std::min(slice_rows, count - row);
      sizes.push_back(n);
      first.push_back(row);
      halves.push_back(
          UseArF16(kArEngram,
                   static_cast<std::uint32_t>(std::min<std::size_t>(
                       static_cast<std::size_t>(n) * out_w, std::size_t(1) << 20)))
              ? 1
              : 0);
    }
    ArmArProfile();
    if (!ar_samples_.empty()) DrainArProfile();
    std::vector<Communicator::QueuedPartial> queued(sizes.size());
    std::vector<std::array<hipEvent_t, 4>> profiles(sizes.size());
    for (auto& profile : profiles) profile.fill(nullptr);
    const auto finish_slice = [&](std::uint32_t d) {
      const std::uint32_t d_rows = sizes[d];
      const std::size_t d_off = static_cast<std::size_t>(first[d]) * out_w;
      const std::size_t d_h =
          static_cast<std::size_t>(first[d]) * hc * hidden;
      FinishSliced(queued[d], b_engram_kv_ + d_off, d_rows * out_w,
                   halves[d] != 0, kArEngram, profiles[d].data());
      CheckKernel(hy4_add_bias_batch(b_engram_kv_ + d_off,
                                     l.engram_kv_b.as<float>(), d_rows, out_w),
                  "engram batch bias");
      CheckKernel(hy4_engram_gate_batch(
                      b_hc_state_ + d_h, b_engram_kv_ + d_off,
                      l.engram_gate.as<float>(), l.engram_hc_scale.as<float>(),
                      l.engram_pre_gamma.as<float>(), hc, hidden, d_rows,
                      1.1920929e-07F),
                  "engram batch gate");
    };
    for (std::uint32_t s = 0; s < sizes.size(); ++s) {
      const std::uint32_t s_rows = sizes[s];
      DenseMatmulN(l.engram_kv,
                   b_engram_rows_ + static_cast<std::size_t>(first[s]) * in_w,
                   b_engram_kv_ + static_cast<std::size_t>(first[s]) * out_w,
                   out_w, s_rows, in_w);
      if (s >= 2) finish_slice(s - 2);
      StartSliced(b_engram_kv_ + static_cast<std::size_t>(first[s]) * out_w,
                  s_rows * out_w, &queued[s], halves[s] != 0,
                  profiles[s].data());
    }
    for (std::uint32_t s = sizes.size() > 2 ? sizes.size() - 2 : 0;
         s < sizes.size(); ++s) {
      finish_slice(s);
    }
    (void)il;
  }

void Hy4Engine::Impl::ApplyEngramPrefetch(const DeviceLayer& l, std::uint32_t il,
                           const EngramPrefetch& pf, std::uint32_t count) {
    const std::uint32_t hc = config_.hc_mult;
    const std::uint32_t hidden = config_.hidden_size;
    UploadEngramPrefetch(pf);
    CheckKernel(hy4_engram_rows_norm_batch(
                    b_engram_rows_, l.engram_lookup_norm.as<float>(),
                    b_engram_valid_, count, config_.engram_columns,
                    config_.engram_head_dim, 1.1920929e-07F),
                "batch engram norm");
    if (SlicedExchangeEligible(count, 1024u)) {
      ProjectEngramSliced(l, il, count);
      return;
    }
    DenseMatmulN(l.engram_kv, b_engram_rows_, b_engram_kv_,
                 hidden * (hc + 1), count,
                 config_.engram_columns * config_.engram_head_dim);
    if (tp_attn_) {
      AllReduce(b_engram_kv_, count * hidden * (hc + 1), kArEngram,
                static_cast<std::int32_t>(il));
    }
    CheckKernel(hy4_add_bias_batch(b_engram_kv_, l.engram_kv_b.as<float>(),
                                   count, hidden * (hc + 1)),
                "batch engram bias");
    CheckKernel(hy4_engram_gate_batch(
                    b_hc_state_, b_engram_kv_, l.engram_gate.as<float>(),
                    l.engram_hc_scale.as<float>(),
                    l.engram_pre_gamma.as<float>(), hc, hidden, count,
                    1.1920929e-07F),
                "batch engram gate");
    (void)il;
  }

void Hy4Engine::Impl::ApplyEngramRows(const DeviceLayer& l, std::uint32_t il,
                       const std::vector<float>& rows,
                       const std::vector<float>& valid, std::uint32_t count) {
    const std::uint32_t hc = config_.hc_mult;
    const std::uint32_t hidden = config_.hidden_size;
    Check(hipMemcpy(b_engram_rows_, rows.data(), rows.size() * sizeof(float),
                    hipMemcpyHostToDevice),
          "batch engram rows");
    Check(hipMemcpy(b_engram_valid_, valid.data(),
                    valid.size() * sizeof(float), hipMemcpyHostToDevice),
          "batch engram valid");
    CheckKernel(hy4_engram_rows_norm_batch(
                    b_engram_rows_, l.engram_lookup_norm.as<float>(),
                    b_engram_valid_, count, config_.engram_columns,
                    config_.engram_head_dim, 1.1920929e-07F),
                "batch engram norm");
    const bool slice_engram = SlicedExchangeEligible(count, 1024u);
    if (slice_engram) {
      ProjectEngramSliced(l, il, count);
      return;
    }
    DenseMatmulN(l.engram_kv, b_engram_rows_, b_engram_kv_,
                 hidden * (hc + 1), count,
                 config_.engram_columns * config_.engram_head_dim);
    if (tp_attn_) {
      AllReduce(b_engram_kv_, count * hidden * (hc + 1), kArEngram,
                static_cast<std::int32_t>(il));
    }
    CheckKernel(hy4_add_bias_batch(b_engram_kv_, l.engram_kv_b.as<float>(),
                                   count, hidden * (hc + 1)),
                "batch engram bias");
    CheckKernel(hy4_engram_gate_batch(
                    b_hc_state_, b_engram_kv_, l.engram_gate.as<float>(),
                    l.engram_hc_scale.as<float>(),
                    l.engram_pre_gamma.as<float>(), hc, hidden, count,
                    1.1920929e-07F),
                "batch engram gate");
    (void)il;
  }

void Hy4Engine::Impl::ApplyEngramHashes(const DeviceLayer& l, std::uint32_t il,
                         const std::vector<hy4::EngramHash>& hashes,
                         std::uint32_t count) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> rows;
    std::vector<float> valid(
        static_cast<std::size_t>(count) * config_.engram_columns);
    hy4::EngramGatherStats gather_stats;
    engram_store_->GatherBatch(hashes, &rows, &gather_stats);
    const auto t1 = std::chrono::steady_clock::now();
    for (std::uint32_t t = 0; t < count; ++t) {
      for (std::uint32_t c = 0; c < config_.engram_columns; ++c) {
        valid[static_cast<std::size_t>(t) * config_.engram_columns + c] =
            hashes[t].valid[c];
      }
    }
    ApplyEngramRows(l, il, rows, valid, count);
    if (std::getenv("HY4_DETAIL_TIMING") != nullptr ||
        Hy4FileExists("/tmp/hy4-detail-timing")) {
      const auto t2 = std::chrono::steady_clock::now();
      const auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
      };
      std::fprintf(stderr,
                   "[hy4] engram batch: il=%u io=%.1f wait=%.1f total=%.1f ms "
                   "rows=%llu/%llu hits=%llu/%llu reads=%llu bytes=%llu\n",
                   il, ms(t0, t1), ms(t0, t1), ms(t0, t2),
                   static_cast<unsigned long long>(gather_stats.unique_rows),
                   static_cast<unsigned long long>(gather_stats.requested_rows),
                   static_cast<unsigned long long>(gather_stats.cache_hits),
                   static_cast<unsigned long long>(gather_stats.unique_rows),
                   static_cast<unsigned long long>(gather_stats.read_ops),
                   static_cast<unsigned long long>(gather_stats.bytes_read));
    }
  }

void Hy4Engine::Impl::AddEngram(const DeviceLayer& l, std::uint32_t il,
                 int token, std::uint32_t pos) {
    const std::uint32_t hc = config_.hc_mult;
    const std::uint32_t hidden = config_.hidden_size;
    hy4::EngramHash hash;
    const int masked_token =
        (current_->HasVisionRope() && current_->rope.ContainsImageToken(pos))
            ? -1
            : token;
    std::vector<std::int32_t> hist_scratch;
    hasher_->HashToken(static_cast<std::uint32_t>(l.engram_index), masked_token,
                       MaskEngramHistory(*current_, &hist_scratch), pos, &hash);
    const auto gather_start = std::chrono::steady_clock::now();
    std::vector<float> rows;
    engram_store_->GatherBatch(std::span<const hy4::EngramHash>(&hash, 1),
                               &rows);
    const auto gather_end = std::chrono::steady_clock::now();
    Check(hipMemcpy(engram_rows_dev_, rows.data(),
                    rows.size() * sizeof(float), hipMemcpyHostToDevice),
          "engram rows H2D");
    Check(hipMemcpy(engram_valid_dev_, hash.valid.data(),
                    hash.valid.size() * sizeof(float), hipMemcpyHostToDevice),
          "engram valid H2D");
    CheckKernel(hy4_engram_rows_norm(
                    engram_rows_dev_, l.engram_lookup_norm.as<float>(),
                    engram_valid_dev_, config_.engram_columns,
                    config_.engram_head_dim, 1.1920929e-07F),
                "engram rows norm");
    DenseMatvec(l.engram_kv, engram_rows_dev_, engram_kv_dev_,
                hidden * (hc + 1),
                config_.engram_columns * config_.engram_head_dim);
    const auto ar_start = std::chrono::steady_clock::now();
    if (std::getenv("HY4_SPEC_DEBUG") != nullptr) {
      std::fprintf(stderr, "[eng] token il=%u ar=%llu\n", il,
                   static_cast<unsigned long long>(ar_count_));
    }
    AllReduce(engram_kv_dev_, hidden * (hc + 1), kArEngram);
    const auto ar_end = std::chrono::steady_clock::now();
    if (std::getenv("HY4_DETAIL_TIMING") != nullptr) {
      const auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
      };
      std::fprintf(stderr, "[hy4] engram gather %.1f ar %.1f ms\n",
                   ms(gather_start, gather_end), ms(ar_start, ar_end));
    }
    CheckKernel(hy4_add_bias(engram_kv_dev_, l.engram_kv_b.as<float>(),
                             hidden * (hc + 1)),
                "engram kv bias");
    CheckKernel(hy4_engram_gate(hc_state_, engram_kv_dev_,
                                l.engram_gate.as<float>(),
                                l.engram_hc_scale.as<float>(),
                                l.engram_pre_gamma.as<float>(), hc, hidden,
                                1.1920929e-07F),
                "engram gate");
    (void)il;
  }

void Hy4Engine::Impl::EnsureVerifyScratch() {
    if (verify_hc_mixes_ != nullptr) return;
    const std::uint32_t hc = config_.hc_mult;
    const std::uint32_t hidden = config_.hidden_size;
    verify_hc_mixes_ = NewDevice<float>(
        static_cast<std::size_t>(kMaxBatchVerifyRows) * 2 * hc);
    verify_hc_pre_ =
        NewDevice<float>(static_cast<std::size_t>(kMaxBatchVerifyRows) * hc);
    verify_final_ =
        NewDevice<float>(static_cast<std::size_t>(kMaxBatchVerifyRows) * hidden);
    verify_rows_ =
        NewDevice<float>(static_cast<std::size_t>(kMaxBatchVerifyRows) * hidden);
    verify_logits_ = NewDevice<float>(
        static_cast<std::size_t>(kMaxBatchVerifyRows) * config_.vocab_size);
    verify_argmax_ = NewDevice<std::int32_t>(kMaxBatchVerifyRows);
    step_argmax_ = NewDevice<std::int32_t>(1);
  }

void Hy4Engine::Impl::EnsureHeadLocalHalf() {
    if (head_local_half_ != nullptr) return;
    const std::size_t bytes =
        static_cast<std::size_t>(config_.vocab_size / 2u) * sizeof(float);
    Check(hipMalloc(&head_local_half_, bytes == 0u ? 1u : bytes),
          "alloc head local half");
  }

void Hy4Engine::Impl::EnsureVerifyLogitScratch() {
    const std::uint32_t hc = config_.hc_mult;
    const std::uint32_t hidden = config_.hidden_size;
    const std::uint32_t half_vocab = config_.vocab_size / 2u;
    if (verify_sub_rows_ == nullptr) {
      Check(hipMalloc(&verify_sub_rows_,
                      static_cast<std::size_t>(kMaxBatchVerifyRows) * hidden *
                          sizeof(float)),
            "alloc verify sub rows");
    }
    if (verify_sel_dev_ == nullptr) {
      Check(hipMalloc(&verify_sel_dev_,
                      static_cast<std::size_t>(kMaxBatchVerifyRows) *
                          sizeof(std::uint32_t)),
            "alloc verify selected rows");
    }
    if (verify_half_logits_ == nullptr) {
      const std::size_t elems =
          static_cast<std::size_t>(kMaxBatchVerifyRows) * half_vocab;
      Check(hipMalloc(&verify_half_logits_,
                      (elems == 0u ? 1u : elems) * sizeof(float)),
            "alloc verify half logits");
    }
    if (verify_hc_rows_ == nullptr) {
      Check(hipMalloc(&verify_hc_rows_,
                      static_cast<std::size_t>(kMaxBatchVerifyRows) * hc *
                          hidden * sizeof(float)),
            "alloc verify hc rows");
    }
  }

void Hy4Engine::Impl::EnsureVerifyScatterLogits() {
    if (verify_scatter_logits_ != nullptr) return;
    const std::size_t elems =
        static_cast<std::size_t>(kMaxBatchVerifyRows) * config_.vocab_size;
    Check(hipMalloc(&verify_scatter_logits_,
                    (elems == 0u ? 1u : elems) * sizeof(float)),
          "alloc verify scatter logits");
  }

void Hy4Engine::Impl::EnsureVerifyLogitsPinned() const {
    const std::size_t cap =
        static_cast<std::size_t>(16u) * config_.vocab_size;
    if (verify_logits_pinned_ != nullptr &&
        verify_logits_pinned_floats_ >= cap) {
      return;
    }
    if (verify_logits_pinned_ != nullptr) {
      (void)hipHostFree(verify_logits_pinned_);
      verify_logits_pinned_ = nullptr;
      verify_logits_pinned_floats_ = 0u;
    }
    if (cap == 0u) return;
    if (hipHostMalloc(&verify_logits_pinned_, cap * sizeof(float)) ==
        hipSuccess) {
      verify_logits_pinned_floats_ = cap;
    } else {
      (void)hipGetLastError();
      verify_logits_pinned_ = nullptr;
      verify_logits_pinned_floats_ = 0u;
    }
  }

void Hy4Engine::Impl::CopyVerifyLogitsToHost(float* out, std::size_t row_offset,
                              std::size_t rows) const {
    if (verify_logits_ == nullptr || out == nullptr || rows == 0u) {
      throw std::runtime_error("no verify logits to copy");
    }
    const std::size_t vocab = config_.vocab_size;
    const std::size_t count = rows * vocab;
    const float* src =
        verify_logits_ + row_offset * static_cast<std::size_t>(vocab);
    if (rows <= 16u) {
      EnsureVerifyLogitsPinned();
      if (verify_logits_pinned_ != nullptr &&
          count <= verify_logits_pinned_floats_) {
        Check(hipMemcpyAsync(verify_logits_pinned_, src,
                             count * sizeof(float), hipMemcpyDeviceToHost,
                             nullptr),
              "verify logits pinned copy");
        Check(hipStreamSynchronize(nullptr), "verify logits pinned sync");
        CheckQueuedExchanges("copy verify logits");
        std::memcpy(out, verify_logits_pinned_, count * sizeof(float));
        return;
      }
    }
    Check(hipMemcpy(out, src, count * sizeof(float), hipMemcpyDeviceToHost),
          "verify logits copy");
    CheckQueuedExchanges("copy verify logits");
  }

void Hy4Engine::Impl::OutputHeadBatch(std::span<const std::uint32_t> pass_rows,
                       float* out_full_logits, float* out_final_norms) {
    const std::size_t k_rows = pass_rows.size();
    if (k_rows == 0u) return;
    const DeviceTensor& head = TargetHead();
    const std::uint32_t hc = config_.hc_mult;
    const std::uint32_t hidden = config_.hidden_size;
    const std::uint32_t vocab = config_.vocab_size;
    if (k_rows == 1u) {
      const float* state_row =
          b_hc_state_ +
          static_cast<std::size_t>(pass_rows[0]) * hc * hidden;
      OutputHead(state_row);
      if (out_full_logits != nullptr && out_full_logits != logits_) {
        Check(hipMemcpyAsync(out_full_logits, logits_,
                             static_cast<std::size_t>(vocab) * sizeof(float),
                             hipMemcpyDeviceToDevice, nullptr),
              "batch head single logits copy");
      }
      if (out_final_norms != nullptr && out_final_norms != final_norm_) {
        Check(hipMemcpyAsync(out_final_norms, final_norm_,
                             static_cast<std::size_t>(hidden) * sizeof(float),
                             hipMemcpyDeviceToDevice, nullptr),
              "batch head single norm copy");
      }
      return;
    }
    if (k_rows > kMaxBatchVerifyRows) {
      throw std::runtime_error("batch output head row count out of range");
    }
    const std::uint32_t world =
        comm_ && comm_->world_size() > 1 ? comm_->world_size() : 1u;
    const bool tp2_stitch =
        world == 2u && (vocab % 2u == 0u) &&
        k_rows <= kTpLogitsShardMaxRows && Step34HeadStitchEnvEnabled();
    if (world > 1u && k_rows <= kTpLogitsShardMaxRows && !tp2_stitch) {
      // Env-disabled / unsplittable legacy fallback: per-row OutputHead keeps
      // the old arithmetic and TP2 collective sequence byte-for-byte.
      for (std::size_t k = 0u; k < k_rows; ++k) {
        OutputHead(b_hc_state_ +
                   static_cast<std::size_t>(pass_rows[k]) * hc * hidden);
        if (out_full_logits != nullptr) {
          Check(hipMemcpyAsync(
                    out_full_logits + k * static_cast<std::size_t>(vocab),
                    logits_, static_cast<std::size_t>(vocab) * sizeof(float),
                    hipMemcpyDeviceToDevice, nullptr),
                "batch head fallback logits copy");
        }
        if (out_final_norms != nullptr) {
          Check(hipMemcpyAsync(
                    out_final_norms +
                        k * static_cast<std::size_t>(hidden),
                    final_norm_,
                    static_cast<std::size_t>(hidden) * sizeof(float),
                    hipMemcpyDeviceToDevice, nullptr),
                "batch head fallback norm copy");
        }
      }
      Check(hipStreamSynchronize(nullptr), "batch head fallback sync");
      return;
    }
    EnsureVerifyScratch();
    EnsureVerifyLogitScratch();
    const auto k32 = static_cast<std::uint32_t>(k_rows);
    Check(hipMemcpyAsync(verify_sel_dev_, pass_rows.data(),
                         k_rows * sizeof(std::uint32_t), hipMemcpyHostToDevice,
                         nullptr),
          "batch head rows upload");
    CheckKernel(hy4_gather_rows_f32(b_hc_state_, verify_sel_dev_,
                                    verify_hc_rows_, k32, hc * hidden,
                                    nullptr),
                "batch head hc gather");
    CheckKernel(hy4_rms_norm(verify_hc_rows_, nullptr, b_flat_, k32,
                             hc * hidden, config_.rms_eps),
                "batch head hc norm");
    DenseMatmulN(output_hc_fn_, b_flat_, verify_hc_mixes_, hc, k32,
                 hc * hidden);
    CheckKernel(hy4_hc_head_gate_batch(
                    verify_hc_mixes_, output_hc_scale_value_,
                    output_hc_base_.as<float>(), hc, config_.hc_eps, k32,
                    verify_hc_pre_),
                "batch head hc gate");
    CheckKernel(hy4_hc_reduce_batch(verify_hc_rows_, verify_hc_pre_, hc, hidden,
                                    k32, verify_final_),
                "batch head hc reduce");
    CheckKernel(hy4_rms_norm(verify_final_, output_norm_.as<float>(),
                             out_final_norms, k32, hidden, config_.rms_eps),
                "batch head output norm");
    if (tp2_stitch) {
      const std::uint32_t local_rows = vocab / 2u;
      const std::size_t row_bytes = RowBytes(head.type, hidden);
      DeviceTensor local = head;
      local.data = static_cast<char*>(head.data) +
                   static_cast<std::size_t>(rank_) * local_rows * row_bytes;
      local.rows = local_rows;
      DenseMatmulN(local, out_final_norms, verify_half_logits_, local_rows,
                   k32, hidden);
      Communicator::QueuedPartial q_head{};
      StartSliced(verify_half_logits_, k32 * local_rows, &q_head,
                  /*half=*/false);
      WaitGateAndStitchTp2Vocab(q_head, verify_half_logits_, nullptr,
                                out_full_logits, k32, local_rows,
                                "batch head wait", "batch head gate",
                                "batch head stitch");
    } else {
      DenseMatmulN(head, out_final_norms, out_full_logits, vocab, k32, hidden);
    }
    Check(hipStreamSynchronize(nullptr), "batch head sync");
    CheckQueuedExchanges("batch head");
  }

void Hy4Engine::Impl::ChunkArgmax(std::uint32_t T, std::vector<std::int32_t>* out,
                   bool need_full_logits, std::uint32_t first,
                   bool rank0_only_logits) {
    struct VerifyRowsGuard {
      std::vector<std::uint32_t>* rows;
      ~VerifyRowsGuard() {
        if (rows != nullptr) rows->clear();
      }
    } verify_rows_guard{&next_verify_logit_rows_};
    if (const bool trace = Hy4FileExists("/tmp/hy4-mixed-debug")) {
      (void)trace;
      std::fprintf(stderr, "[mixed] chunk_argmax T=%u first=%u\n", T, first);
      std::fflush(stderr);
    }
    // A mixed pass ends with the decode rows: only their last `T - first`
    // rows need a token, so the head sees just those. The scratch is sized
    // for a verify block, which bounds the decode rows, not the pass.
    if (first >= T || T - first > kMaxBatchVerifyRows) {
      throw std::runtime_error("verify row count out of range");
    }
    const std::uint32_t rows_out = T - first;
    const std::vector<std::uint32_t> requested_rows = next_verify_logit_rows_;
    const bool head_timing = std::getenv("HY4_DETAIL_TIMING") != nullptr ||
                             Hy4FileExists("/tmp/hy4-detail-timing");
    const auto h0 = std::chrono::steady_clock::now();
    const std::uint32_t hc = config_.hc_mult;
    const std::uint32_t hidden = config_.hidden_size;
    const std::uint32_t vocab = config_.vocab_size;
    float* const first_hc = b_hc_state_ + static_cast<std::size_t>(first) *
                                               hc * hidden;
    EnsureVerifyScratch();
    CheckKernel(hy4_rms_norm(first_hc, nullptr, b_flat_, rows_out, hc * hidden,
                             config_.rms_eps),
                "verify hc norm");
    DenseMatmulN(output_hc_fn_, b_flat_, verify_hc_mixes_, hc, rows_out,
                 hc * hidden);
    CheckKernel(hy4_hc_head_gate_batch(
                    verify_hc_mixes_, output_hc_scale_value_,
                    output_hc_base_.as<float>(), hc, config_.hc_eps, rows_out,
                    verify_hc_pre_),
                "verify hc gate");
    CheckKernel(hy4_hc_reduce_batch(first_hc, verify_hc_pre_, hc, hidden,
                                    rows_out, verify_final_),
                "verify hc reduce");
    CheckKernel(hy4_rms_norm(verify_final_, output_norm_.as<float>(),
                             verify_rows_, rows_out, hidden, config_.rms_eps),
                "verify output norm");
    const auto h1 = std::chrono::steady_clock::now();
    const DeviceTensor& head = TargetHead();
    const bool tp_active = comm_ && comm_->world_size() > 1;
    if (!need_full_logits) {
      HeadArgmaxRows(head, verify_rows_, verify_logits_, vocab, rows_out,
                     hidden, verify_argmax_, /*allow_tp_shard=*/true);
      out->resize(rows_out);
      Check(hipMemcpy(out->data(), verify_argmax_,
                      static_cast<std::size_t>(rows_out) * sizeof(std::int32_t),
                      hipMemcpyDeviceToHost),
            "verify argmax host");
    } else {
      for (const std::uint32_t idx : requested_rows) {
        if (idx >= rows_out) {
          throw std::runtime_error("verify logit row out of range");
        }
      }
      const bool subset_mode =
          !requested_rows.empty() && requested_rows.size() < rows_out;
      const std::uint32_t full_rows =
          subset_mode ? static_cast<std::uint32_t>(requested_rows.size())
                      : rows_out;
      const float* full_x = verify_rows_;
      std::uint32_t* out_sel_rows = nullptr;
      if (subset_mode) {
        // Exact greedy argmax for every row first, without materializing the
        // vocabulary logits of unselected rows.
        HeadArgmaxRows(head, verify_rows_, verify_logits_, vocab, rows_out,
                       hidden, verify_argmax_, /*allow_tp_shard=*/true);
        out->resize(rows_out);
        Check(hipMemcpy(out->data(), verify_argmax_,
                        static_cast<std::size_t>(rows_out) *
                            sizeof(std::int32_t),
                        hipMemcpyDeviceToHost),
              "verify argmax host");
        EnsureVerifyLogitScratch();
        Check(hipMemcpyAsync(verify_sel_dev_, requested_rows.data(),
                             static_cast<std::size_t>(full_rows) *
                                 sizeof(std::uint32_t),
                             hipMemcpyHostToDevice, nullptr),
              "verify selected rows upload");
        CheckKernel(hy4_gather_rows_f32(
                        verify_rows_, verify_sel_dev_, verify_sub_rows_,
                        full_rows, hidden, nullptr),
                    "verify gather selected rows");
        full_x = verify_sub_rows_;
        out_sel_rows = verify_sel_dev_;
      }
      // The TP2 shard decision is env-only and depends on shapes identical on
      // both ranks, never on a rank-local /tmp file.
      const bool shard_full_logits =
          comm_ && comm_->world_size() == 2 && (vocab % 2u == 0u) &&
          Step34TpHeadEnvEnabled() && full_rows <= kTpLogitsShardMaxRows;
      if (shard_full_logits) {
        EnsureVerifyLogitScratch();
        const std::uint32_t local_rows = vocab / 2u;
        const std::size_t row_bytes = RowBytes(head.type, hidden);
        DeviceTensor local = head;
        local.data = static_cast<char*>(head.data) +
                     static_cast<std::size_t>(rank_) * local_rows * row_bytes;
        local.rows = local_rows;
        DenseMatmulN(local, full_x, verify_half_logits_, local_rows, full_rows,
                     hidden);
        Communicator::QueuedPartial q_head{};
        StartSliced(verify_half_logits_, full_rows * local_rows, &q_head,
                    /*half=*/false);
        WaitGateAndStitchTp2Vocab(q_head, verify_half_logits_, out_sel_rows,
                                  verify_logits_, full_rows, local_rows,
                                  "verify head wait", "verify head gate",
                                  "verify head stitch");
        if (subset_mode) {
          Check(hipStreamSynchronize(nullptr), "verify head stitch sync");
        }
      } else if (rank0_only_logits && tp_active && rank_ != 0) {
        if (!subset_mode) out->assign(rows_out, 0);
      } else {
        if (!subset_mode) {
          DenseMatmulN(head, full_x, verify_logits_, vocab, full_rows, hidden);
        } else {
          EnsureVerifyScatterLogits();
          DenseMatmulN(head, full_x, verify_scatter_logits_, vocab, full_rows,
                       hidden);
          CheckKernel(hy4_scatter_rows_f32(
                          verify_scatter_logits_, out_sel_rows, verify_logits_,
                          full_rows, vocab, nullptr),
                      "verify scatter rows");
        }
      }
      if (!subset_mode) {
        if (rank0_only_logits && tp_active && rank_ != 0) {
          Check(hipStreamSynchronize(nullptr), "verify rank1 sync");
          out->assign(rows_out, 0);
        } else {
          CheckKernel(hy4_argmax_rows(verify_logits_, rows_out, vocab,
                                      verify_argmax_),
                      "verify full argmax");
          out->resize(rows_out);
          Check(hipMemcpy(out->data(), verify_argmax_,
                          static_cast<std::size_t>(rows_out) *
                              sizeof(std::int32_t),
                          hipMemcpyDeviceToHost),
                "verify argmax host");
        }
      }
    }
    CheckQueuedExchanges("verify chunk argmax");
    const auto h2 = std::chrono::steady_clock::now();
    if (Hy4FileExists("/tmp/hy4-mixed-debug")) {
      std::fprintf(stderr, "[mixed] chunk_argmax done rows=%u first=%d\n",
                   rows_out, rows_out > 0 ? out->at(0) : -1);
      std::fflush(stderr);
    }
    if (head_timing) {
      const auto h3 = std::chrono::steady_clock::now();
      const auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
      };
      std::fprintf(stderr,
                   "[verify] rows=%u hc=%.1f head=%.1f argmax=%.1f ms\n",
                   rows_out,
                   ms(h0, h1), ms(h1, h2), ms(h2, h3));
    }
  }

void Hy4Engine::Impl::SyncBatchSpec(std::span<int> firsts,
                     std::span<std::vector<int>> drafts,
                     std::uint32_t max_drafts) {
    if (firsts.size() != drafts.size() || firsts.empty()) {
      throw std::runtime_error("batch spec sync shape mismatch");
    }
    const std::uint32_t n = static_cast<std::uint32_t>(firsts.size());
    if (max_drafts > kMaxBatchVerifyRows) {
      throw std::runtime_error("batch spec width out of range");
    }
    for (const auto& draft : drafts) {
      if (draft.size() > max_drafts) {
        throw std::runtime_error("batch spec draft width out of range");
      }
    }
    if (!comm_ || comm_->world_size() <= 1) return;
    if (!NoStep6()) {
      const std::size_t stride = static_cast<std::size_t>(max_drafts) + 2;
      const std::size_t total_words = static_cast<std::size_t>(n) * stride;
      if (total_words <= 2 * kMaxBatchVerifyRows) {
        if (batch_draft_ids_ == nullptr) {
          batch_draft_ids_ = NewDevice<float>(kMaxBatchSyncWords);
        }
        std::vector<float> pkt(total_words, 0.0F);
        if (rank_ == 0) {
          for (std::uint32_t i = 0; i < n; ++i) {
            const std::size_t base = static_cast<std::size_t>(i) * stride;
            const std::uint32_t cnt =
                std::min<std::uint32_t>(static_cast<std::uint32_t>(drafts[i].size()),
                                        max_drafts);
            pkt[base] = static_cast<float>(cnt);
            pkt[base + 1] = static_cast<float>(firsts[i]);
            for (std::uint32_t j = 0; j < cnt; ++j) {
              pkt[base + 2 + j] = static_cast<float>(drafts[i][j]);
            }
          }
        }
        AllReduceHostSpan(pkt.data(), static_cast<std::uint32_t>(pkt.size()),
                          kArSync, batch_draft_ids_,
                          "batch draft sync upload",
                          "batch draft sync download");
        for (std::uint32_t i = 0; i < n; ++i) {
          const std::size_t base = static_cast<std::size_t>(i) * stride;
          std::uint32_t count = static_cast<std::uint32_t>(pkt[base] + 0.5F);
          if (count > max_drafts) count = max_drafts;
          firsts[i] = static_cast<int>(pkt[base + 1] + 0.5F);
          drafts[i].resize(count, 0);
          for (std::uint32_t j = 0; j < count; ++j) {
            drafts[i][j] = static_cast<int>(pkt[base + 2 + j] + 0.5F);
          }
        }
        return;
      }
    }
    // The confidence head can stop different rows at different slots on the
    // two replicated ranks. Synchronize the per-session counts first, then
    // resize both copies to rank 0's width before broadcasting the ids.
    if (batch_draft_counts_ == nullptr) {
      batch_draft_counts_ = NewDevice<float>(kMaxBatchVerifyRows);
    }
    std::vector<float> host_counts(n, 0.0F);
    if (rank_ == 0) {
      for (std::uint32_t i = 0; i < n; ++i) {
        host_counts[i] = static_cast<float>(drafts[i].size());
      }
    }
    AllReduceHostSpan(host_counts.data(), n, kArSync, batch_draft_counts_,
                      "batch draft counts upload",
                      "batch draft counts download");
    for (std::uint32_t i = 0; i < n; ++i) {
      std::uint32_t count =
          static_cast<std::uint32_t>(host_counts[i] + 0.5F);
      if (count > max_drafts) count = max_drafts;
      drafts[i].resize(count, 0);
    }
    const std::size_t stride = static_cast<std::size_t>(max_drafts) + 1;
    if (batch_draft_ids_ == nullptr) {
      batch_draft_ids_ = NewDevice<float>(kMaxBatchSyncWords);
    }
    std::vector<float> ids(static_cast<std::size_t>(n) * stride, 0.0F);
    if (rank_ == 0) {
      for (std::uint32_t i = 0; i < n; ++i) {
        const std::size_t base = static_cast<std::size_t>(i) * stride;
        ids[base] = static_cast<float>(firsts[i]);
        for (std::uint32_t j = 0; j < drafts[i].size(); ++j) {
          ids[base + 1 + j] = static_cast<float>(drafts[i][j]);
        }
      }
    }
    AllReduceHostSpan(ids.data(), static_cast<std::uint32_t>(ids.size()),
                      kArSync, batch_draft_ids_, "batch draft ids upload",
                      "batch draft ids download");
    for (std::uint32_t i = 0; i < n; ++i) {
      const std::size_t base = static_cast<std::size_t>(i) * stride;
      firsts[i] = static_cast<int>(ids[base] + 0.5F);
      for (std::uint32_t j = 0; j < drafts[i].size(); ++j) {
        drafts[i][j] = static_cast<int>(ids[base + 1 + j] + 0.5F);
      }
    }
  }

bool Hy4Engine::Impl::SyncRank0Flag(bool local_flag) {
    if (!comm_ || comm_->world_size() <= 1) return local_flag;
    if (draft_count_ == nullptr) draft_count_ = NewDevice<float>(1);
    float synced = (rank_ == 0 && local_flag) ? 1.0F : 0.0F;
    AllReduceHostSpan(&synced, 1, kArSync, draft_count_,
                      "rank0 flag sync upload", "rank0 flag sync download");
    return synced >= 0.5F;
  }

int Hy4Engine::Impl::SyncRank0Int(int local_value) {
    if (!comm_ || comm_->world_size() <= 1) return local_value;
    if (sync_int_pair_ == nullptr) sync_int_pair_ = NewDevice<float>(2);
    const std::uint32_t u =
        rank_ == 0 ? static_cast<std::uint32_t>(local_value) : 0u;
    float synced[2] = {static_cast<float>(u & 0xFFFFu),
                       static_cast<float>((u >> 16u) & 0xFFFFu)};
    AllReduceHostSpan(synced, 2, kArSync, sync_int_pair_,
                      "rank0 int sync upload", "rank0 int sync download");
    const std::uint32_t lo =
        static_cast<std::uint32_t>(synced[0] + 0.5F) & 0xFFFFu;
    const std::uint32_t hi =
        static_cast<std::uint32_t>(synced[1] + 0.5F) & 0xFFFFu;
    return static_cast<int>(lo | (hi << 16u));
  }

bool Hy4Engine::Impl::SyncTp2BoolAnd(bool local_enable) {
    if (!comm_ || comm_->world_size() != 2) return false;
    if (tp_vit_sync_ == nullptr) tp_vit_sync_ = NewDevice<float>(3);
    const float local_val = local_enable ? 1.0F : 0.0F;
    Check(hipMemcpy(tp_vit_sync_, &local_val, sizeof(local_val),
                    hipMemcpyHostToDevice),
          "tp vit bool sync upload");
    AllReduce(tp_vit_sync_, 1, kArSync);
    float synced = 0.0F;
    Check(hipMemcpy(&synced, tp_vit_sync_, sizeof(synced),
                    hipMemcpyDeviceToHost),
          "tp vit bool sync download");
    return synced >= 1.5F;
  }

std::vector<int> Hy4Engine::Impl::SpeculativeDecode(
      State& state, int token, std::uint32_t k, std::uint32_t* accepted_out,
      std::uint32_t* drafted_out, const Hy4Engine::ConstraintPicker* picker,
      bool first_fresh, int* synced_first,
      const Hy4Engine::SampleVerifier* verifier,
      std::uint32_t pld_max_k) {
    current_ = &state;
    if (k > kMaxDraft) throw std::runtime_error("bad draft width");
    const bool use_verifier = verifier != nullptr;
    const bool allow_corpus_ingest =
        !Step42DualBranchPldEnabled() || !use_verifier ||
        !verifier->random_sampling;
    const bool tp_active = comm_ && comm_->world_size() > 1;
    const bool is_rank0 = !tp_active || rank_ == 0;
    // Cache restore and other out-of-band entry points may not have a saved
    // row. Feed the pending token once in that case; normal decode always has
    // spec_h_ from the previous verify batch or from the final prefill row.
    bool consumed_pending = false;
    if (!state.spec_valid && first_fresh && comm_ && comm_->world_size() > 1) {
      if (draft_count_ == nullptr) draft_count_ = NewDevice<float>(1);
      const float local_tok = rank_ == 0 ? static_cast<float>(token) : 0.0F;
      Check(hipMemcpy(draft_count_, &local_tok, sizeof(local_tok),
                      hipMemcpyHostToDevice),
            "fresh pending sync upload");
      AllReduce(draft_count_, 1, kArSync);
      float synced_tok = 0.0F;
      Check(hipMemcpy(&synced_tok, draft_count_, sizeof(synced_tok),
                      hipMemcpyDeviceToHost),
            "fresh pending sync download");
      token = synced_tok >= 0.0F ? static_cast<int>(synced_tok + 0.5F) : 0;
    }
    if (synced_first != nullptr) *synced_first = token;
    int first = token;
    if (!state.spec_valid) {
      Evaluate(state, token, false);
      consumed_pending = true;
      if (step_argmax_ == nullptr) {
        step_argmax_ = NewDevice<std::int32_t>(1);
      }
      CheckKernel(hy4_argmax_rows(logits_, 1, config_.vocab_size, step_argmax_),
                  "step argmax");
      std::int32_t a32 = 0;
      Check(hipMemcpy(&a32, step_argmax_, sizeof(a32), hipMemcpyDeviceToHost),
            "step argmax host");
      first = static_cast<int>(a32);
    }
    const std::uint32_t base = static_cast<std::uint32_t>(state.tokens.size());
    const auto t_cycle0 = std::chrono::steady_clock::now();
    const auto t_draft0 = std::chrono::steady_clock::now();
    if (k > 7) k = 7;
    constexpr std::size_t kDraftSyncCap = 2u + 2u * kMaxTreeNodes;
    static_assert(kMaxTreeNodes == 16u);
    constexpr std::size_t kPldBypassSlot = 2u + (kMaxTreeNodes - 1u);
    constexpr std::size_t kModeSyncSlot = kDraftSyncCap - 1u;
    static_assert(kPldBypassSlot == 17u && kModeSyncSlot == 33u);
    const bool force_tree_verify = Hy4FileExists("/tmp/hy4-force-tree-verify");
    const bool has_grammar = use_verifier && verifier->has_constraint;
    const bool step20_grammar = has_grammar && Step20GrammarEnabled();
    // Keep the vision collectives symmetric before any rank-local /tmp tree
    // gate can short-circuit the chain; pure-text requests skip this entirely.
    const bool post_image_tree_ok =
        !state.HasVisionRope()
            ? current_->vision_prompt == nullptr
            : SyncRank0Flag(Step34PostVisionSpecEnabled() &&
                            PostImageTreeSafe(state));
    const bool use_tree_spec =
        (k > 1u || (k > 0u && force_tree_verify)) && picker == nullptr &&
        (!use_verifier || Step18TreeEnabled()) &&
        dfly_loaded_ && !dfly_corr_attn_ &&
        !Hy4FileExists("/tmp/hy4-no-dfly") &&
        !Hy4FileExists("/tmp/hy4-no-tree-spec") &&
        std::getenv("HY4_NO_TREE_SPEC") == nullptr && post_image_tree_ok;
    std::vector<int> drafts;
    std::uint32_t n_draft = 0;
    bool pld_bypass_used = false;
    auto t_draft1 = t_draft0;
    if (k > 0) {
      bool need_sync = true;
      bool grammar_fast_path = false;
      // Step 20 P1.2 zero-DFly2 grammar fast-forward: when steady-state
      // deterministic grammar forces >= min(k, 4) tokens, skip the DFly2
      // neural draft completely on both ranks and verify the forced chain.
      // Sync Rank 0's live toggle decision on TP2 so toggling /tmp mid-flight
      // can never cause a collective size mismatch between ranks.
      if (has_grammar && !first_fresh && !consumed_pending &&
          !force_tree_verify && verifier->draft_forced) {
        std::vector<int> forced = verifier->draft_forced(k);
        if (forced.size() >= std::min<std::uint32_t>(k, 4u)) {
          const bool allow_fast = SyncRank0Flag(step20_grammar);
          if (allow_fast) {
            drafts = std::move(forced);
            n_draft = static_cast<std::uint32_t>(drafts.size());
            t_draft1 = std::chrono::steady_clock::now();
            need_sync = false;
            grammar_fast_path = true;
          }
        }
      }
      if (grammar_fast_path) {
        // Forced grammar chain ready for direct linear verification.
      } else if (use_tree_spec) {
        // Step 30 Track 2: a freely sampling cycle may draft a compact Top-4
        // root fanout (`TIGHT_1.0`, default min_accept = 0.32, max_nodes = 5).
        // Only a verifier cycle whose verifier says `sampled_tree` takes this,
        // so greedy and grammar cycles keep the exact 0.34 / 0.20 numbers and
        // their canonical hashes.
        const bool sampled_tree =
            use_verifier && verifier != nullptr && verifier->sampled_tree;
        float min_accept =
            sampled_tree
                ? SampleFloatFile("/tmp/hy4-sampled-min-accept", 0.32F)
                : ((!NoStep6() && !NoStep6Policy()) ? 0.34F : 0.20F);
        if (const char* v = std::getenv("HY4_DFLY_MIN_ACCEPT")) {
          min_accept = std::strtof(v, nullptr);
        }
        if (std::FILE* f = std::fopen("/tmp/hy4-dfly-min-accept", "r")) {
          float file_value = 0.0F;
          if (std::fscanf(f, "%f", &file_value) == 1) min_accept = file_value;
          std::fclose(f);
        }
        DraftTree tree;
        bool tree_tp_synced = false;
        const bool step26_pld_env =
            !Hy4EnvTruthy("HY4_NO_STEP26") && !Hy4EnvTruthy("HY4_NO_STEP26_PLD");
        const bool allow_pld_pre_sync =
            !first_fresh && !consumed_pending && k >= 4u && !has_grammar &&
            (step26_pld_env || !use_verifier || k >= 7u);
        // A constrained request never takes the PLD bypass or cross-session
        // corpus grafting: its chain is repaired by the grammar verifier, and
        // grafting corpus tokens from other sessions into a constrained draft
        // tree alters verify-row shapes across server uptime.
        const bool can_pld_bypass =
            !NoStep15() && !NoStep15Pld() && !first_fresh &&
            !consumed_pending &&
            (state.pld_cooldown == 0u || CanBytePldHealDuringCooldown(state)) &&
            k >= 4u && !has_grammar &&
            (Step26PldEnabled() || !use_verifier || k >= 7u) &&
            !force_tree_verify;
        const std::uint32_t cur_local_mode =
            (comm_ && comm_->world_size() == 2) ? step39_local_dfly_mode_ : 0u;
        std::uint32_t next_local_mode = cur_local_mode;
        DflyDraftTree(state, first, k, min_accept, &tree, &tree_tp_synced,
                      can_pld_bypass, &pld_bypass_used, pld_max_k,
                      !has_grammar, sampled_tree, allow_pld_pre_sync,
                      &next_local_mode);
        if (has_grammar) {
          if (step20_grammar && verifier->repair_tree && is_rank0 &&
              verifier->repair_tree(tree.tokens, tree.parents, k)) {
            RebuildDraftTreeMeta(&tree);
          }
          // Authoritatively broadcast rank 0's constrained tree on TP2
          // unconditionally so live Step 20 toggles never desync collectives.
          tree_tp_synced = false;
        }
        t_draft1 = std::chrono::steady_clock::now();
        const bool mode1_pre_pld_synced =
            (cur_local_mode == 1u && tree_tp_synced && pld_bypass_used &&
             !has_grammar);
        const bool sync_drafts =
            mode1_pre_pld_synced
                ? false
                : ((cur_local_mode != 0u) ||
                   (!Hy4FileExists("/tmp/hy4-dfly-no-sync") &&
                    !(tree_tp_synced && !NoStep13() && !NoStep13Dfly())));
        if (comm_ && comm_->world_size() > 1 && sync_drafts) {
          if (draft_ids_ == nullptr) {
            draft_ids_ = NewDevice<float>(kDraftSyncCap);
          }
          std::vector<float> pkt(kDraftSyncCap, 0.0F);
          if (rank_ == 0) {
            const std::uint32_t cnt_m = std::max<std::uint32_t>(
                1u, std::min<std::uint32_t>(
                        static_cast<std::uint32_t>(tree.tokens.size()),
                        kMaxTreeNodes));
            pkt[0] = static_cast<float>(cnt_m);
            pkt[1] = static_cast<float>(first);
            for (std::uint32_t u = 1u; u < cnt_m; ++u) {
              pkt[2u + (u - 1u)] = static_cast<float>(tree.tokens[u]);
              pkt[2u + kMaxTreeNodes + (u - 1u)] =
                  static_cast<float>(tree.parents[u]);
            }
            pkt[kPldBypassSlot] = pld_bypass_used ? 1.0F : 0.0F;
            pkt[kModeSyncSlot] =
                10.0F + static_cast<float>(QueryRank0DesiredLocalDflyMode());
          }
          AllReduceHostSpan(pkt.data(),
                            static_cast<std::uint32_t>(kDraftSyncCap), kArSync,
                            draft_ids_, "tree draft sync upload",
                            "tree draft sync download");
          pld_bypass_used = (pkt[kPldBypassSlot] >= 0.5F);
          if (comm_->world_size() == 2 && pkt[kModeSyncSlot] >= 9.5F) {
            next_local_mode = std::min<std::uint32_t>(
                2u, static_cast<std::uint32_t>(
                        pkt[kModeSyncSlot] - 10.0F + 0.5F));
          }
          const std::uint32_t cnt_m = std::max<std::uint32_t>(
              1u, std::min<std::uint32_t>(
                      static_cast<std::uint32_t>(pkt[0] + 0.5F),
                      kMaxTreeNodes));
          first = pkt[1] >= 0.0F ? static_cast<int>(pkt[1] + 0.5F) : 0;
          tree.tokens.resize(cnt_m, 0);
          tree.parents.resize(cnt_m, -1);
          tree.tokens[0] = first;
          tree.parents[0] = -1;
          for (std::uint32_t u = 1u; u < cnt_m; ++u) {
            const float tf = pkt[2u + (u - 1u)];
            const float pf = pkt[2u + kMaxTreeNodes + (u - 1u)];
            tree.tokens[u] = tf >= 0.0F ? static_cast<int>(tf + 0.5F) : 0;
            const std::int32_t raw_p =
                pf >= 0.0F ? static_cast<std::int32_t>(pf + 0.5F) : 0;
            tree.parents[u] =
                (raw_p >= 0 && raw_p < static_cast<std::int32_t>(u)) ? raw_p
                                                                     : 0;
          }
          RebuildDraftTreeMeta(&tree);
        }
        if (comm_ && comm_->world_size() == 2) {
          step39_local_dfly_mode_ = next_local_mode;
        }
        need_sync = false;
        if (tree.has_branch || force_tree_verify) {
          const std::uint32_t m =
              static_cast<std::uint32_t>(tree.tokens.size());
          EnsureTreeScratch();
          {
            ScopedSpecVerifyFlag verify_guard(spec_verify_pass_);
            PrefillChunk(tree.tokens, false, nullptr, false, 0, &tree);
          }
          const auto t_prefill = std::chrono::steady_clock::now();
          std::vector<std::int32_t> argmax;
          ChunkArgmax(m, &argmax, use_verifier, 0, use_verifier);
          std::vector<float> tree_logits;
          if (use_verifier && is_rank0) {
            tree_logits.resize(static_cast<std::size_t>(m) *
                               config_.vocab_size);
            CopyVerifyLogitsToHost(tree_logits.data(), 0u, m);
          }
          const auto t_verify = std::chrono::steady_clock::now();
          if (std::getenv("HY4_DETAIL_TIMING") != nullptr ||
              Hy4FileExists("/tmp/hy4-detail-timing")) {
            const auto ms = [](auto a, auto b) {
              return std::chrono::duration<double, std::milli>(b - a).count();
            };
            std::fprintf(stderr,
                         "[hy4] spec cycle: draft %.1f verify %.1f "
                         "(layers %.1f head %.1f) ms\n",
                         ms(t_draft0, t_draft1), ms(t_draft1, t_verify),
                         ms(t_draft1, t_prefill), ms(t_prefill, t_verify));
          }
          std::vector<std::uint32_t> path_nodes = {0u};
          std::array<std::int32_t, kMaxTreeNodes> node_to_depth{};
          node_to_depth.fill(-1);
          node_to_depth[0] = 0;
          bool rescued_by_branch = false;
          std::uint32_t cur_u = 0u;
          int corrected = -1;
          if (!use_verifier) {
            while (true) {
              const std::int32_t target_tok = argmax[cur_u];
              std::int32_t first_child = -1;
              std::int32_t matched_child = -1;
              for (std::uint32_t u = cur_u + 1u; u < m; ++u) {
                if (tree.parents[u] != static_cast<std::int32_t>(cur_u))
                  continue;
                if (first_child < 0) first_child = static_cast<std::int32_t>(u);
                if (static_cast<std::int32_t>(tree.tokens[u]) == target_tok) {
                  matched_child = static_cast<std::int32_t>(u);
                  break;
                }
              }
              if (matched_child < 0) break;
              if (matched_child != first_child) rescued_by_branch = true;
              cur_u = static_cast<std::uint32_t>(matched_child);
              node_to_depth[cur_u] =
                  static_cast<std::int32_t>(path_nodes.size());
              path_nodes.push_back(cur_u);
            }
            corrected = static_cast<int>(argmax[path_nodes.back()]);
          } else {
            bool stopped = false;
            if (is_rank0) {
              const std::size_t vocab = config_.vocab_size;
              while (true) {
                const std::span<const float> row_logits(
                    tree_logits.data() + static_cast<std::size_t>(cur_u) * vocab,
                    vocab);
                bool is_stop = false;
                const int target_tok =
                    verifier->sample_row(row_logits, &is_stop);
                if (is_stop) {
                  corrected = target_tok;
                  stopped = true;
                  break;
                }
                const bool can_accept_more = (path_nodes.size() - 1u) < k;
                std::int32_t first_child = -1;
                std::int32_t matched_child = -1;
                if (can_accept_more) {
                  for (std::uint32_t u = cur_u + 1u; u < m; ++u) {
                    if (tree.parents[u] != static_cast<std::int32_t>(cur_u))
                      continue;
                    if (first_child < 0)
                      first_child = static_cast<std::int32_t>(u);
                    if (tree.tokens[u] == target_tok) {
                      matched_child = static_cast<std::int32_t>(u);
                      break;
                    }
                  }
                }
                if (matched_child < 0) {
                  corrected = target_tok;
                  break;
                }
                if (matched_child != first_child) rescued_by_branch = true;
                verifier->accept_token(target_tok);
                cur_u = static_cast<std::uint32_t>(matched_child);
                node_to_depth[cur_u] =
                    static_cast<std::int32_t>(path_nodes.size());
                path_nodes.push_back(cur_u);
              }
            }
            if (tp_active) {
              if (draft_ids_ == nullptr) {
                draft_ids_ = NewDevice<float>(kDraftSyncCap);
              }
              constexpr std::size_t kTreeDecWords = 3u + kMaxDraft;
              std::array<float, kTreeDecWords> pkt{};
              if (rank_ == 0) {
                const std::uint32_t acc =
                    static_cast<std::uint32_t>(path_nodes.size() - 1u);
                pkt[0] = static_cast<float>(acc);
                pkt[1] = static_cast<float>(corrected);
                pkt[2] = stopped ? 1.0F : 0.0F;
                for (std::uint32_t d = 0u; d < acc && d < kMaxDraft; ++d) {
                  pkt[3u + d] = static_cast<float>(path_nodes[1u + d]);
                }
              }
              AllReduceHostSpan(pkt.data(),
                                static_cast<std::uint32_t>(kTreeDecWords),
                                kArSync, draft_ids_,
                                "tree verify decision upload",
                                "tree verify decision download");
              if (rank_ != 0) {
                const std::uint32_t acc = std::min<std::uint32_t>(
                    k, pkt[0] >= 0.0F
                           ? static_cast<std::uint32_t>(pkt[0] + 0.5F)
                           : 0u);
                corrected =
                    pkt[1] >= -0.5F ? static_cast<int>(pkt[1] + 0.5F) : -1;
                path_nodes.resize(1u);
                node_to_depth.fill(-1);
                node_to_depth[0] = 0;
                for (std::uint32_t d = 0u; d < acc; ++d) {
                  const std::uint32_t u = std::min<std::uint32_t>(
                      m - 1u,
                      pkt[3u + d] >= 0.0F
                          ? static_cast<std::uint32_t>(pkt[3u + d] + 0.5F)
                          : 0u);
                  node_to_depth[u] =
                      static_cast<std::int32_t>(path_nodes.size());
                  path_nodes.push_back(u);
                }
              }
            }
            (void)stopped;
          }
          const std::uint32_t accepted =
              static_cast<std::uint32_t>(path_nodes.size() - 1u);
          const std::uint32_t count_acc = accepted + 1u;
          const std::uint32_t u_acc = path_nodes[accepted];
          bool non_linear = false;
          for (std::uint32_t d = 0u; d < count_acc; ++d) {
            if (path_nodes[d] != d) {
              non_linear = true;
              break;
            }
          }
          last_consumed_ = (consumed_pending ? 2U : 1U) + accepted;
          if (std::getenv("HY4_SPEC_DEBUG") != nullptr ||
              Hy4FileExists("/tmp/hy4-spec-debug")) {
            const auto ms = [](auto a, auto b) {
              return std::chrono::duration<double, std::milli>(b - a).count();
            };
            std::fprintf(stderr,
                         "[spec-tree] draft=%.1fms verify=%.1fms accepted=%u "
                         "max_d=%u nodes=%u branch=%d rescue=%d consumed=%u\n",
                         ms(t_draft0, t_draft1), ms(t_draft1, t_verify),
                         accepted, tree.max_depth, m,
                         tree.has_branch ? 1 : 0, rescued_by_branch ? 1 : 0,
                         last_consumed_);
            (void)t_cycle0;
          }
          if (non_linear) {
            if (run_layers_ > 64u) {
              throw std::runtime_error("too many layers for tree kv compact");
            }
            // Step 26 Track 1B: the accepted path compacts in one pass over
            // packed layer lists, one list per row format (the Q8 kernel has
            // no `kv_width` argument because its row is a fixed 672 bytes).
            Hy4TreeKvCompactMeta kv_meta{};
            Hy4TreeKvCompactMeta kv_meta_q8{};
            std::uint32_t n_f16 = 0u;
            std::uint32_t n_q8 = 0u;
            for (std::uint32_t il = 0u; il < run_layers_; ++il) {
              if (LayerUsesQ8Kv(il)) {
                kv_meta_q8.caches[n_q8] = state.kv_cache[il];
                kv_meta_q8.ring_cap[n_q8] = 0u;
                ++n_q8;
              } else {
                kv_meta.caches[n_f16] = state.kv_cache[il];
                kv_meta.ring_cap[n_f16] = layers_[il].is_swa ? SwaRows() : 0u;
                ++n_f16;
              }
            }
            for (std::uint32_t d = 0u; d < count_acc; ++d) {
              kv_meta.accepted_nodes[d] = path_nodes[d];
              kv_meta_q8.accepted_nodes[d] = path_nodes[d];
            }
            if (n_f16 > 0u) {
              CheckKernel(hy4_compact_tree_kv_f16(&kv_meta, n_f16, base,
                                                  count_acc,
                                                  config_.kv_row_width),
                          "tree kv compact");
            }
            if (n_q8 > 0u) {
              CheckKernel(hy4_compact_tree_kv_q8kv(&kv_meta_q8, n_q8, base,
                                                   count_acc),
                          "tree kv compact q8");
            }
          }
          const std::uint32_t keep = base + count_acc;
          const std::uint32_t kpool =
              std::max<std::uint32_t>(1u, config_.indexer_kpool);
          if (tree_idx_layers_ > 0u &&
              std::getenv("HY4_NO_INDEXER") == nullptr) {
            if (tree_idx_layers_ > 32u) {
              throw std::runtime_error(
                  "too many indexer layers for tree commit");
            }
            const std::uint32_t idx_w = config_.indexer_head_dim;
            const std::uint32_t old_pools = base / kpool;
            const std::uint32_t new_total_pools = keep / kpool;
            const std::uint32_t new_pools =
                new_total_pools > old_pools ? (new_total_pools - old_pools)
                                            : 0u;
            Hy4IdxTreeCommitMeta cmeta{};
            SetCommitRopeDelta(cmeta, state.rope_delta);
            for (std::uint32_t d = 0u; d < count_acc; ++d) {
              cmeta.accepted_nodes[d] = path_nodes[d];
            }
            std::uint32_t lay = 0u;
            for (std::uint32_t il = 0u; il < run_layers_; ++il) {
              if (!layers_[il].owns_indexer) continue;
              IndexerState& ix = state.indexers[il];
              const std::size_t tree_off =
                  static_cast<std::size_t>(lay) * kMaxTreeNodes * idx_w;
              cmeta.src_iv[lay] = tree_idx_iv_ + tree_off;
              cmeta.src_ig[lay] = tree_idx_ig_ + tree_off;
              cmeta.ape[lay] = layers_[il].indexer_kpool_ape.as<float>();
              cmeta.norm_weight[lay] =
                  layers_[il].indexer_kpool_norm.as<float>();
              cmeta.dst_iv[lay] = ix.iv;
              cmeta.dst_ig[lay] = ix.ig;
              cmeta.pool_out[lay] =
                  ix.pool + static_cast<std::size_t>(old_pools) * idx_w;
              cmeta.pool_f16_out[lay] =
                  ix.pool_f16 != nullptr
                      ? ix.pool_f16 +
                            static_cast<std::size_t>(old_pools) * idx_w
                      : nullptr;
              cmeta.pool_norm_out[lay] =
                  ix.pool_norm != nullptr ? ix.pool_norm + old_pools : nullptr;
              cmeta.theta_base[lay] = config_.RopeThetaFor(il);
              ++lay;
            }
            CheckKernel(hy4_indexer_commit_tree(
                            &cmeta, lay, count_acc, base, old_pools * kpool,
                            new_pools, kpool, idx_w, config_.rotary_dim,
                            config_.rms_eps, IndexerRingRows()),
                        "tree indexer commit");
            for (std::uint32_t il = 0u; il < run_layers_; ++il) {
              if (!layers_[il].owns_indexer) continue;
              IndexerState& ix = state.indexers[il];
              ix.pool_count = new_total_pools;
              const bool f16_ok = std::min(ix.pool_f16_synced, old_pools) ==
                                      old_pools &&
                                  ix.pool_f16 != nullptr &&
                                  ix.pool_norm != nullptr && idx_w == 128u;
              ix.pool_f16_synced =
                  f16_ok ? new_total_pools
                         : std::min(ix.pool_f16_synced, new_total_pools);
            }
          } else {
            const std::uint32_t new_total_pools = keep / kpool;
            for (auto& ix : state.indexers) {
              ix.pool_count = new_total_pools;
              ix.pool_f16_synced = std::min(ix.pool_f16_synced, ix.pool_count);
            }
          }
          state.tokens.resize(base);
          for (std::uint32_t d = 0u; d < count_acc; ++d) {
            state.tokens.push_back(tree.tokens[path_nodes[d]]);
          }
          // Step 26 Track 2: same corpus feed as the linear path, over the
          // accepted tree path only. The same state keeps one continuous run;
          // any tokens it staged from a batched cycle are flushed first, so the
          // single-stream continuation stays contiguous with them.
          if (allow_corpus_ingest && rank_ == 0u &&
              Step26CorpusEnabled() && state.tokens.size() > base) {
            FlushCorpusBuffer(state);
            std::vector<std::int32_t> fed(state.tokens.begin() + base,
                                          state.tokens.end());
            IngestStateContinuation(state, base, fed);
          }
          if (!state.dfly_taps.empty() && u_acc < state.dfly_tap_rows) {
            state.dfly_tap_row = u_acc;
            if (non_linear) {
              for (std::size_t slot = 0u; slot < state.dfly_taps.size();
                   ++slot) {
                if (state.dfly_tap_has_sel[slot * kHy4DflyTapRows + u_acc] !=
                    0) {
                  CheckKernel(hy4_remap_tree_cells(
                                  state.dfly_taps[slot] +
                                      static_cast<std::size_t>(u_acc) *
                                          state.dfly_tap_stride,
                                  state.dfly_tap_stride, base, m,
                                  node_to_depth.data()),
                              "tree tap remap");
                }
              }
            }
          } else {
            state.dfly_tap_rows = 0u;
          }
          Check(hipMemcpyAsync(
                    state.spec_h,
                    verify_rows_ +
                        static_cast<std::size_t>(u_acc) * config_.hidden_size,
                    static_cast<std::size_t>(config_.hidden_size) *
                        sizeof(float),
                    hipMemcpyDeviceToDevice, nullptr),
                "spec h tree advance");
          state.spec_valid = true;
          if (pld_bypass_used) {
            UpdatePldBypassCooldown(state, accepted);
          } else if (state.pld_cooldown > 0u) {
            --state.pld_cooldown;
            state.pld_just_broke_streak = false;
          }
          if (!pld_bypass_used && k >= 2u) {
            state.spec_acc_ema_milli =
                (state.spec_acc_ema_milli * 7u + accepted * 1000u + 4u) / 8u;
          }
          if (accepted_out != nullptr) *accepted_out = accepted;
          if (drafted_out != nullptr) {
            *drafted_out = std::min<std::uint32_t>(tree.max_depth, k);
          }
          if (synced_first != nullptr && !consumed_pending) {
            *synced_first = first;
          }
          std::vector<int> out;
          out.reserve(accepted + 1u + (consumed_pending ? 1u : 0u));
          if (consumed_pending) out.push_back(first);
          for (std::uint32_t d = 1u; d <= accepted; ++d) {
            out.push_back(tree.tokens[path_nodes[d]]);
          }
          out.push_back(corrected);
          return out;
        }
        // Step 26 Track 2: a PLD bypass chain (sync_pld_mode == 2) arrives here
        // with up to 15 tokens and no branch, so it must not be truncated to
        // the plan width `k`; the full chain enters linear verify (T <= 16).
        // Rank 0 already bounded `tree.tokens` by `pld_max_k` inside
        // DflyDraftTree, and the broadcast carried that length in
        // `sync_pld_len`, so Rank 1 must trust `pld_bypass_used` without
        // re-checking its own `Step26PldEnabled()` / `pld_max_k`: an
        // asymmetric /tmp/hy4-no-step26-pld would otherwise cap the chain
        // differently on the two ranks and desync the verify row count.
        const std::uint32_t linear_cap = pld_bypass_used ? kMaxPldChain : k;
        n_draft = std::min<std::uint32_t>(
            static_cast<std::uint32_t>(tree.tokens.size() - 1u), linear_cap);
        drafts.assign(tree.tokens.begin() + 1,
                      tree.tokens.begin() + 1 + n_draft);
      } else if (dfly_loaded_ && !Hy4FileExists("/tmp/hy4-no-dfly")) {
        // Both TP ranks run the drafter, so their collective sequences match.
        float min_accept = (!NoStep6() && !NoStep6Policy()) ? 0.34F : 0.20F;
        if (const char* v = std::getenv("HY4_DFLY_MIN_ACCEPT")) {
          min_accept = std::strtof(v, nullptr);
        }
        if (std::FILE* f = std::fopen("/tmp/hy4-dfly-min-accept", "r")) {
          float file_value = 0.0F;
          if (std::fscanf(f, "%f", &file_value) == 1) min_accept = file_value;
          std::fclose(f);
        }
        drafts = DflyDraft(state, first, k, min_accept);
        if (step20_grammar && verifier->repair_drafts && is_rank0) {
          (void)verifier->repair_drafts(drafts, k);
        }
      } else if (layers_.size() > config_.num_layers && mtp_e_ != nullptr) {
        drafts.assign(k, 0);
        int cur = first;
        // llama.cpp feeds each draft step the hidden state emitted by the
        // previous draft step, not the trunk row that seeded the chain.
        const float* draft_h = state.spec_h;
        for (std::uint32_t i = 0; i < k; ++i) {
          drafts[i] = MtpPredictNextImpl(cur, base + i, draft_h, false);
          cur = drafts[i];
          draft_h = final_norm_;
        }
      }
      if (need_sync) {
        // DFly2 may stop its block early at the confidence threshold; a shorter
        // verify pass is cheaper and leaves the remaining rows for a later cycle.
        n_draft = static_cast<std::uint32_t>(drafts.size());
        t_draft1 = std::chrono::steady_clock::now();
        // TP2: both ranks must verify the same drafts, so rank 0's chain is
        // broadcast before the batched pass.  The count is rank 0's too: both
        // ranks run the replicated drafter, but a confidence tie at the cutoff
        // must not make their row counts differ.
        const bool sync_drafts = !Hy4FileExists("/tmp/hy4-dfly-no-sync");
        if (comm_ && comm_->world_size() > 1 && sync_drafts) {
          if (!NoStep6()) {
            if (draft_ids_ == nullptr) {
              draft_ids_ = NewDevice<float>(kDraftSyncCap);
            }
            const std::size_t pkt_len = static_cast<std::size_t>(k) + 2;
            std::vector<float> pkt(pkt_len, 0.0f);
            if (rank_ == 0) {
              const std::uint32_t cnt = std::min(n_draft, k);
              pkt[0] = static_cast<float>(cnt);
              pkt[1] = static_cast<float>(first);
              for (std::uint32_t i = 0; i < cnt; ++i) {
                pkt[2 + i] = static_cast<float>(drafts[i]);
              }
            }
            Check(hipMemcpy(draft_ids_, pkt.data(), pkt_len * sizeof(float),
                            hipMemcpyHostToDevice),
                  "draft sync upload");
            AllReduce(draft_ids_, static_cast<std::uint32_t>(pkt_len), kArSync);
            Check(hipMemcpy(pkt.data(), draft_ids_, pkt_len * sizeof(float),
                            hipMemcpyDeviceToHost),
                  "draft sync download");
            n_draft = std::min<std::uint32_t>(
                static_cast<std::uint32_t>(pkt[0] + 0.5f), k);
            first = static_cast<int>(pkt[1] + 0.5f);
            drafts.resize(n_draft, 0);
            for (std::uint32_t i = 0; i < n_draft; ++i) {
              drafts[i] = static_cast<int>(pkt[2 + i] + 0.5f);
            }
          } else {
            if (draft_count_ == nullptr) draft_count_ = NewDevice<float>(1);
            const float local_count =
                rank_ == 0 ? static_cast<float>(n_draft) : 0.0F;
            Check(hipMemcpy(draft_count_, &local_count, sizeof(local_count),
                            hipMemcpyHostToDevice),
                  "draft count upload");
            AllReduce(draft_count_, 1, kArSync);
            float count = 0.0F;
            Check(hipMemcpy(&count, draft_count_, sizeof(count),
                            hipMemcpyDeviceToHost),
                  "draft count download");
            n_draft = static_cast<std::uint32_t>(count + 0.5F);
            if (n_draft > k) n_draft = k;
            drafts.resize(n_draft, 0);
            if (n_draft > 0) {
              std::vector<float> ids(static_cast<std::size_t>(n_draft) + 1,
                                     0.0f);
              if (rank_ == 0) {
                ids[0] = static_cast<float>(first);
                for (std::uint32_t i = 0; i < n_draft; ++i) {
                  ids[i + 1] = static_cast<float>(drafts[i]);
                }
              }
              if (draft_ids_ == nullptr) {
                draft_ids_ = NewDevice<float>(kDraftSyncCap);
              }
              Check(hipMemcpy(draft_ids_, ids.data(),
                              ids.size() * sizeof(float),
                              hipMemcpyHostToDevice),
                    "draft ids upload");
              AllReduce(draft_ids_, static_cast<std::uint32_t>(ids.size()),
                        kArSync);
              Check(hipMemcpy(ids.data(), draft_ids_,
                              ids.size() * sizeof(float),
                              hipMemcpyDeviceToHost),
                    "draft ids download");
              first = static_cast<int>(ids[0] + 0.5f);
              for (std::uint32_t i = 0; i < n_draft; ++i) {
                drafts[i] = static_cast<int>(ids[i + 1] + 0.5f);
              }
            }
          }
        }
      }
    }
    std::vector<int> batch;
    batch.reserve(n_draft + 1);
    batch.push_back(first);
    for (int d : drafts) batch.push_back(d);
    std::vector<std::int32_t> argmax;
    // Step 26: draft rows are not committed history, so the shared corpus only
    // sees the accepted slice after verification below.
    {
      ScopedSpecVerifyFlag verify_guard(spec_verify_pass_);
      PrefillChunk(batch, false, nullptr);
    }
    const auto t_prefill = std::chrono::steady_clock::now();
    const bool constrained = picker != nullptr;
    const bool need_logits = constrained || use_verifier;
    ChunkArgmax(static_cast<std::uint32_t>(batch.size()), &argmax, need_logits,
                0, use_verifier);
    std::vector<float> constraint_logits;
    if (constrained || (use_verifier && is_rank0)) {
      constraint_logits.resize(batch.size() * config_.vocab_size);
      CopyVerifyLogitsToHost(constraint_logits.data(), 0u, batch.size());
    }
    const auto t_verify = std::chrono::steady_clock::now();
    if (std::getenv("HY4_DETAIL_TIMING") != nullptr ||
        Hy4FileExists("/tmp/hy4-detail-timing")) {
      const auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
      };
      std::fprintf(stderr,
                   "[hy4] spec cycle: draft %.1f verify %.1f "
                   "(layers %.1f head %.1f) ms\n",
                   ms(t_draft0, t_draft1), ms(t_draft1, t_verify),
                   ms(t_draft1, t_prefill), ms(t_prefill, t_verify));
    }
    std::uint32_t accepted = 0;
    int corrected = -1;
    if (use_verifier) {
      bool stopped = false;
      if (is_rank0) {
        const std::size_t vocab = config_.vocab_size;
        while (accepted < n_draft) {
          const std::span<const float> row_logits(
              constraint_logits.data() +
                  static_cast<std::size_t>(accepted) * vocab,
              vocab);
          bool is_stop = false;
          const int target_tok = verifier->sample_row(row_logits, &is_stop);
          if (is_stop) {
            corrected = target_tok;
            stopped = true;
            break;
          }
          if (target_tok != drafts[accepted]) {
            corrected = target_tok;
            break;
          }
          verifier->accept_token(target_tok);
          ++accepted;
        }
        if (!stopped && corrected < 0) {
          const std::span<const float> row_logits(
              constraint_logits.data() +
                  static_cast<std::size_t>(accepted) * vocab,
              vocab);
          bool is_stop = false;
          corrected = verifier->sample_row(row_logits, &is_stop);
          stopped = is_stop;
        }
      }
      if (tp_active) {
        if (draft_ids_ == nullptr) {
          draft_ids_ = NewDevice<float>(kDraftSyncCap);
        }
        std::array<float, 3> pkt{};
        if (rank_ == 0) {
          pkt[0] = static_cast<float>(accepted);
          pkt[1] = static_cast<float>(corrected);
          pkt[2] = stopped ? 1.0F : 0.0F;
        }
        Check(hipMemcpy(draft_ids_, pkt.data(), sizeof(pkt),
                        hipMemcpyHostToDevice),
              "linear verify decision upload");
        AllReduce(draft_ids_, 3u, kArSync);
        Check(hipMemcpy(pkt.data(), draft_ids_, sizeof(pkt),
                        hipMemcpyDeviceToHost),
              "linear verify decision download");
        if (rank_ != 0) {
          accepted = std::min<std::uint32_t>(
              n_draft,
              pkt[0] >= 0.0F ? static_cast<std::uint32_t>(pkt[0] + 0.5F) : 0u);
          corrected = pkt[1] >= -0.5F ? static_cast<int>(pkt[1] + 0.5F) : -1;
        }
      }
      (void)stopped;
      if (corrected < 0) {
        throw std::runtime_error("sample verifier returned no token");
      }
    } else if (!constrained) {
      while (accepted < n_draft &&
             argmax[accepted] == static_cast<std::int32_t>(drafts[accepted])) {
        ++accepted;
      }
      corrected = static_cast<int>(argmax[accepted]);
    } else {
      // Each row's allowed set depends on the prefix above it, so the chain is
      // walked once and stops at the first row the constraint would not pick.
      // The caller already accepted the pending token, so the picker's start
      // state sits after it; only a freshly sampled `first` is still ahead.
      std::vector<int> prefix;
      prefix.reserve(static_cast<std::size_t>(n_draft) + 1);
      if (first_fresh) prefix.push_back(first);
      const std::size_t vocab = config_.vocab_size;
      const auto pick = [&](std::uint32_t row) {
        return (*picker)(
            prefix, std::span<const float>(
                        constraint_logits.data() +
                            static_cast<std::size_t>(row) * vocab,
                        vocab));
      };
      while (accepted < n_draft) {
        const int masked = pick(accepted);
        if (masked != drafts[accepted]) break;
        prefix.push_back(masked);
        ++accepted;
      }
      corrected = pick(accepted);
      if (Hy4FileExists("/tmp/hy4-cons-debug")) {
        std::fprintf(stderr,
                     "[cons] first=%d pending=%d ndraft=%u accepted=%u "
                     "corrected=%d prefix=%zu\n",
                     first, first_fresh ? 1 : 0, n_draft, accepted,
                     corrected, prefix.size());
        std::fflush(stderr);
      }
      if (corrected < 0) {
        throw std::runtime_error("constraint picker returned no token");
      }
    }
    last_consumed_ = (consumed_pending ? 2U : 1U) + accepted;
    if (std::getenv("HY4_SPEC_DEBUG") != nullptr ||
        Hy4FileExists("/tmp/hy4-spec-debug")) {
      const auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
      };
      std::fprintf(stderr,
                   "[spec-eng] draft=%.1fms verify=%.1fms accepted=%u k=%u "
                   "hit0=%d hit1=%d consumed=%u\n",
                   ms(t_draft0, t_draft1), ms(t_draft1, t_verify), accepted,
                   n_draft,
                   n_draft > 0 && argmax[0] == drafts[0] ? 1 : 0,
                   n_draft > 1 ? (argmax[1] == drafts[1] ? 1 : 0) : -1,
                   last_consumed_);
      (void)t_cycle0;
    }
    const std::uint32_t keep = base + 1 + accepted;
    if (state.tokens.size() > keep) state.tokens.resize(keep);
    // Step 26 Track 2: feed the tokens this cycle actually committed to the
    // rank-0 cross-session corpus (the rejected draft rows were truncated).
    // Consecutive cycles of the same state continue one seamless run, and any
    // tokens this state staged from a batched cycle are flushed first so the
    // single-stream continuation stays contiguous with them.
    if (allow_corpus_ingest && rank_ == 0u && Step26CorpusEnabled() &&
        keep > base) {
      FlushCorpusBuffer(state);
      std::vector<std::int32_t> fed(state.tokens.begin() + base,
                                    state.tokens.begin() + keep);
      IngestStateContinuation(state, base, fed);
    }
    if (!state.dfly_taps.empty()) {
      if (accepted >= state.dfly_tap_base &&
          accepted < state.dfly_tap_base + state.dfly_tap_rows) {
        state.dfly_tap_row = accepted - state.dfly_tap_base;
      } else {
        state.dfly_tap_rows = 0;
      }
    }
    const std::uint32_t kpool = config_.indexer_kpool;
    for (auto& ix : state.indexers) {
      ix.pool_count = keep / kpool;
      ix.pool_f16_synced = std::min(ix.pool_f16_synced, ix.pool_count);
    }
    // The next cycle pairs the corrected pending token with the trunk hidden
    // state of the last consumed token. ChunkArgmax computed exactly that row
    // for every verify position, so no extra single-token pass is needed.
    Check(hipMemcpyAsync(state.spec_h,
                         verify_rows_ + static_cast<std::size_t>(accepted) *
                                            config_.hidden_size,
                         static_cast<std::size_t>(config_.hidden_size) *
                             sizeof(float),
                         hipMemcpyDeviceToDevice, nullptr),
          "spec h advance");
    state.spec_valid = true;
    if (pld_bypass_used) {
      UpdatePldBypassCooldown(state, accepted);
    } else if (state.pld_cooldown > 0u) {
      --state.pld_cooldown;
      state.pld_just_broke_streak = false;
    }
    if (!pld_bypass_used && k >= 2u) {
      state.spec_acc_ema_milli =
          (state.spec_acc_ema_milli * 7u + accepted * 1000u + 4u) / 8u;
    }
    if (accepted_out != nullptr) *accepted_out = accepted;
    if (drafted_out != nullptr) *drafted_out = n_draft;
    if (synced_first != nullptr && !consumed_pending) {
      *synced_first = first;
    }
    std::vector<int> out;
    // `token` was already selected/emitted by the caller. In steady state the
    // corrected token from the previous cycle is exactly that pending token, so
    // re-emitting it here would duplicate output. The fallback path has one
    // extra freshly sampled token (`first`) that the caller has not seen yet.
    out.reserve(accepted + 1 + (consumed_pending ? 1 : 0));
    if (consumed_pending) out.push_back(first);
    for (std::uint32_t i = 0; i < accepted; ++i) out.push_back(drafts[i]);
    out.push_back(corrected);
    return out;
  }

void Hy4Engine::Impl::PrefillChunk(std::span<const int> tokens, bool want_logits,
                    std::vector<std::int32_t>* chunk_argmax,
                    bool need_full_logits,
                    std::uint32_t argmax_first,
                    const DraftTree* tree,
                    bool rank0_only_logits,
                    bool want_prefill_logits,
                    std::span<const std::uint32_t> capture_boundaries) {
    if (current_ == nullptr) throw std::runtime_error("no session state");
    // Step 32 transient in-pass capture state belongs to this pass only.
    current_->in_pass_positions.clear();
    current_->in_pass_privates.clear();
    current_->capture_boundary_index.reset();
    if (ar_gate_counters_ == nullptr) {
      Check(hipMalloc(&ar_gate_counters_, kGateWords * sizeof(std::uint32_t)),
            "ar gate counters");
      ResetGateCounters();
    }
    if (ar_recheck_counters_ == nullptr) {
      Check(hipMalloc(&ar_recheck_counters_, 8 * sizeof(std::uint32_t)),
            "ar recheck counters");
      ResetRecheckCounters();
    }
    const bool nan_check = std::getenv("HY4_NAN_CHECK") != nullptr;
    // HY4_AR_PROBES alone probes only the all-reduces: nothing else runs in
    // between, which was seen to hide the fault the probes are after.
    const bool ar_only = !nan_check && std::getenv("HY4_AR_PROBES") != nullptr;
    if ((nan_check || ar_only) && nan_flags_ == nullptr) {
      layer_probes_ = nan_check;
      if (const char* v = std::getenv("HY4_NAN_FOCUS")) {
        // "N": the first N layers; "A-B": layers A to B; "1,11,21": those
        // layers. At most kFocusLayers of them.
        std::vector<std::uint32_t> layers;
        if (std::strchr(v, ',') != nullptr) {
          for (const char* p = v; *p != '\0';) {
            const long n = std::strtol(p, const_cast<char**>(&p), 10);
            if (n >= 0 && n < static_cast<long>(run_layers_)) {
              layers.push_back(static_cast<std::uint32_t>(n));
            }
            if (*p == ',') ++p; else break;
          }
        } else {
          const long first = std::atol(v);
          const char* dash = std::strchr(v, '-');
          const long last = dash != nullptr ? std::atol(dash + 1) : first - 1;
          for (long n = std::max<long>(0, first);
               n <= std::min<long>({last, run_layers_ - 1,
                                    first + static_cast<long>(kFocusLayers) - 1});
               ++n) {
            layers.push_back(static_cast<std::uint32_t>(n));
          }
        }
        layers.resize(std::min<std::size_t>(layers.size(), kFocusLayers));
        focus_index_.assign(run_layers_, -1);
        for (std::size_t at = 0; at < layers.size(); ++at) {
          focus_index_[layers[at]] = static_cast<int>(at);
        }
        focus_layers_ = static_cast<std::uint32_t>(layers.size());
        // HY4_NAN_FOCUS_MASK, as a hex number, keeps only those probes on
        // every row; the others read the last row as usual.
        if (const char* mask = std::getenv("HY4_NAN_FOCUS_MASK")) {
          focus_mask_ = static_cast<std::uint32_t>(std::strtoul(mask, nullptr, 16));
        }
      }
      if (focus_layers_ != 0) {
        Check(hipMalloc(&focus_, static_cast<std::size_t>(kFocusLayers) * kNanProbes *
                                   3 * sizeof(std::uint32_t)),
              "nan focus");
        focus_maxabs_ = NewDevice<int>(1);
        ArmFocus();
      }
      // Probes per layer, then the output head's final-norm and logits
      // slots after them. Per layer, on the last row: 0 the attention output
      // after its reduce, 1 the residual after attention, 2 the block output
      // after the FFN, 3 the residual after the FFN, 4 the normalized Engram
      // rows, 5 the Engram KV, 6 the residual after the Engram gate, 7 the
      // attention output before its reduce, 8 the FFN input norm, 9 the
      // attention input norm, 10 the attention core output, 11 after its wv
      // projection, 12 after its gate, 13 the absorbed query, 14 the
      // attention hyper-connection mixes.
      const std::size_t slots =
          static_cast<std::size_t>(run_layers_) * kNanProbes + 2 +
          kArProbeSlots;
      Check(hipMalloc(&nan_flags_, slots * sizeof(std::uint32_t)),
            "nan flags");
      Check(hipMemset(nan_flags_, 0, slots * sizeof(std::uint32_t)),
            "nan flags clear");
      ar_diag_ = nan_flags_ + slots - kArProbeSlots;
      ar_maxabs_ = reinterpret_cast<int*>(ar_diag_ + 9);
      ResetArProbes();
    }
    if (layer_probes_ && row_heads_ == nullptr) {
      // The last row's buffers of every layer, see ArchiveRow.
      archive_heads_ =
          *std::max_element(config_.heads.begin(), config_.heads.end());
      archive_cells_ = 1;
      for (std::uint32_t il = 0; il < run_layers_; ++il) {
        if (layers_[il].owns_indexer) {
          archive_cells_ = std::max(
              archive_cells_,
              std::max<std::uint32_t>(
                  1, config_.indexer_top_k / config_.indexer_kpool -
                         (config_.indexer_select_tail ? 1U : 0U)) *
                      config_.indexer_kpool +
                  config_.indexer_kpool);
        }
      }
      const std::size_t layers = run_layers_;
      const std::size_t width = config_.hidden_size;
      row_norm_ = NewDevice<float>(layers * width);
      row_out_ = NewDevice<float>(layers * width);
      row_q_ = NewDevice<std::uint16_t>(layers * archive_heads_ *
                                        config_.kv_row_width);
      row_heads_ = NewDevice<float>(layers * archive_heads_ *
                                    config_.kv_lora_rank);
      row_cells_ = NewDevice<std::int32_t>(layers * archive_cells_);
    }
    const std::uint32_t T = static_cast<std::uint32_t>(tokens.size());
    if (T == 0 || T > scratch_chunk_tokens()) {
      throw std::runtime_error("invalid prefill chunk");
    }
    const bool batch_mode = !batch_states_.empty();
    const bool batch_tree_mode = batch_mode && !batch_trees_.empty();
    const bool tree_mode = tree != nullptr;
    if (batch_mode || T <= kBatchMetaMaxTokens) batch_meta_slot_ ^= 1u;
    std::vector<std::uint32_t> tok_pos(T);
    std::vector<std::uint32_t> tok_state(T, 0);
    if (batch_mode) {
      if (batch_token_state_.size() != T) {
        throw std::runtime_error("batch token/state size mismatch");
      }
      if (!batch_token_pos_.empty() && batch_token_pos_.size() != T) {
        throw std::runtime_error("batch token/position size mismatch");
      }
      for (std::uint32_t t = 0; t < T; ++t) {
        tok_state[t] = batch_token_state_[t];
        if (tok_state[t] >= batch_states_.size()) {
          throw std::runtime_error("batch state index out of range");
        }
        tok_pos[t] = batch_token_pos_.empty()
                         ? static_cast<std::uint32_t>(
                               batch_states_[tok_state[t]]->tokens.size())
                         : batch_token_pos_[t];
      }
    } else {
      for (std::uint32_t t = 0; t < T; ++t) {
        tok_pos[t] = static_cast<std::uint32_t>(current_->tokens.size()) + t;
      }
    }
    const std::uint32_t start_pos =
        batch_mode ? tok_pos[0]
                   : static_cast<std::uint32_t>(current_->tokens.size());
    // Step 44 Track 44A: notify the cache adapter's mutation guard before any
    // GPU kernel writes KV or indexer rows. Normal append sits at or past the
    // borrowed bound, so Guard() returns in O(1); rollback/tree rewrites below
    // the bound materialize borrowed rows before they can be touched.
    if (batch_mode) {
      const std::size_t ns = batch_states_.size();
      std::array<std::uint32_t, kBatchMetaMaxStates> min_pos{};
      min_pos.fill(std::numeric_limits<std::uint32_t>::max());
      for (std::uint32_t t = 0; t < T; ++t) {
        const std::uint32_t s = tok_state[t];
        if (s < ns && s < min_pos.size()) {
          min_pos[s] = std::min(min_pos[s], tok_pos[t]);
        }
      }
      for (std::size_t s = 0; s < ns && s < min_pos.size(); ++s) {
        if (batch_states_[s] != nullptr &&
            min_pos[s] != std::numeric_limits<std::uint32_t>::max() &&
            batch_states_[s]->on_overwrite) {
          batch_states_[s]->on_overwrite(min_pos[s], context_);
        }
      }
    } else if (current_->on_overwrite) {
      current_->on_overwrite(start_pos, context_);
    }
    const bool has_in_pass = !capture_boundaries.empty();
    std::vector<std::uint32_t> in_pass_rows;
    if (has_in_pass) {
      if ((batch_mode && argmax_first == 0u) || tree_mode) {
        throw std::invalid_argument(
            "in-pass checkpoints require single-stream or mixed prefill");
      }
      if (capture_boundaries.size() > Hy4Engine::kMaxInPassCheckpoints) {
        throw std::invalid_argument("too many in-pass checkpoints");
      }
      in_pass_rows.reserve(capture_boundaries.size());
      std::uint32_t previous = start_pos;
      const std::uint32_t limit =
          start_pos + (batch_mode ? argmax_first : T);
      for (const std::uint32_t boundary : capture_boundaries) {
        if (boundary <= previous || boundary >= limit) {
          throw std::invalid_argument(
              "in-pass checkpoint boundaries must be strictly increasing and "
              "inside the chunk");
        }
        previous = boundary;
        in_pass_rows.push_back(boundary - 1u - start_pos);
      }
    }
    if (batch_mode && !batch_states_.empty() && batch_states_[0] != nullptr) {
      current_ = batch_states_[0];
    }
    const std::uint32_t in_pass_dfly_slots = DflyLayerCount();
    const std::uint32_t in_pass_tap_stride = IndexerCellCapacity();
    const bool in_pass_tap_capture =
        has_in_pass && dfly_loaded_ && !current_->dfly_taps.empty() &&
        current_->dfly_taps.size() == DflyLayerCount() &&
        current_->dfly_tap_stride == in_pass_tap_stride &&
        in_pass_dfly_slots > 0u && in_pass_tap_stride > 0u;
    std::vector<std::vector<std::int32_t>> in_pass_tap_cells;
    std::vector<std::uint8_t> in_pass_tap_has_sel;
    if (in_pass_tap_capture) {
      in_pass_tap_cells.assign(
          in_pass_rows.size(),
          std::vector<std::int32_t>(
              static_cast<std::size_t>(in_pass_dfly_slots) *
                  in_pass_tap_stride,
              0));
      in_pass_tap_has_sel.assign(
          in_pass_rows.size() * in_pass_dfly_slots, 0u);
    }
    // Capture one boundary row's DFly target-indexer cells from a layer's pass
    // buffers into the per-boundary host staging slots without touching
    // state.dfly_taps (the final chunk tail stays intact). `row_base` is the
    // chunk-local first row of `rows` (nonzero for dual-wave's second half).
    const auto capture_in_pass_taps =
        [&](std::uint32_t il, std::uint32_t rows, std::uint32_t fast,
            const std::int32_t* cells, std::uint32_t cell_stride,
            bool indexed_by_t, std::uint32_t row_base) {
          if (!in_pass_tap_capture || cells == nullptr) return;
          const int slot = DflyTapSlot(il);
          if (slot < 0 ||
              static_cast<std::uint32_t>(slot) >= in_pass_dfly_slots) {
            return;
          }
          for (std::size_t i = 0; i < in_pass_rows.size(); ++i) {
            const std::uint32_t row = in_pass_rows[i];
            if (row < row_base || row >= row_base + rows || row >= T) continue;
            if (tok_pos[row] < cell_stride) continue;
            const std::uint32_t local = row - row_base;
            if (local < fast) continue;
            const std::size_t src_row = static_cast<std::size_t>(
                indexed_by_t ? local : (local - fast));
            std::int32_t* dst =
                in_pass_tap_cells[i].data() +
                static_cast<std::size_t>(slot) * in_pass_tap_stride;
            Check(hipMemcpyAsync(
                      dst, cells + src_row * cell_stride,
                      static_cast<std::size_t>(in_pass_tap_stride) *
                          sizeof(std::int32_t),
                      hipMemcpyDeviceToHost, nullptr),
                  "in-pass dfly tap capture");
            in_pass_tap_has_sel[i * in_pass_dfly_slots +
                                static_cast<std::size_t>(slot)] = 1u;
          }
        };
    const std::uint32_t kpool =
        std::max<std::uint32_t>(1, config_.indexer_kpool);
    const std::uint32_t ring_rows = IndexerRingRows();
    Hy4IdxTreeMeta tree_meta_host{};
    std::vector<std::int32_t> tree_q_pos_host;
    std::vector<std::uint64_t> tree_anc_host;
    std::uint32_t tree_old_pool_count = 0u;
    std::uint32_t n_tree_pools = 0u;
    const std::uint32_t tree_max_pools = std::max<std::uint32_t>(
        1u, config_.indexer_top_k / kpool -
                (config_.indexer_select_tail ? 1U : 0U));
    const std::uint32_t tree_mask_cells = tree_max_pools * kpool + kpool;
    if (tree_mode) {
      const bool vision_tree_ok =
          !current_->HasVisionRope() ||
          (start_pos >= current_->rope_prefix_len &&
           ((start_pos / kpool) * kpool) >= current_->rope_prefix_len);
      if (batch_mode || T > kMaxTreeNodes || tree->tokens.size() != T ||
          tree->parents.size() != T || tree->depths.size() != T ||
          tree->anc_packed.size() != T || !vision_tree_ok) {
        throw std::runtime_error("invalid draft tree prefill state");
      }
      EnsureTreeScratch();
      tree_old_pool_count = start_pos / kpool;
      tree_q_pos_host.resize(T);
      tree_anc_host.resize(T);
      std::array<std::int32_t, kMaxTreeNodes> node_pool_id{};
      node_pool_id.fill(-1);
      for (std::uint32_t u = 0u; u < T; ++u) {
        const std::uint32_t d = tree->depths[u];
        const std::uint32_t pos = start_pos + d;
        tree_q_pos_host[u] = static_cast<std::int32_t>(pos);
        tree_anc_host[u] = tree->anc_packed[u];
        tree_meta_host.tok_pos[u] = pos;
        tree_meta_host.rope_pos[u] = current_->TextRopePos(pos);
        if ((pos + 1u) % kpool == 0u) {
          const std::uint32_t p = n_tree_pools++;
          node_pool_id[u] = static_cast<std::int32_t>(p);
          const std::uint32_t gs = pos + 1u - kpool;
          tree_meta_host.pool_group_start[p] = current_->TextRopePos(gs);
          for (std::uint32_t s = 0u; s < kpool; ++s) {
            const std::uint32_t kp = gs + s;
            if (kp < start_pos) {
              const std::uint32_t r = ring_rows ? kp % ring_rows : kp;
              tree_meta_host.pool_src_row[p * 8u + s] =
                  -1 - static_cast<std::int32_t>(r);
              tree_meta_host.pool_kv_slots[p * 8u + s] =
                  static_cast<std::int32_t>(kp);
            } else {
              const std::uint32_t ad = kp - start_pos;
              const std::uint32_t anc = static_cast<std::uint32_t>(
                  (tree->anc_packed[u] >> (4u * ad)) & 0xFULL);
              tree_meta_host.pool_src_row[p * 8u + s] =
                  static_cast<std::int32_t>(anc);
              tree_meta_host.pool_kv_slots[p * 8u + s] =
                  static_cast<std::int32_t>(start_pos + anc);
            }
          }
        }
        const std::uint32_t gs_open = pos - (pos % kpool);
        const std::uint32_t tail_len = pos - gs_open + 1u;
        tree_meta_host.open_tail_len[u] = tail_len;
        for (std::uint32_t s = 0u; s < tail_len; ++s) {
          const std::uint32_t kp = gs_open + s;
          if (kp < start_pos) {
            tree_meta_host.open_tail_kv[u * 8u + s] =
                static_cast<std::int32_t>(kp);
          } else {
            const std::uint32_t ad = kp - start_pos;
            const std::uint32_t anc = static_cast<std::uint32_t>(
                (tree->anc_packed[u] >> (4u * ad)) & 0xFULL);
            tree_meta_host.open_tail_kv[u * 8u + s] =
                static_cast<std::int32_t>(start_pos + anc);
          }
        }
      }
      for (std::uint32_t u = 0u; u < T; ++u) {
        const std::uint32_t d = tree->depths[u];
        const std::uint32_t pos = tree_meta_host.tok_pos[u];
        std::uint32_t amask = 0u;
        std::uint32_t max_anc_tp = 0u;
        for (std::uint32_t ad = 0u; ad <= d; ++ad) {
          const std::uint32_t anc = static_cast<std::uint32_t>(
              (tree->anc_packed[u] >> (4u * ad)) & 0xFULL);
          if (node_pool_id[anc] >= 0) {
            const std::uint32_t tp =
                static_cast<std::uint32_t>(node_pool_id[anc]);
            amask |= (1u << tp);
            max_anc_tp = std::max(max_anc_tp, tp + 1u);
          }
        }
        tree_meta_host.anc_pool_mask[u] = amask;
        if (pos < tree_mask_cells) {
          tree_meta_host.n_pool_t[u] =
              std::min<std::uint32_t>(tree_old_pool_count, tree_max_pools);
        } else {
          tree_meta_host.n_pool_t[u] = tree_old_pool_count + max_anc_tp;
        }
      }
      Check(hipMemcpyAsync(tree_meta_dev_, &tree_meta_host,
                           sizeof(Hy4IdxTreeMeta), hipMemcpyHostToDevice,
                           nullptr),
            "tree idx meta upload");
      Check(hipMemcpyAsync(tree_q_pos_dev_, tree_q_pos_host.data(),
                           T * sizeof(std::int32_t), hipMemcpyHostToDevice,
                           nullptr),
            "tree q pos upload");
      Check(hipMemcpyAsync(tree_anc_dev_, tree_anc_host.data(),
                           T * sizeof(std::uint64_t), hipMemcpyHostToDevice,
                           nullptr),
            "tree anc upload");
    }
    std::vector<Hy4IdxTreeMeta> batch_tree_meta_host;
    std::vector<std::uint32_t> batch_tree_old_pools;
    std::vector<std::uint32_t> batch_tree_new_pools;
    if (batch_tree_mode) {
      const std::size_t ns = batch_states_.size();
      EnsureBatchTreeScratch();
      batch_tree_meta_host.resize(ns);
      batch_tree_old_pools.assign(ns, 0u);
      batch_tree_new_pools.assign(ns, 0u);
      std::vector<std::int32_t> q_pos_all(T, 0);
      std::vector<std::uint64_t> anc_all(T, 0ull);
      for (std::size_t s = 0; s < ns; ++s) {
        const auto& tr = batch_trees_[s];
        const State& st_s = *batch_states_[s];
        const std::uint32_t begin = batch_tree_runs_[s][0];
        const std::uint32_t m_s = static_cast<std::uint32_t>(tr.tokens.size());
        const std::uint32_t sp = batch_tree_start_pos_[s];
        const std::uint32_t old_pc = sp / kpool;
        batch_tree_old_pools[s] = old_pc;
        Hy4IdxTreeMeta& meta = batch_tree_meta_host[s];
        std::uint32_t n_tp = 0u;
        std::array<std::int32_t, kMaxTreeNodes> node_pool_id{};
        node_pool_id.fill(-1);
        for (std::uint32_t u = 0u; u < m_s; ++u) {
          const std::uint32_t d = tr.depths[u];
          const std::uint32_t pos = sp + d;
          q_pos_all[begin + u] = static_cast<std::int32_t>(pos);
          anc_all[begin + u] = tr.anc_packed[u];
          meta.tok_pos[u] = pos;
          meta.rope_pos[u] = st_s.TextRopePos(pos);
          if ((pos + 1u) % kpool == 0u) {
            const std::uint32_t p = n_tp++;
            node_pool_id[u] = static_cast<std::int32_t>(p);
            const std::uint32_t gs = pos + 1u - kpool;
            meta.pool_group_start[p] = st_s.TextRopePos(gs);
            for (std::uint32_t k_i = 0u; k_i < kpool; ++k_i) {
              const std::uint32_t kp = gs + k_i;
              if (kp < sp) {
                const std::uint32_t r = ring_rows ? kp % ring_rows : kp;
                meta.pool_src_row[p * 8u + k_i] =
                    -1 - static_cast<std::int32_t>(r);
                meta.pool_kv_slots[p * 8u + k_i] = static_cast<std::int32_t>(kp);
              } else {
                const std::uint32_t ad = kp - sp;
                const std::uint32_t anc = static_cast<std::uint32_t>(
                    (tr.anc_packed[u] >> (4u * ad)) & 0xFULL);
                meta.pool_src_row[p * 8u + k_i] = static_cast<std::int32_t>(anc);
                meta.pool_kv_slots[p * 8u + k_i] =
                    static_cast<std::int32_t>(sp + anc);
              }
            }
          }
          const std::uint32_t gs_open = pos - (pos % kpool);
          const std::uint32_t tail_len = pos - gs_open + 1u;
          meta.open_tail_len[u] = tail_len;
          for (std::uint32_t k_i = 0u; k_i < tail_len; ++k_i) {
            const std::uint32_t kp = gs_open + k_i;
            if (kp < sp) {
              meta.open_tail_kv[u * 8u + k_i] = static_cast<std::int32_t>(kp);
            } else {
              const std::uint32_t ad = kp - sp;
              const std::uint32_t anc = static_cast<std::uint32_t>(
                  (tr.anc_packed[u] >> (4u * ad)) & 0xFULL);
              meta.open_tail_kv[u * 8u + k_i] =
                  static_cast<std::int32_t>(sp + anc);
            }
          }
        }
        batch_tree_new_pools[s] = n_tp;
        for (std::uint32_t u = 0u; u < m_s; ++u) {
          const std::uint32_t d = tr.depths[u];
          const std::uint32_t pos = meta.tok_pos[u];
          std::uint32_t amask = 0u;
          std::uint32_t max_anc_tp = 0u;
          for (std::uint32_t ad = 0u; ad <= d; ++ad) {
            const std::uint32_t anc = static_cast<std::uint32_t>(
                (tr.anc_packed[u] >> (4u * ad)) & 0xFULL);
            if (node_pool_id[anc] >= 0) {
              const std::uint32_t tp =
                  static_cast<std::uint32_t>(node_pool_id[anc]);
              amask |= (1u << tp);
              max_anc_tp = std::max(max_anc_tp, tp + 1u);
            }
          }
          meta.anc_pool_mask[u] = amask;
          if (pos < tree_mask_cells) {
            meta.n_pool_t[u] = std::min<std::uint32_t>(old_pc, tree_max_pools);
          } else {
            meta.n_pool_t[u] = old_pc + max_anc_tp;
          }
        }
      }
      Check(hipMemcpyAsync(batch_tree_meta_dev_, batch_tree_meta_host.data(),
                           ns * sizeof(Hy4IdxTreeMeta), hipMemcpyHostToDevice,
                           nullptr),
            "batch tree idx meta upload");
      Check(hipMemcpyAsync(batch_tree_q_pos_dev_, q_pos_all.data(),
                           T * sizeof(std::int32_t), hipMemcpyHostToDevice,
                           nullptr),
            "batch tree q pos upload");
      Check(hipMemcpyAsync(batch_tree_anc_dev_, anc_all.data(),
                           T * sizeof(std::uint64_t), hipMemcpyHostToDevice,
                           nullptr),
            "batch tree anc upload");
    }
    const int trace_pos = LayerTraceTargetPos();
    const bool ltrace =
        !batch_mode && trace_pos >= 0 &&
        static_cast<std::uint32_t>(trace_pos) >= start_pos &&
        static_cast<std::uint32_t>(trace_pos) < start_pos + T;
    const std::uint32_t trace_u_pos =
        ltrace ? static_cast<std::uint32_t>(trace_pos) : 0;
    const std::uint32_t trace_row = ltrace ? trace_u_pos - start_pos : 0;
    // The rows this pass writes are backed before the first layer stores
    // into them.
    if (batch_tree_mode) {
      for (std::size_t s = 0; s < batch_states_.size(); ++s) {
        const std::uint32_t m_s =
            static_cast<std::uint32_t>(batch_trees_[s].tokens.size());
        const std::uint32_t req = std::max<std::uint32_t>(
            batch_tree_start_pos_[s] + m_s,
            (batch_tree_old_pools[s] + batch_tree_new_pools[s]) * kpool);
        EnsureState(*batch_states_[s], req);
      }
    } else if (batch_mode) {
      std::vector<std::uint32_t> end(batch_states_.size(), 0);
      for (std::uint32_t t = 0; t < T; ++t)
        end[tok_state[t]] = std::max(end[tok_state[t]], tok_pos[t] + 1);
      for (std::size_t s = 0; s < end.size(); ++s)
        if (end[s] != 0) EnsureState(*batch_states_[s], end[s]);
    } else if (tree_mode) {
      EnsureState(*current_,
                  std::max<std::uint32_t>(
                      start_pos + T, (tree_old_pool_count + n_tree_pools) * kpool));
    } else {
      EnsureState(*current_, start_pos + T);
    }
    std::vector<std::array<std::uint32_t, 3>> state_runs;
    if (batch_mode) {
      for (std::uint32_t t = 0; t < T;) {
        const std::uint32_t sidx = tok_state[t];
        std::uint32_t end = t + 1;
        while (end < T && tok_state[end] == sidx &&
               tok_pos[end] == tok_pos[end - 1] + 1) {
          ++end;
        }
        state_runs.push_back({t, end, sidx});
        t = end;
      }
    }
    const std::uint32_t hc = config_.hc_mult;
    const std::uint32_t hidden = config_.hidden_size;
    const std::uint32_t max_heads =
        *std::max_element(config_.heads.begin(), config_.heads.end());
    const std::uint32_t q_dim = max_heads * config_.key_length_mla;
    const std::uint32_t v_dim = max_heads * config_.value_length_mla;
    const std::uint32_t nope = config_.NopeDim();
    const std::uint32_t rot = config_.rotary_dim;
    const std::uint32_t kv_width = config_.kv_row_width;
    const std::uint32_t v_head = config_.value_length_mla;

    // Batched causal attention. The scores scratch is B*heads*max(sw,2048)
    // floats, so split the token range when a chunk's score tile would not fit
    // (long contexts) instead of falling back to a per-token launch.
    const auto batched_causal_attention = [&](std::uint32_t il,
                                              const DeviceLayer& l,
                                              float* out,
                                              std::uint32_t ntok,
                                              std::uint32_t q_pos0) {
      const std::uint32_t heads = l.heads;
      const std::uint32_t kv_width = config_.kv_row_width;
      const std::uint32_t v_width = config_.kv_lora_rank;
      const std::uint32_t cap =
          std::max<std::uint32_t>(config_.sliding_window, 2048);
      const std::uint64_t budget =
          static_cast<std::uint64_t>(kScoreTokens) * max_heads * cap;
      const float scale =
          1.0F / std::sqrt(static_cast<float>(config_.key_length_mla));
      std::uint32_t done = 0;
      while (done < ntok) {
        std::uint32_t len = ntok - done;
        while (len > 1) {
          const std::uint64_t n_raw = q_pos0 + done + len;
          if (static_cast<std::uint64_t>(len) * heads * n_raw <= budget) break;
          const std::uint64_t per = static_cast<std::uint64_t>(heads) * n_raw;
          const std::uint32_t next = static_cast<std::uint32_t>(budget / per);
          len = (next >= 1 && next < len) ? next : 1;
        }
        const std::uint32_t n_raw = q_pos0 + done + len;
        CheckKernel(
            (LayerUsesQ8Kv(il) ? hy4_mla_attention_ring_q8kv_buf
                               : hy4_mla_attention_ring_f16_buf)(
                b_q_abs_ + static_cast<std::size_t>(done) * heads * kv_width,
                current_->kv_cache[il], l.attn_sinks.as<float>(), len, n_raw,
                q_pos0 + done, 0, heads, kv_width, v_width, 0, 0, scale,
                out + static_cast<std::size_t>(done) * heads * v_width,
                b_scores_),
            "batch dense attention");
        done += len;
      }
    };

    // Routed-MoE tile width. The default rule picks the widest tile, which
    // over-computes badly when a 512-token chunk spreads 16 pairs per expert;
    // 32 measured best there and 64 from 1024 tokens up.
    const bool prefill_timing =
        std::getenv("HY4_PREFILL_TIMING") != nullptr ||
        Hy4FileExists("/tmp/hy4-prefill-timing");
    auto tune_int = [](const char* path, int fallback, int min_value) {
      if (std::FILE* f = std::fopen(path, "r")) {
        int value = 0;
        if (std::fscanf(f, "%d", &value) == 1 && value >= min_value) {
          fallback = value;
        }
        std::fclose(f);
      }
      return fallback;
    };
    auto tune_mode = [](const char* path) {
      char value[32] = {};
      if (std::FILE* f = std::fopen(path, "r")) {
        (void)std::fscanf(f, "%31s", value);
        std::fclose(f);
      }
      return std::string(value);
    };
    // Post-2026-11-22 kernels ported from franzmoca/hy4-gufo-extension:
    // a fused online-softmax prefill attention and register-resident FP16
    // routed experts. Both are default-on; /tmp kill files and env vars
    // provide a no-restart A/B.
    const bool use_fused_attn =
        std::getenv("HY4_NO_MLA_FUSED") == nullptr &&
        !Hy4FileExists("/tmp/hy4-no-mla-fused");
    const bool use_f16_absorb =
        use_fused_attn && std::getenv("HY4_NO_F16_ABSORB") == nullptr &&
        !Hy4FileExists("/tmp/hy4-no-f16-absorb");
    const bool use_mla_multi =
        use_fused_attn && std::getenv("HY4_NO_MLA_MULTI") == nullptr &&
        !Hy4FileExists("/tmp/hy4-no-mla-multi");
    const bool use_idx_multi =
        use_fused_attn && std::getenv("HY4_NO_IDX_MULTI") == nullptr &&
        !Hy4FileExists("/tmp/hy4-no-idx-multi");
    const bool use_f16_experts =
        std::getenv("HY4_NO_F16_EXPERTS") == nullptr &&
        !Hy4FileExists("/tmp/hy4-no-f16-experts");
    const std::string moe_mode = tune_mode("/tmp/hy4-moe-mode");
    const std::string w8a8_mode = tune_mode("/tmp/hy4-w8a8");
    w8a8_enabled_ = std::getenv("HY4_W8A8") != nullptr ||
                    (w8a8_mode != "0" &&
                     std::getenv("HY4_NO_W8A8") == nullptr);
    q8_hoist_off_ = Hy4FileExists("/tmp/hy4-no-q8-hoist");
    up16_enabled_ = std::getenv("HY4_NO_UP16_DENSE") == nullptr &&
                    !Hy4FileExists("/tmp/hy4-no-up16-dense");
    RefreshStep5bToggles();
    // The two hyper-connection fusions of a prompt pass: a block's reduce
    // with its norm (hc_reduce_norm_kernel), and a block's post update with
    // the next block's norm-mix (hc_post_norm_mix_kernel). A file switch
    // restores the separate kernels for an A/B; the probes read the buffers
    // in between. From kHcFusedMinTokens rows on: what they save is a pass
    // over the rows, and a decode step's few rows only pay their latency.
    const bool hc_reduce_norm_fused =
        T >= kHcFusedMinTokens && !nan_check &&
        !Hy4FileExists("/tmp/hy4-no-fused-reduce-norm");
    const bool hc_post_mix_fused =
        T >= kHcFusedMinTokens && !nan_check && hidden % 4 == 0 &&
        static_cast<std::size_t>(hc) * hidden * sizeof(float) <=
            64u * 1024u - 4u * 1024u &&
        !Hy4FileExists("/tmp/hy4-no-fused-post-mix");
    // Set when the block before made this block's mixes with its post update.
    bool attn_mixes_ready = false;
    const bool use_wmma = moe_mode.empty() || moe_mode == "wmma";
    const bool moe_gated = std::getenv("HY4_MOE_GATED") != nullptr ||
                           moe_mode == "gated";
    const bool moe_grouped = std::getenv("HY4_MOE_GROUPED") != nullptr ||
                             moe_mode == "grouped";
    // In the WMMA gate/up path this knob only reaches the raw Q6_K/Q4_K
    // down projection. A 64-row tile measured faster than 32 for 512-token
    // chunks (the gate/up tiles are selected separately).
    // Prompt passes with >=512 rows measured best at a 32-column routed tile;
    // small verify/decode passes keep the 64/128 choices.
    const int prefill_tile = T >= 512 ? 32 : 64;
    const int moe_tile = tune_int(
        "/tmp/hy4-moe-tile",
        batch_mode ? (T <= 1024 ? 64 : 128) : prefill_tile, 16);
    if (const char* v = std::getenv("HY4_MOE_TILE_COLS")) {
      qfn_mmq_set_routed_tile_cols(std::atoi(v));
    } else {
      qfn_mmq_set_routed_tile_cols(moe_tile);
    }
    const auto pf_all0 = std::chrono::steady_clock::now();
    dbg_ar_ms_ = 0.0;
    dbg_ar_calls_ = 0;
    double pf_engram_ms = 0.0;
    double pf_attn_ms = 0.0;
    double pf_ffn_ms = 0.0;
    double pf_proj_ms = 0.0;
    double pf_core_ms = 0.0;
    double pf_out_ms = 0.0;
    double pf_experts_ms = 0.0;
    // HY4_EXPERT_TIMING: wall-clock split of the routed expert section. Each
    // step is bracketed by a stream sync so the GPU time is attributed to the
    // step that produced it (diagnostic run only; the syncs slow the pass).
    const bool expert_timing =
        std::getenv("HY4_EXPERT_TIMING") != nullptr ||
        Hy4FileExists("/tmp/hy4-expert-timing");
    double ex_host_ms = 0.0;
    double ex_gu_ms = 0.0;
    double ex_down_ms = 0.0;
    double ex_wsum_ms = 0.0;
    double ex_router_ms = 0.0;
    double ex_rdown_ms = 0.0;
    double ex_rup_ms = 0.0;
    double ex_shared_ms = 0.0;
    double ex_ar_ms = 0.0;
    double p_q_ms = 0.0;
    double p_kv_ms = 0.0;
    double p_idx_ms = 0.0;
    // The indexer layers' sections, by GPU events, with the prefill timing:
    // preparation (the projections, the store and the pools), selection (the
    // scores, the top-k and the cells) and the sparse attention. What grows
    // with the context shows in which of the three.
    struct IndexerEvents {
      hipEvent_t at[4];
    };
    std::vector<IndexerEvents> indexer_events;
    double idx_prep_ms = 0.0;
    double idx_select_ms = 0.0;
    double idx_sparse_ms = 0.0;
    double idx_alloc_ms = 0.0;  // the scores buffer's growth, on the host
    double p_swa_ms = 0.0;
    double p_dense_ms = 0.0;
    double p_ar_attn_ms = 0.0;
    ar_engram_ms_ = 0.0;
    double p_wqa_ms = 0.0;
    double p_wqb_ms = 0.0;
    double p_abs_ms = 0.0;
    auto ex_sync = [](const char* what) {
      if (hipStreamSynchronize(nullptr) != hipSuccess) {
        throw std::runtime_error(what);
      }
    };
    const std::uint32_t pgen = (pinned_gen_ ^= 1u);
    std::vector<int32_t> ids(tokens.begin(), tokens.end());
    if (!NoStep7()) {
      if (tokens_upload_ev_[pgen] != nullptr) {
        Check(hipEventSynchronize(tokens_upload_ev_[pgen]), "sync tok pin");
      } else {
        Check(hipEventCreateWithFlags(&tokens_upload_ev_[pgen],
                                      hipEventDisableTiming),
              "create tok pin ev");
      }
      if (ids.size() > tokens_pinned_cap_[pgen]) {
        if (tokens_pinned_[pgen] != nullptr) {
          Check(hipHostFree(tokens_pinned_[pgen]), "free tok pin");
        }
        Check(hipHostMalloc(&tokens_pinned_[pgen],
                            ids.size() * sizeof(int32_t)),
              "alloc tok pin");
        tokens_pinned_cap_[pgen] = ids.size();
      }
      std::memcpy(tokens_pinned_[pgen], ids.data(),
                  ids.size() * sizeof(int32_t));
      Check(hipMemcpyAsync(b_tokens_, tokens_pinned_[pgen],
                           ids.size() * sizeof(int32_t),
                           hipMemcpyHostToDevice, nullptr),
            "prefill token ids async");
      Check(hipEventRecord(tokens_upload_ev_[pgen], nullptr), "rec tok pin ev");
    } else {
      Check(hipMemcpy(b_tokens_, ids.data(), ids.size() * sizeof(int32_t),
                      hipMemcpyHostToDevice),
            "prefill token ids");
    }
    bool all_text_rope = false;
    bool text_rope_pos0_ok = false;
    std::uint32_t text_rope_pos0 = 0u;
    const bool step7_absorb_wide =
        use_f16_absorb && T > 64u && !NoStep7() && !NoStep7Proj();
    if (tree_mode) {
      all_text_rope = true;
      text_rope_pos0_ok = false;
      Check(hipMemcpy(b_rope_pos_, tree_meta_host.rope_pos,
                      T * sizeof(std::uint32_t), hipMemcpyHostToDevice),
            "tree rope pos");
    } else if (batch_tree_mode) {
      all_text_rope = true;
      text_rope_pos0_ok = false;
      Check(hipMemcpy(b_rope_pos_, batch_tree_rope_pos_.data(),
                      T * sizeof(std::uint32_t), hipMemcpyHostToDevice),
            "batch tree rope pos");
    } else if (use_f16_absorb && T >= 1 && (T <= 64 || step7_absorb_wide)) {
      if (!batch_mode && T > 64u) {
        if (!(current_->HasVisionRope() &&
              start_pos < current_->rope_prefix_len)) {
          text_rope_pos0_ok = true;
          text_rope_pos0 = current_->TextRopePos(start_pos);
        }
      } else {
        all_text_rope = true;
        std::vector<std::uint32_t> rope_pos(T);
        if (batch_mode) {
          for (const auto& run : state_runs) {
            const std::uint32_t begin = run[0];
            const std::uint32_t end = run[1];
            const State& s = *batch_states_[run[2]];
            if (s.HasVisionRope() && tok_pos[begin] < s.rope_prefix_len) {
              all_text_rope = false;
              break;
            }
            const std::uint32_t base = s.TextRopePos(tok_pos[begin]);
            for (std::uint32_t t = begin; t < end; ++t) {
              rope_pos[t] = base + (t - begin);
            }
          }
        } else {
          if (current_->HasVisionRope() &&
              start_pos < current_->rope_prefix_len) {
            all_text_rope = false;
          } else {
            const std::uint32_t base = current_->TextRopePos(start_pos);
            for (std::uint32_t t = 0; t < T; ++t) {
              rope_pos[t] = base + t;
            }
          }
        }
        if (all_text_rope) {
          Check(hipMemcpy(b_rope_pos_, rope_pos.data(),
                          T * sizeof(std::uint32_t), hipMemcpyHostToDevice),
                "prefill rope pos");
        }
      }
    }
    BatchKvTables* batch_kv_dev = nullptr;
    std::uint32_t batch_kv_max_pos = 0u;
    // Step 29 Track 3: set once per pass, right after the device tables exist.
    bool batch_tree_fused_base = false;
    const bool batch_kv_multi_ok =
        batch_mode && !NoStep16() && !NoStep16KvMulti() &&
        T <= kBatchMetaMaxTokens &&
        batch_states_.size() <= kBatchMetaMaxStates &&
        run_layers_ <= kBatchKvMaxLayers;
    if (batch_kv_multi_ok) {
      EnsureBatchKvTables();
      BatchKvTables& hkv = batch_kv_host_[batch_meta_slot_];
      BatchKvTables* dkv = &batch_kv_dev_[batch_meta_slot_];
      for (std::uint32_t t = 0; t < T; ++t) {
        hkv.tok_state[t] = tok_state[t];
        hkv.q_pos[t] = static_cast<std::int32_t>(tok_pos[t]);
        hkv.rope_pos[t] = batch_tree_mode
                              ? batch_tree_rope_pos_[t]
                              : batch_states_[tok_state[t]]->TextRopePos(
                                    tok_pos[t]);
        batch_kv_max_pos = std::max(batch_kv_max_pos, tok_pos[t]);
      }
      for (std::uint32_t il_k = 0; il_k < run_layers_; ++il_k) {
        for (std::size_t s = 0; s < batch_states_.size(); ++s) {
          hkv.kv_by_layer[il_k][s] = batch_states_[s]->kv_cache[il_k];
        }
      }
      const std::size_t copy_bytes =
          offsetof(BatchKvTables, kv_by_layer) +
          static_cast<std::size_t>(run_layers_) * sizeof(hkv.kv_by_layer[0]);
      // Step 29 Track 3: a batched tree verify hands every session's tree
      // window to the fused multi-session attention through the same tables.
      for (std::size_t s = 0; s < batch_states_.size(); ++s) {
        if (batch_tree_mode) {
          const std::uint32_t m_s =
              batch_tree_runs_[s][1] - batch_tree_runs_[s][0];
          hkv.tree_base_by_state[s] =
              static_cast<std::int32_t>(batch_tree_start_pos_[s]);
          hkv.tree_end_by_state[s] = static_cast<std::int32_t>(
              batch_tree_start_pos_[s] + m_s);
        } else {
          hkv.tree_base_by_state[s] = 0;
          hkv.tree_end_by_state[s] = 0;
        }
      }
      Check(hipMemcpyAsync(dkv, &hkv, copy_bytes, hipMemcpyHostToDevice,
                           nullptr),
            "batch kv tables upload");
      batch_kv_dev = dkv;
      // Step 29 Track 3: the fused multi-session tree paths below need the
      // device tables (per-session KV pointers, row state ids and the tree
      // window of every session) and the pass shape they cover.
      batch_tree_fused_base = batch_tree_mode &&
                              T <= kBatchMetaMaxTokens &&
                              batch_states_.size() <= kBatchMetaMaxStates &&
                              Step29FusedTreeEnabled();
    }
    // Step 29 Track 3: the contiguous indexer staging layout only exists in a
    // pass that actually staged one; the commit reads the matching offsets.
    batch_tree_fused_idx_layout_ = false;
    CheckKernel(hy4_embedding_batch(token_embd_.data, TypeCode(token_embd_.type),
                                    b_tokens_, T, config_.vocab_size, hidden, hc,
                                    b_hc_state_),
                "prefill embedding");
    if (!batch_mode && current_->vision_prompt != nullptr) {
      InjectImageEmbeddings(*current_, start_pos, T);
    }

    // Engram rows live on NVMe. Issue the layer lookups up front on workers
    // so their random reads overlap the GPU's dense/MoE work instead of
    // serialising before each Engram layer. A decode pass is a batch too
    // (the MTP verify rows): its rows are hashed per session.
    const auto eng_setup0 = std::chrono::steady_clock::now();
    engram_prefetch_pool_.WaitIdle();
    if (engram_prefetch_worker_.valid()) engram_prefetch_worker_.wait();
    engram_prefetch_.clear();
    struct EngramPrefetchGuard {
      EngramPrefetchPool& pool;
      std::future<void>& worker;
      std::vector<std::shared_ptr<EngramPrefetch>>& slots;
      ~EngramPrefetchGuard() {
        pool.WaitIdle();
        if (worker.valid()) worker.wait();
        slots.clear();
      }
    } engram_prefetch_guard{engram_prefetch_pool_, engram_prefetch_worker_,
                            engram_prefetch_};
    const bool engram_enabled =
        std::getenv("HY4_NO_ENGRAM") == nullptr &&
        std::getenv("HY4_NO_PREFETCH_ENGRAM") == nullptr;
    if (engram_enabled) {
      const std::uint32_t columns = config_.engram_columns;
      const std::uint32_t head_dim = config_.engram_head_dim;
      engram_prefetch_.resize(run_layers_);
      std::vector<std::shared_ptr<EngramPrefetch>> ordered;
      std::vector<std::int32_t> tok_scratch;
      std::vector<std::int32_t> hist_scratch;
      const auto masked_ids =
          batch_mode ? std::span<const std::int32_t>{}
                     : MaskEngramSlice(*current_, ids, start_pos, &tok_scratch);
      const auto masked_hist =
          batch_mode ? std::span<const std::int32_t>{}
                     : MaskEngramHistory(*current_, &hist_scratch);
      std::size_t pin_slot_idx = 0;
      const bool use_pinned_eng = !NoStep7();
      for (std::uint32_t il = 0; il < run_layers_; ++il) {
        if (layers_[il].engram_index < 0) continue;
        auto pf = std::make_shared<EngramPrefetch>();
        if (batch_tree_mode) {
          pf->hashes.clear();
          pf->hashes.reserve(T);
          std::vector<hy4::EngramHash> sub_hashes;
          for (std::size_t s = 0; s < batch_states_.size(); ++s) {
            State* saved_cur = current_;
            current_ = batch_states_[s];
            HashEngramTree(layers_[il], batch_trees_[s],
                           batch_tree_start_pos_[s], &sub_hashes);
            current_ = saved_cur;
            pf->hashes.insert(pf->hashes.end(), sub_hashes.begin(),
                              sub_hashes.end());
          }
        } else if (batch_mode) {
          HashEngramRuns(layers_[il], tokens, tok_state, tok_pos, &pf->hashes);
        } else if (tree_mode) {
          HashEngramTree(layers_[il], *tree, start_pos, &pf->hashes);
        } else {
          pf->hashes.resize(T);
          hasher_->HashBatch(
              static_cast<std::uint32_t>(layers_[il].engram_index),
              masked_ids, masked_hist, start_pos, &pf->hashes);
        }
        const std::size_t n_rows =
            static_cast<std::size_t>(T) * columns * head_dim;
        const std::size_t n_valid = static_cast<std::size_t>(T) * columns;
        if (use_pinned_eng && pf->hashes.size() == T) {
          PinnedEngramSlot& slot =
              AcquirePinnedEngramSlot(pgen, pin_slot_idx++, n_rows, n_valid);
          pf->pinned_rows = slot.rows;
          pf->rows_count = n_rows;
          pf->pinned_valid = slot.valid;
          pf->valid_count = n_valid;
          pf->upload_ev = slot.ev;
          for (std::uint32_t t = 0; t < T; ++t) {
            for (std::uint32_t c = 0; c < columns; ++c) {
              slot.valid[static_cast<std::size_t>(t) * columns + c] =
                  pf->hashes[t].valid[c];
            }
          }
        } else {
          pf->rows.resize(n_rows);
          pf->valid.resize(n_valid);
          for (std::uint32_t t = 0; t < T; ++t) {
            for (std::uint32_t c = 0; c < columns; ++c) {
              pf->valid[static_cast<std::size_t>(t) * columns + c] =
                  pf->hashes[t].valid[c];
            }
          }
        }
        pf->ready_future = pf->ready.get_future().share();
        engram_prefetch_[il] = pf;
        ordered.push_back(std::move(pf));
      }
      if (!ordered.empty()) {
        if (!NoStep14() && !NoStep14Eng()) {
          engram_prefetch_pool_.Submit(engram_store_.get(), ordered);
        } else {
          engram_prefetch_worker_ = std::async(
              std::launch::async,
              [this, ordered = std::move(ordered)]() {
                for (auto& pf : ordered) {
                  try {
                    const auto g0 = std::chrono::steady_clock::now();
                    std::span<float> dst =
                        pf->pinned_rows != nullptr
                            ? std::span<float>(pf->pinned_rows, pf->rows_count)
                            : std::span<float>(pf->rows);
                    engram_store_->GatherBatch(
                        std::span<const hy4::EngramHash>(pf->hashes), dst,
                        &pf->stats);
                    pf->gather_ms =
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - g0)
                            .count();
                    pf->ready.set_value();
                  } catch (...) {
                    try {
                      pf->ready.set_exception(std::current_exception());
                    } catch (...) {
                    }
                  }
                }
              });
        }
      }
    }

    if (std::getenv("HY4_EXPERT_TIMING") != nullptr) {
      std::fprintf(stderr, "[engsetup] %.1f ms\n",
                   std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - eng_setup0)
                       .count());
    }

    // Step 7 deterministic cross-layer Engram + SP2 / Dual-Wave RDMA pipeline:
    // never depends on rank-local diagnostic files so both TP2 ranks always
    // post identical collective sequences.
    const std::uint32_t eng_pipe_min_rows =
        (!NoStep9() && std::getenv("HY4_NO_STEP9_ENG") == nullptr &&
         !Hy4FileExists("/tmp/hy4-no-step9-eng"))
            ? 1u
            : 1024u;
    const bool step7_pipe =
        !NoStep7() && !NoStep7Pipe() && tp_attn_ && engram_enabled &&
        !nan_check && !layer_probes_ &&
        std::getenv("HY4_DUMP_ENGRAM") == nullptr && !Hy4DumpBatchLayers() &&
        SlicedExchangeEligible(T, eng_pipe_min_rows);
    const std::uint32_t dw_chunk_rows =
        ArChunkFloats() % hidden == 0 ? ArChunkFloats() / hidden : 0u;
    const std::uint32_t dw_T0 =
        dw_chunk_rows >= 1024u
            ? std::min<std::uint32_t>(dw_chunk_rows, ((T / 2u) + 127u) & ~127u)
            : 0u;
    const std::uint32_t dw_T1 = dw_T0 > 0u && dw_T0 < T ? T - dw_T0 : 0u;
    const bool sp2_mid_enabled = Step22Sp2MidEnabled();
    const std::uint32_t sp2_align = sp2_mid_enabled ? 16u : 128u;
    // Step 44 Track 44D: short-tail SP2 for T=160..384. Sync the toggle only
    // on the range where it can change the split, so T<160 decode and T>=512
    // prefills add zero RDMA collectives.
    const bool sp2_short_candidate =
        sp2_mid_enabled && world_ == 2u && step7_pipe &&
        T >= 160u && T < 512u;
    const bool sp2_short =
        sp2_short_candidate ? SyncRank0Flag(Step44ShortSp2Enabled()) : false;
    const auto sp2_override = Step22Sp2MinTokensOverride();
    const std::uint32_t sp2_min_t =
        sp2_override ? *sp2_override
                     : (!sp2_mid_enabled ? 1024u
                                         : (sp2_short ? 160u : 256u));
    const std::uint32_t sp2_min_t1 = sp2_short ? 64u : 128u;
    const std::uint32_t sp2_T0 =
        dw_chunk_rows >= 1024u
            ? (((T + 1u) / 2u + (sp2_align - 1u)) & ~(sp2_align - 1u))
            : 0u;
    const std::uint32_t sp2_T1 =
        sp2_T0 > 0u && sp2_T0 < T ? (T - sp2_T0) : 0u;
    const auto is_up16_w = [](const DeviceTensor& wt) {
      return wt.type == GgmlType::kQ8_0 || wt.type == GgmlType::kQ4_K ||
             wt.type == GgmlType::kQ6_K;
    };
    bool all_layers_dual_ok =
        hidden % 256u == 0u && config_.q_lora_rank % 256u == 0u &&
        kv_width % 8u == 0u && config_.expert_latent <= hidden &&
        config_.expert_latent % 256u == 0u && rot == 64u &&
        config_.key_length_mla == nope + rot;
    const bool batch_sp2_candidate =
        batch_mode && !batch_tree_mode && world_ == 2u && step7_pipe &&
        all_text_rope && !tree_mode && dw_chunk_rows >= 1024u &&
        T >= sp2_min_t && sp2_T0 <= dw_chunk_rows &&
        sp2_T1 >= sp2_min_t1 && sp2_T1 <= sp2_T0 &&
        std::getenv("HY4_NO_PREFETCH_ENGRAM") == nullptr;
    const bool step28_batch_sp2 =
        batch_sp2_candidate && SyncRank0Flag(Step28BatchSp2Enabled());
    if (all_layers_dual_ok && step7_pipe && (!batch_mode || step28_batch_sp2)) {
      for (std::uint32_t il_chk = 0; il_chk < run_layers_; ++il_chk) {
        const DeviceLayer& lc = layers_[il_chk];
        if (lc.hc_attn_fn.type != GgmlType::kF32 ||
            lc.hc_ffn_fn.type != GgmlType::kF32 ||
            (lc.heads * v_head) % 256u != 0u || !is_up16_w(lc.wq_a) ||
            !is_up16_w(lc.wq_b) || !is_up16_w(lc.wkv_a_mqa) ||
            lc.wk_b.type != GgmlType::kQ8_0 ||
            lc.wv_b.type != GgmlType::kQ8_0 ||
            lc.attn_gate.type != GgmlType::kQ8_0 ||
            lc.wo.type != GgmlType::kQ8_0) {
          all_layers_dual_ok = false;
          break;
        }
        if (lc.owns_indexer &&
            (!is_up16_w(lc.indexer_attn_k) ||
             !is_up16_w(lc.indexer_attn_q_b) ||
             config_.indexer_head_dim != 128u ||
             config_.indexer_heads % 4u != 0u)) {
          all_layers_dual_ok = false;
          break;
        }
        if (lc.dense_ffn) {
          if (!is_up16_w(lc.dense_gate) || !is_up16_w(lc.dense_up) ||
              lc.dense_down.type != GgmlType::kQ8_0 ||
              config_.dense_ff % 256u != 0u) {
            all_layers_dual_ok = false;
            break;
          }
        } else {
          if (!is_up16_w(lc.routed_down) || !is_up16_w(lc.routed_up) ||
              !is_up16_w(lc.gate_shexp) || !is_up16_w(lc.up_shexp) ||
              lc.down_shexp.type != GgmlType::kQ8_0 ||
              config_.expert_ff % 256u != 0u ||
              lc.gate_exps.type != GgmlType::kQ4_K ||
              lc.up_exps.type != GgmlType::kQ4_K ||
              (lc.down_exps.type != GgmlType::kQ6_K &&
               lc.down_exps.type != GgmlType::kQ4_K)) {
            all_layers_dual_ok = false;
            break;
          }
        }
      }
    }
    const bool use_dual_wave =
        step7_pipe && !batch_mode &&
        (std::getenv("HY4_DUAL_WAVE") != nullptr ||
         Hy4FileExists("/tmp/hy4-dual-wave")) &&
        !Hy4FileExists("/tmp/hy4-no-dual-wave") && all_layers_dual_ok &&
        up16_enabled_ && hc_reduce_norm_fused && hc_post_mix_fused &&
        HcFused() && use_fused_attn && use_f16_absorb && use_wmma &&
        use_f16_experts && text_rope_pos0_ok && dw_chunk_rows >= 1024u &&
        T >= 1024u && T <= 2u * dw_chunk_rows && dw_T0 >= 512u &&
        dw_T1 >= 256u && T <= IndexerRingRows() &&
        std::getenv("HY4_NO_SPARSE_BATCH") == nullptr &&
        !Hy4FileExists("/tmp/hy4-no-sparse") &&
        std::getenv("HY4_DUMP_BATCH_EXPERT") == nullptr &&
        std::getenv("HY4_DUMP_BATCH_MOE") == nullptr &&
        std::getenv("HY4_DUMP_CELLS") == nullptr &&
        !Hy4FileExists("/tmp/hy4-dump-idx-inputs");
    const bool sp2_rope_ok =
        text_rope_pos0_ok ||
        (Step21VisionSp2Enabled() && !batch_mode && T > 64u && !tree_mode) ||
        step28_batch_sp2;
    // Step 26 Track 1B: `hy4_sp2_pack_attn` / `hy4_sp2_unpack_attn` transfer
    // opaque 16-byte (`uint4`) chunks of `sp2_kv_w * sizeof(__half)` bytes.
    // A Q8_0 MLA row is 672 B = 336 `__half` units (336 % 8 == 0), so the SP2
    // prefill pipeline carries Q8_0 MLA rows natively while cutting `q_pack`
    // KV RDMA traffic by 41.7%.
    // Step 28 Track 1: extend SP2 to `batch_mode` (multi-prompt coalesced
    // prefill and mixed prefill-beside-decode) when `step28_batch_sp2` holds.
    const bool use_sp2_pipe =
        step7_pipe && (!batch_mode || step28_batch_sp2) && world_ == 2u &&
        !use_dual_wave && std::getenv("HY4_NO_SP2") == nullptr &&
        !Hy4FileExists("/tmp/hy4-no-sp2") && !NoStep7Proj() && !NoStep7Moe() &&
        all_layers_dual_ok && up16_enabled_ && hc_reduce_norm_fused &&
        hc_post_mix_fused && HcFused() && use_fused_attn && use_f16_absorb &&
        use_wmma && use_f16_experts && sp2_rope_ok &&
        dw_chunk_rows >= 1024u && T >= sp2_min_t && sp2_T0 <= dw_chunk_rows &&
        sp2_T1 >= sp2_min_t1 && sp2_T1 <= sp2_T0 &&
        T <= IndexerRingRows() &&
        !ltrace && (chunk_argmax == nullptr || step28_batch_sp2) &&
        std::getenv("HY4_NO_SPARSE_BATCH") == nullptr &&
        !Hy4FileExists("/tmp/hy4-no-sparse") &&
        std::getenv("HY4_DUMP_BATCH_EXPERT") == nullptr &&
        std::getenv("HY4_DUMP_BATCH_MOE") == nullptr &&
        std::getenv("HY4_DUMP_CELLS") == nullptr &&
        !Hy4FileExists("/tmp/hy4-dump-idx-inputs");

    struct EngramAsyncJob {
      std::uint32_t start_il;
      std::uint32_t target_il;
      bool start_w2{false};
    };
    std::vector<EngramAsyncJob> eng_jobs;
    if (step7_pipe && !use_sp2_pipe) {
      std::uint32_t prev_eng_after = 0u;
      for (std::uint32_t il_e = 0; il_e < run_layers_; ++il_e) {
        if (layers_[il_e].engram_index < 0) continue;
        const std::uint32_t earliest = std::max<std::uint32_t>(
            prev_eng_after, il_e > 6u ? il_e - 6u : 0u);
        if (earliest < il_e && il_e < engram_prefetch_.size() &&
            engram_prefetch_[il_e] != nullptr &&
            (!batch_mode || engram_prefetch_[il_e]->hashes.size() == T)) {
          const bool start_w2 =
              T <= 64u && il_e == 1u && earliest == 0u &&
              layers_[0].dense_ffn && !NoStep14() && !NoStep14Eng();
          eng_jobs.push_back({earliest, il_e, start_w2});
        }
        prev_eng_after = il_e + 1u;
      }
    }
    struct EngramAsyncState {
      bool active = false;
      std::size_t job_cursor = 0;
      std::uint32_t target_il = 0;
      std::uint32_t out_w = 0;
      std::uint32_t in_w = 0;
      std::vector<std::uint32_t> sizes;
      std::vector<std::uint32_t> first;
      std::vector<std::uint8_t> halves;
      std::vector<Communicator::QueuedPartial> queued;
      std::vector<std::array<hipEvent_t, 4>> profiles;
      std::uint32_t next_to_stage = 0;
      std::uint32_t inflight_begin = 0;
      std::uint32_t inflight_count = 0;
    } eng_async;
    const auto begin_eng_async = [&](std::uint32_t target_il) {
      const DeviceLayer& tl = layers_[target_il];
      std::shared_ptr<EngramPrefetch> pf = engram_prefetch_[target_il];
      pf->ready_future.get();
      UploadEngramPrefetch(*pf);
      CheckKernel(hy4_engram_rows_norm_batch(
                      b_engram_rows_, tl.engram_lookup_norm.as<float>(),
                      b_engram_valid_, T, config_.engram_columns,
                      config_.engram_head_dim, 1.1920929e-07F),
                  "async engram norm");
      engram_prefetch_[target_il].reset();
      eng_async.active = true;
      eng_async.target_il = target_il;
      eng_async.out_w = hidden * (hc + 1);
      eng_async.in_w = config_.engram_columns * config_.engram_head_dim;
      const std::uint32_t chunk = std::min(ArChunkFloats(), 24u << 20);
      const std::uint32_t slice_rows =
          std::max<std::uint32_t>(128u, (chunk / eng_async.out_w) & ~63u);
      eng_async.sizes.clear();
      eng_async.first.clear();
      eng_async.halves.clear();
      for (std::uint32_t row = 0; row < T; row += slice_rows) {
        const std::uint32_t n = std::min(slice_rows, T - row);
        eng_async.sizes.push_back(n);
        eng_async.first.push_back(row);
        eng_async.halves.push_back(
            UseArF16(kArEngram,
                     static_cast<std::uint32_t>(std::min<std::size_t>(
                         static_cast<std::size_t>(n) * eng_async.out_w,
                         std::size_t(1) << 20)))
                ? 1
                : 0);
      }
      ArmArProfile();
      if (!ar_samples_.empty()) DrainArProfile();
      eng_async.queued.assign(eng_async.sizes.size(), {});
      eng_async.profiles.resize(eng_async.sizes.size());
      for (auto& p : eng_async.profiles) p.fill(nullptr);
      eng_async.next_to_stage = 0;
      eng_async.inflight_begin = 0;
      eng_async.inflight_count = 0;
    };
    const auto advance_eng_window = [&](std::uint32_t max_slices) {
      if (!eng_async.active || eng_async.inflight_count != 0) return;
      const std::uint32_t rem = static_cast<std::uint32_t>(
          eng_async.sizes.size() - eng_async.next_to_stage);
      const std::uint32_t take = std::min(max_slices, rem);
      if (take == 0) return;
      const DeviceLayer& tl = layers_[eng_async.target_il];
      eng_async.inflight_begin = eng_async.next_to_stage;
      eng_async.inflight_count = take;
      for (std::uint32_t i = 0; i < take; ++i) {
        const std::uint32_t s = eng_async.next_to_stage++;
        const std::uint32_t s_rows = eng_async.sizes[s];
        DenseMatmulN(
            tl.engram_kv,
            b_engram_rows_ +
                static_cast<std::size_t>(eng_async.first[s]) * eng_async.in_w,
            b_engram_kv_ +
                static_cast<std::size_t>(eng_async.first[s]) * eng_async.out_w,
            eng_async.out_w, s_rows, eng_async.in_w);
        StartSliced(
            b_engram_kv_ +
                static_cast<std::size_t>(eng_async.first[s]) * eng_async.out_w,
            s_rows * eng_async.out_w, &eng_async.queued[s],
            eng_async.halves[s] != 0, eng_async.profiles[s].data());
      }
    };
    const auto drain_eng_window = [&]() {
      if (!eng_async.active || eng_async.inflight_count == 0) return;
      for (std::uint32_t i = 0; i < eng_async.inflight_count; ++i) {
        const std::uint32_t s = eng_async.inflight_begin + i;
        FinishSliced(
            eng_async.queued[s],
            b_engram_kv_ +
                static_cast<std::size_t>(eng_async.first[s]) * eng_async.out_w,
            eng_async.sizes[s] * eng_async.out_w, eng_async.halves[s] != 0,
            kArEngram, eng_async.profiles[s].data());
      }
      eng_async.inflight_count = 0;
    };
    const auto finish_eng_target = [&](const DeviceLayer& l) {
      drain_eng_window();
      const std::uint32_t rem_begin = eng_async.next_to_stage;
      const std::uint32_t total_s =
          static_cast<std::uint32_t>(eng_async.sizes.size());
      for (std::uint32_t s = rem_begin; s < total_s; ++s) {
        const std::uint32_t s_rows = eng_async.sizes[s];
        DenseMatmulN(
            l.engram_kv,
            b_engram_rows_ +
                static_cast<std::size_t>(eng_async.first[s]) * eng_async.in_w,
            b_engram_kv_ +
                static_cast<std::size_t>(eng_async.first[s]) * eng_async.out_w,
            eng_async.out_w, s_rows, eng_async.in_w);
        if (s >= rem_begin + 2u) {
          const std::uint32_t d = s - 2u;
          FinishSliced(
              eng_async.queued[d],
              b_engram_kv_ + static_cast<std::size_t>(eng_async.first[d]) *
                                 eng_async.out_w,
              eng_async.sizes[d] * eng_async.out_w, eng_async.halves[d] != 0,
              kArEngram, eng_async.profiles[d].data());
        }
        StartSliced(
            b_engram_kv_ +
                static_cast<std::size_t>(eng_async.first[s]) * eng_async.out_w,
            s_rows * eng_async.out_w, &eng_async.queued[s],
            eng_async.halves[s] != 0, eng_async.profiles[s].data());
      }
      const std::uint32_t tail_start =
          total_s - rem_begin > 2u ? total_s - 2u : rem_begin;
      for (std::uint32_t d = tail_start; d < total_s; ++d) {
        FinishSliced(
            eng_async.queued[d],
            b_engram_kv_ +
                static_cast<std::size_t>(eng_async.first[d]) * eng_async.out_w,
            eng_async.sizes[d] * eng_async.out_w, eng_async.halves[d] != 0,
            kArEngram, eng_async.profiles[d].data());
      }
      CheckKernel(hy4_add_bias_batch(b_engram_kv_, l.engram_kv_b.as<float>(), T,
                                     eng_async.out_w),
                  "async engram bias");
      CheckKernel(hy4_engram_gate_batch(
                      b_hc_state_, b_engram_kv_, l.engram_gate.as<float>(),
                      l.engram_hc_scale.as<float>(),
                      l.engram_pre_gamma.as<float>(), hc, hidden, T,
                      1.1920929e-07F),
                  "async engram gate");
      eng_async.active = false;
      ++eng_async.job_cursor;
    };

    const bool npu_pass_ok =
        up16_enabled_ && !nan_check && !ltrace && !prefill_timing &&
        !expert_timing && !Hy4DumpBatchLayers() && !NoStep7() &&
        !NoStep7Proj() && !Hy4FileExists("/tmp/hy4-no-fused-attn-gate");
    npu_chunk_.Begin(npu_pass_ok ? npu_offload_.get() : nullptr, T);
    NpuChunkDrainGuard npu_drain_guard{&npu_chunk_};

    if (use_sp2_pipe) {
      const std::uint32_t T0 = sp2_T0;
      const std::uint32_t T1 = sp2_T1;
      const std::uint32_t own_row0 = (rank_ == 0u) ? 0u : T0;
      const std::uint32_t own_rows = (rank_ == 0u) ? T0 : T1;
      const std::uint32_t peer_row0 = (rank_ == 0u) ? T0 : 0u;
      const std::uint32_t peer_rows = (rank_ == 0u) ? T1 : T0;
      const std::size_t own_h_off = static_cast<std::size_t>(own_row0) * hidden;
      const std::size_t peer_h_off =
          static_cast<std::size_t>(peer_row0) * hidden;
      const std::size_t own_hc_off =
          static_cast<std::size_t>(own_row0) * hc * hidden;
      const std::size_t own_mix_off =
          static_cast<std::size_t>(own_row0) * 2u * hc;
      const std::size_t own_pre_off = static_cast<std::size_t>(own_row0) * hc;
      const std::uint32_t latent = config_.expert_latent;
      const std::uint32_t used = config_.experts_used;
      const std::uint32_t local_ff = plan_.experts.ff_count;
      const std::uint32_t idx_width = config_.indexer_head_dim;
      const std::uint32_t idx_heads = config_.indexer_heads;
      const std::uint32_t kpool = config_.indexer_kpool;
      const float mla_scale =
          1.0F / std::sqrt(static_cast<float>(config_.key_length_mla));
      const bool sp2_f16_rs =
          std::getenv("HY4_NO_SP2_F16_RS") == nullptr &&
          !Hy4FileExists("/tmp/hy4-no-sp2-f16-rs");
      const bool sp2_async_eng =
          std::getenv("HY4_NO_SP2_ASYNC_ENG") == nullptr &&
          !Hy4FileExists("/tmp/hy4-no-sp2-async-eng") &&
          std::getenv("HY4_NO_ENGRAM") == nullptr;
      const bool sp2_moe_wide1024 =
          T >= 1024u &&
          std::getenv("HY4_NO_MOE_WIDE1024") == nullptr &&
          !Hy4FileExists("/tmp/hy4-no-moe-wide1024");
      const bool sp2_full_wv =
          std::getenv("HY4_NO_SP2_FULL_WV") == nullptr &&
          !Hy4FileExists("/tmp/hy4-no-sp2-full-wv");

      const std::uint32_t eng_out_w = hidden * (hc + 1u);
      const std::uint32_t eng_in_w =
          config_.engram_columns * config_.engram_head_dim;
      constexpr std::uint32_t kEngSliceRows = 384u;
      const bool sp2_eng_f16_wide =
          sp2_f16_rs && std::getenv("HY4_NO_AR_F16") == nullptr &&
          std::getenv("HY4_NO_DENSE_ENG_DRAIN") == nullptr &&
          !Hy4FileExists("/tmp/hy4-no-dense-eng-drain");
      const bool sp2_eng_in_mode =
          !NoStep12() && !Hy4FileExists("/tmp/hy4-no-step12-eng-in") &&
          sp2_async_eng && sp2_f16_rs && up16_enabled_ &&
          (eng_in_w % 512u) == 0u && (eng_out_w % 256u) == 0u &&
          static_cast<std::size_t>(T0) * eng_in_w <= ArChunkFloats();
      const std::uint32_t eng_moe_slice = kEngSliceRows;
      const std::uint32_t eng_dense_slice = kEngSliceRows;

      EnsureFp16Buf(&b_norm_f16_, &b_norm_f16_cap_,
                    static_cast<std::size_t>(T) * hidden);
      EnsureFp16Buf(&b_qr_norm_f16_, &b_qr_norm_f16_cap_,
                    static_cast<std::size_t>(T) * config_.q_lora_rank);
      if (sp2_eng_in_mode) {
        EnsureFp16Buf(&b_engram_rows_f16_, &b_engram_rows_f16_cap_,
                      static_cast<std::size_t>(T) * eng_in_w);
      }
      EnsureFp16Buf(
          &dense_x_f16_, &dense_x_f16_cap_,
          std::max({static_cast<std::size_t>(own_rows) * latent,
                    static_cast<std::size_t>(own_rows) * config_.expert_ff,
                    static_cast<std::size_t>(own_rows) * config_.dense_ff,
                    static_cast<std::size_t>(eng_dense_slice) * eng_in_w}));
      EnsureSp2Buf(&sp2_kv_f16_, &sp2_kv_f16_cap_,
                   static_cast<std::size_t>(T0) * kv_width * sizeof(__half));
      const std::size_t attn_pack_max =
          static_cast<std::size_t>(T0) *
          (config_.q_lora_rank * sizeof(__half) + kv_width * sizeof(__half) +
           (2u * idx_width + idx_heads) * sizeof(float));
      const std::size_t moe_pack_bytes =
          static_cast<std::size_t>(T0) *
          (latent * sizeof(__half) + used * sizeof(std::uint16_t) +
           used * sizeof(float));
      const std::size_t sel_pack_max =
          static_cast<std::size_t>(T0) * 512u * sizeof(std::int32_t);
      EnsureSp2Buf(&sp2_pack_buf_, &sp2_pack_buf_cap_,
                   std::max({attn_pack_max, moe_pack_bytes, sel_pack_max}));
      if (batch_mode) {
        EnsureSp2Buf(&sp2_kv_all_, &sp2_kv_all_cap_,
                     static_cast<std::size_t>(T) * kv_width * sizeof(__half));
      }

      for (std::uint32_t il_s = 0; il_s < run_layers_; ++il_s) {
        if (layers_[il_s].owns_indexer) {
          std::size_t score_bytes = 0u;
          if (batch_mode) {
            // In batch_mode SP2, indexer selection runs per state_run (not
            // across T * max_existing_pools), so size to the exact worst single
            // run to avoid permanent multi-GiB over-allocation on mixed
            // long-context + short-cold bursts.
            for (const auto& run : state_runs) {
              const State* bs = batch_states_[run[2]];
              const std::uint32_t run_rows = run[1] - run[0];
              const std::uint32_t existing =
                  bs != nullptr ? bs->indexers[il_s].pool_count : 0u;
              const std::uint32_t est_pools =
                  existing + (run_rows + kpool - 1u) / kpool + 8u;
              score_bytes = std::max(
                  score_bytes, static_cast<std::size_t>(run_rows) *
                                   ((est_pools + 7u) & ~7u) * sizeof(float));
            }
          } else {
            const std::uint32_t est_pools =
                current_->indexers[il_s].pool_count +
                (T + kpool - 1u) / kpool + 8u;
            const std::uint32_t est_s0 = (T + 1u) / 2u;
            score_bytes = static_cast<std::size_t>(est_s0) *
                          ((est_pools + 7u) & ~7u) * sizeof(float);
          }
          if (score_bytes > 0u) {
            idx_alloc_ms += EnsureIndexerScores(score_bytes);
          }
          break;
        }
      }
      for (std::uint32_t il_r = 0; il_r < run_layers_; ++il_r) {
        if (!layers_[il_r].dense_ffn) {
          (void)MaybeMirrorF32AsQ8(RouterFor(layers_[il_r], T),
                                   config_.num_experts, T, hidden);
        }
      }

      const auto sp2_start_bytes = [&](const void* payload,
                                       std::size_t valid_bytes,
                                       std::size_t wire_bytes,
                                       Communicator::QueuedPartial* q,
                                       hipEvent_t prof[4]) {
        ++ar_count_;
        if (prof != nullptr) ArmExchange(prof);
        std::string error;
        if (!comm_->QueuePartial(wire_bytes, q, &error)) {
          throw std::runtime_error("SP2 queue bytes failed: " + error);
        }
        if (NoStep13() || NoStep13Ar()) {
          Check(hipMemsetAsync(q->arrivals, 0, sizeof(std::uint32_t), nullptr),
                "sp2 arrivals reset");
        }
        CheckKernel(
            hy4_stage_bytes_padded(payload, valid_bytes, q->send, wire_bytes,
                                   SumsOf(q->send, wire_bytes), q->arrivals,
                                   q->ready, q->value),
            "sp2 stage bytes");
        if (prof != nullptr && prof[0] != nullptr) {
          Check(hipEventRecord(prof[1]), "sp2 profile stage");
        }
      };
      const auto sp2_start_f16 = [&](const float* partial,
                                     std::uint32_t valid_count,
                                     std::uint32_t wire_count,
                                     Communicator::QueuedPartial* q,
                                     hipEvent_t prof[4]) {
        ++ar_count_;
        if (prof != nullptr) ArmExchange(prof);
        const std::size_t wire_bytes =
            static_cast<std::size_t>(wire_count) * sizeof(__half);
        std::string error;
        if (!comm_->QueuePartial(wire_bytes, q, &error)) {
          throw std::runtime_error("SP2 queue f16 failed: " + error);
        }
        if (NoStep13() || NoStep13Ar()) {
          Check(hipMemsetAsync(q->arrivals, 0, sizeof(std::uint32_t), nullptr),
                "sp2 arrivals reset");
        }
        CheckKernel(
            hy4_stage_f16_padded(partial, valid_count, q->send, wire_count,
                                 SumsOf(q->send, wire_bytes), q->arrivals,
                                 q->ready, q->value),
            "sp2 stage f16");
        if (prof != nullptr && prof[0] != nullptr) {
          Check(hipEventRecord(prof[1]), "sp2 profile stage f16");
        }
      };
      const auto sp2_wait = [&](const Communicator::QueuedPartial& q,
                                hipEvent_t prof[4]) {
        if (prof != nullptr && prof[0] != nullptr) {
          Check(hipEventRecord(prof[2]), "sp2 profile wait");
        }
        CheckKernel(
            hy4_wait_value(q.arrived, q.value, q.wait_ticks, q.timed_out),
            "sp2 wait");
      };
      const auto sp2_close_prof = [&](hipEvent_t prof[4], int site,
                                      std::uint32_t count) {
        if (prof != nullptr) CloseExchange(prof, site, count);
      };

      bool own_attn_norm_ready = false;
      const bool attn_ar_f16 = UseArF16(
          kArAttnOut,
          static_cast<std::uint32_t>(std::min<std::size_t>(
              static_cast<std::size_t>(T) * hidden, std::size_t(1) << 20)));
      const bool lat_ar_f16 = UseArF16(kArLatent, T * latent);

      std::vector<EngramAsyncJob> sp2_eng_jobs;
      if (sp2_async_eng) {
        std::uint32_t prev_eng_after = 0u;
        for (std::uint32_t il_e = 0; il_e < run_layers_; ++il_e) {
          if (layers_[il_e].engram_index < 0) continue;
          const std::uint32_t earliest = std::max<std::uint32_t>(
              prev_eng_after, il_e > 6u ? il_e - 6u : 0u);
          if (earliest < il_e && il_e < engram_prefetch_.size() &&
              engram_prefetch_[il_e] != nullptr &&
              engram_prefetch_[il_e]->hashes.size() == T) {
            sp2_eng_jobs.push_back({earliest, il_e});
          }
          prev_eng_after = sp2_eng_f16_wide ? il_e : (il_e + 1u);
        }
      }
      struct Sp2EngState {
        enum class Phase : std::uint8_t {
          kIdle = 0,
          kNeedInputRs = 1,
          kNeedKvGemm = 2,
          kNpuInFlight = 3,
          kReady = 4,
        };
        bool active = false;
        Phase phase = Phase::kIdle;
        std::size_t job_cursor = 0;
        std::uint32_t target_il = 0;
        std::uint32_t start_il = 0;
        std::uint32_t off = 0;
        std::uint32_t kv_enqueued = 0;
        std::uint32_t npu_slots_used = 0;
        std::uint32_t npu_off[2] = {0u, 0u};
        Hy4NpuOffload::PendingJob npu_jobs[2]{};
      } sp2_eng;

      __half* own_eng_f16 =
          sp2_eng_in_mode
              ? (static_cast<__half*>(b_engram_rows_f16_) +
                 static_cast<std::size_t>(own_row0) * eng_in_w)
              : nullptr;

      const auto sp2_begin_eng = [&](std::uint32_t start_il,
                                     std::uint32_t target_il) {
        const DeviceLayer& tl = layers_[target_il];
        std::shared_ptr<EngramPrefetch> pf = engram_prefetch_[target_il];
        pf->ready_future.get();
        UploadEngramPrefetch(*pf);
        engram_prefetch_[target_il].reset();
        CheckKernel(hy4_engram_rows_norm_batch(
                        b_engram_rows_, tl.engram_lookup_norm.as<float>(),
                        b_engram_valid_, T, config_.engram_columns,
                        config_.engram_head_dim, 1.1920929e-07F),
                    "sp2 async engram norm");
        sp2_eng.active = true;
        sp2_eng.phase = sp2_eng_in_mode ? Sp2EngState::Phase::kNeedInputRs
                                        : Sp2EngState::Phase::kIdle;
        sp2_eng.start_il = start_il;
        sp2_eng.target_il = target_il;
        sp2_eng.off = 0u;
        sp2_eng.kv_enqueued = 0u;
        sp2_eng.npu_slots_used = 0u;
        sp2_eng.npu_jobs[0] = {};
        sp2_eng.npu_jobs[1] = {};
      };

      const auto sp2_eng_in_start_rs = [&](Communicator::QueuedPartial* q,
                                           hipEvent_t prof[4], int* rs_mode) {
        const bool eng_f16 = UseArF16(
            kArEngram,
            static_cast<std::uint32_t>(std::min<std::size_t>(
                static_cast<std::size_t>(T0) * eng_in_w, std::size_t(1) << 20)));
        float* peer_src =
            b_engram_rows_ + static_cast<std::size_t>(peer_row0) * eng_in_w;
        if (sp2_f16_rs && eng_f16) {
          sp2_start_f16(peer_src, peer_rows * eng_in_w, T0 * eng_in_w, q, prof);
          *rs_mode = 1;
        } else {
          sp2_start_bytes(
              peer_src,
              static_cast<std::size_t>(peer_rows) * eng_in_w * sizeof(float),
              static_cast<std::size_t>(T0) * eng_in_w * sizeof(float), q, prof);
          *rs_mode = eng_f16 ? (rank_ == 0u ? 4 : 3) : 2;
        }
      };

      const auto sp2_eng_in_finish_rs = [&](const Communicator::QueuedPartial& q,
                                            hipEvent_t prof[4], int rs_mode) {
        sp2_wait(q, prof);
        CheckKernel(
            hy4_sp2_finish_rs(
                b_engram_rows_ + static_cast<std::size_t>(own_row0) * eng_in_w,
                q.peer, own_rows * eng_in_w, rs_mode, own_eng_f16),
            "sp2 engram input rs");
        sp2_close_prof(prof, kArEngram, T0 * eng_in_w);
        sp2_eng.phase = Sp2EngState::Phase::kNeedKvGemm;
      };

      const auto sp2_eng_in_enqueue_npu = [&]() {
        if (!sp2_eng_in_mode || !sp2_eng.active ||
            sp2_eng.phase != Sp2EngState::Phase::kNeedKvGemm) {
          return;
        }
        std::uint32_t off = sp2_eng.kv_enqueued;
        while (off < own_rows && sp2_eng.npu_slots_used < 2u) {
          const int slot = static_cast<int>(sp2_eng.npu_slots_used);
          const Hy4NpuOffload::PendingJob job = npu_chunk_.EnqueueDirect(
              Hy4NpuOp::kEngramKv, sp2_eng.target_il, slot, /*is_peer=*/false,
              own_eng_f16 + static_cast<std::size_t>(off) * eng_in_w,
              own_rows - off);
          if (!job.active) break;
          sp2_eng.npu_off[sp2_eng.npu_slots_used] = off;
          sp2_eng.npu_jobs[sp2_eng.npu_slots_used] = job;
          ++sp2_eng.npu_slots_used;
          off += job.npu_rows;
        }
        sp2_eng.kv_enqueued = off;
        if (sp2_eng.npu_slots_used > 0u) {
          sp2_eng.phase = Sp2EngState::Phase::kNpuInFlight;
        }
      };

      const auto sp2_eng_in_run_gpu_kv = [&](const DeviceLayer& tl,
                                             std::uint32_t row_off,
                                             std::uint32_t rcnt) {
        if (rcnt == 0u) return;
        float* out_ptr =
            b_engram_kv_ +
            static_cast<std::size_t>(own_row0 + row_off) * eng_out_w;
        DenseMatmulN(tl.engram_kv, nullptr, out_ptr, eng_out_w, rcnt, eng_in_w,
                     nullptr,
                     own_eng_f16 + static_cast<std::size_t>(row_off) * eng_in_w);
        CheckKernel(
            hy4_add_bias_batch(out_ptr, tl.engram_kv_b.as<float>(), rcnt,
                               eng_out_w),
            "sp2 eng in bias");
      };

      const auto sp2_eng_in_finish_kv = [&](const DeviceLayer& tl) {
        if (!sp2_eng_in_mode || !sp2_eng.active ||
            sp2_eng.phase == Sp2EngState::Phase::kReady) {
          return;
        }
        if (sp2_eng.phase == Sp2EngState::Phase::kNeedInputRs) {
          Communicator::QueuedPartial q_eng_in{};
          std::array<hipEvent_t, 4> prof_eng_in{};
          prof_eng_in.fill(nullptr);
          int rs_mode = 2;
          sp2_eng_in_start_rs(&q_eng_in, prof_eng_in.data(), &rs_mode);
          sp2_eng_in_finish_rs(q_eng_in, prof_eng_in.data(), rs_mode);
        }
        for (std::uint32_t i = 0u; i < sp2_eng.npu_slots_used; ++i) {
          Hy4NpuOffload::PendingJob& job = sp2_eng.npu_jobs[i];
          const std::uint32_t row_off = sp2_eng.npu_off[i];
          std::uint32_t done = 0u;
          float* out_ptr =
              b_engram_kv_ +
              static_cast<std::size_t>(own_row0 + row_off) * eng_out_w;
          if (job.active) {
            (void)npu_chunk_.offload->FinishLinear(
                &job, tl.engram_kv_b.as<float>(), out_ptr, &done, nullptr);
          }
          if (done < job.npu_rows) {
            sp2_eng_in_run_gpu_kv(tl, row_off + done, job.npu_rows - done);
          }
        }
        sp2_eng.npu_slots_used = 0u;
        if (sp2_eng.kv_enqueued < own_rows) {
          sp2_eng_in_run_gpu_kv(tl, sp2_eng.kv_enqueued,
                                own_rows - sp2_eng.kv_enqueued);
          sp2_eng.kv_enqueued = own_rows;
        }
        sp2_eng.phase = Sp2EngState::Phase::kReady;
      };
      const auto sp2_run_eng_slice_sync = [&](const DeviceLayer& el,
                                              std::uint32_t off) {
        const std::uint32_t w_rows = std::min(eng_moe_slice, T0 - off);
        const std::uint32_t own_v =
            off < own_rows ? std::min(w_rows, own_rows - off) : 0u;
        const std::uint32_t peer_v =
            off < peer_rows ? std::min(w_rows, peer_rows - off) : 0u;
        const bool eng_f16 = UseArF16(
            kArEngram,
            static_cast<std::uint32_t>(std::min<std::size_t>(
                static_cast<std::size_t>(w_rows) * eng_out_w,
                std::size_t(1) << 20)));
        if (peer_v > 0u) {
          DenseMatmulN(
              el.engram_kv,
              b_engram_rows_ +
                  static_cast<std::size_t>(peer_row0 + off) * eng_in_w,
              b_engram_kv_ +
                  static_cast<std::size_t>(peer_row0 + off) * eng_out_w,
              eng_out_w, peer_v, eng_in_w);
        }
        Communicator::QueuedPartial q_eng{};
        std::array<hipEvent_t, 4> prof_eng{};
        prof_eng.fill(nullptr);
        float* peer_src =
            b_engram_kv_ +
            static_cast<std::size_t>(peer_row0 + off) * eng_out_w;
        int eng_rs_mode = 2;
        if (sp2_f16_rs && eng_f16) {
          sp2_start_f16(peer_src, peer_v * eng_out_w, w_rows * eng_out_w,
                        &q_eng, prof_eng.data());
          eng_rs_mode = 1;
        } else {
          sp2_start_bytes(
              peer_src,
              static_cast<std::size_t>(peer_v) * eng_out_w * sizeof(float),
              static_cast<std::size_t>(w_rows) * eng_out_w * sizeof(float),
              &q_eng, prof_eng.data());
          eng_rs_mode = eng_f16 ? (rank_ == 0u ? 4 : 3) : 2;
        }
        if (own_v > 0u) {
          DenseMatmulN(
              el.engram_kv,
              b_engram_rows_ +
                  static_cast<std::size_t>(own_row0 + off) * eng_in_w,
              b_engram_kv_ +
                  static_cast<std::size_t>(own_row0 + off) * eng_out_w,
              eng_out_w, own_v, eng_in_w);
        }
        sp2_wait(q_eng, prof_eng.data());
        if (own_v > 0u) {
          CheckKernel(
              hy4_sp2_finish_rs(
                  b_engram_kv_ +
                      static_cast<std::size_t>(own_row0 + off) * eng_out_w,
                  q_eng.peer, own_v * eng_out_w, eng_rs_mode),
              "sp2 engram rs");
        }
        sp2_close_prof(prof_eng.data(), kArEngram, w_rows * eng_out_w);
      };

      for (std::uint32_t il = 0; il < run_layers_; ++il) {
        const DeviceLayer& l = layers_[il];
        ar_note_ = il * 128u;
        ArmArProfile();
        if (!ar_samples_.empty()) DrainArProfile();

        const std::uint32_t layer_q_dim = l.heads * config_.key_length_mla;
        const std::uint32_t layer_v_dim = l.heads * v_head;
        const std::uint32_t cache_rows = l.is_swa ? SwaRows() : context_;
        const bool has_idx =
            l.owns_indexer && std::getenv("HY4_NO_INDEXER") == nullptr;

        hipEvent_t pf_ev[8] = {};
        if (prefill_timing) {
          for (auto& ev : pf_ev) {
            Check(hipEventCreate(&ev), "sp2 prefill timing event");
          }
          Check(hipEventRecord(pf_ev[0]), "sp2 pf ev 0");
        }

        // Step 1: Finish async Engram (or run sync fallback) & kick off next
        // upcoming Engram job 6 layers early!
        const auto pf_eng0 = std::chrono::steady_clock::now();
        if (l.engram_index >= 0 && std::getenv("HY4_NO_ENGRAM") == nullptr) {
          if (sp2_eng.active && sp2_eng.target_il == il) {
            if (sp2_eng_in_mode) {
              sp2_eng_in_finish_kv(l);
            } else {
              for (std::uint32_t off = sp2_eng.off; off < T0;
                   off += eng_moe_slice) {
                sp2_run_eng_slice_sync(l, off);
              }
              CheckKernel(
                  hy4_add_bias_batch(
                      b_engram_kv_ +
                          static_cast<std::size_t>(own_row0) * eng_out_w,
                      l.engram_kv_b.as<float>(), own_rows, eng_out_w),
                  "sp2 async engram bias");
            }
            CheckKernel(
                hy4_engram_gate_batch(
                    b_hc_state_ + own_hc_off,
                    b_engram_kv_ +
                        static_cast<std::size_t>(own_row0) * eng_out_w,
                    l.engram_gate.as<float>(), l.engram_hc_scale.as<float>(),
                    l.engram_pre_gamma.as<float>(), hc, hidden, own_rows,
                    1.1920929e-07F),
                "sp2 async engram gate");
            sp2_eng.active = false;
            sp2_eng.phase = Sp2EngState::Phase::kIdle;
            ++sp2_eng.job_cursor;
          } else {
            std::shared_ptr<EngramPrefetch> pf =
                il < engram_prefetch_.size() ? engram_prefetch_[il] : nullptr;
            if (pf != nullptr) {
              pf->ready_future.get();
              UploadEngramPrefetch(*pf);
              engram_prefetch_[il].reset();
            } else {
              AddEngramBatch(l, il, tokens, start_pos);
            }
            if (pf != nullptr) {
              CheckKernel(hy4_engram_rows_norm_batch(
                              b_engram_rows_, l.engram_lookup_norm.as<float>(),
                              b_engram_valid_, T, config_.engram_columns,
                              config_.engram_head_dim, 1.1920929e-07F),
                          "sp2 engram norm");
              for (std::uint32_t off = 0u; off < T0; off += eng_moe_slice) {
                sp2_run_eng_slice_sync(l, off);
              }
              CheckKernel(
                  hy4_add_bias_batch(
                      b_engram_kv_ +
                          static_cast<std::size_t>(own_row0) * eng_out_w,
                      l.engram_kv_b.as<float>(), own_rows, eng_out_w),
                  "sp2 engram bias");
              CheckKernel(
                  hy4_engram_gate_batch(
                      b_hc_state_ + own_hc_off,
                      b_engram_kv_ +
                          static_cast<std::size_t>(own_row0) * eng_out_w,
                      l.engram_gate.as<float>(), l.engram_hc_scale.as<float>(),
                      l.engram_pre_gamma.as<float>(), hc, hidden, own_rows,
                      1.1920929e-07F),
                  "sp2 engram gate");
            }
          }
          own_attn_norm_ready = false;
        }
        if (!sp2_eng.active && sp2_eng.job_cursor < sp2_eng_jobs.size() &&
            il == sp2_eng_jobs[sp2_eng.job_cursor].start_il) {
          sp2_begin_eng(sp2_eng_jobs[sp2_eng.job_cursor].start_il,
                        sp2_eng_jobs[sp2_eng.job_cursor].target_il);
        }
        if (prefill_timing) {
          Check(hipDeviceSynchronize(), "sp2 eng sync");
          pf_engram_ms += std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - pf_eng0)
                              .count();
          Check(hipEventRecord(pf_ev[1]), "sp2 pf ev 1");
        }

        // Step 2: Attention HC input norm on own_rows (skipped when fused at
        // the end of Layer il - 1).
        const auto pf_attn0 = std::chrono::steady_clock::now();
        __half* own_norm_f16 = static_cast<__half*>(b_norm_f16_) + own_h_off;
        __half* peer_norm_f16 = static_cast<__half*>(b_norm_f16_) + peer_h_off;
        if (own_attn_norm_ready) {
          own_attn_norm_ready = false;
        } else {
          CheckKernel(hy4_hc_norm_mix(b_hc_state_ + own_hc_off,
                                      l.hc_attn_fn.as<float>(),
                                      b_hc_mixes_ + own_mix_off, own_rows,
                                      hc * hidden, 2u * hc, config_.rms_eps),
                      "sp2 hc attn norm mix");
          CheckKernel(hy4_hc_mix_batch(b_hc_mixes_ + own_mix_off,
                                       l.hc_attn_scale.as<float>(),
                                       l.hc_attn_base.as<float>(), hc, own_rows,
                                       config_.hc_magnitude, config_.hc_eps,
                                       b_hc_pre_ + own_pre_off,
                                       b_hc_post_ + own_pre_off),
                      "sp2 hc attn mix");
          CheckKernel(
              hy4_hc_reduce_norm_f16(
                  b_hc_state_ + own_hc_off, b_hc_pre_ + own_pre_off,
                  l.attn_norm.as<float>(),
                  has_idx ? (b_norm_ + own_h_off) : nullptr, own_norm_f16, hc,
                  hidden, own_rows, config_.rms_eps),
              "sp2 hc attn reduce norm f16");
        }
        npu_chunk_.TryEnqueue(il, 0, /*is_peer=*/false, own_norm_f16, own_rows);

        // Step 3: Sequence-parallel wq_a, q_a_norm, wkv_a_mqa, StoreKvRingF16,
        // and Indexer K/V/Gate/Proj on own_rows, then send q_pack FIRST
        // (6.25 MiB SWA / 8.31 MiB MLA) overlapped under wq_b + absorb_q(own)!
        __half* own_qr_f16 =
            static_cast<__half*>(b_qr_norm_f16_) +
            static_cast<std::size_t>(own_row0) * config_.q_lora_rank;
        __half* peer_qr_f16 =
            static_cast<__half*>(b_qr_norm_f16_) +
            static_cast<std::size_t>(peer_row0) * config_.q_lora_rank;
        // Step 30 Track 3 (arena 2): wq_a co-execution. Slot 1 is free here
        // (the peer attn_gate only claims it after q_pack arrives), so XDNA2
        // runs the first 512-row band while the GPU runs the remaining rows,
        // and the whole of `b_qr_` lands before the q_a RMS-norm reads it.
        Hy4NpuOffload::PendingJob wqa_job{};
        if (npu_chunk_.policy.wqa_enabled && sp2_eng.npu_slots_used == 0u &&
            own_rows >= npu_chunk_.policy.min_op_rows) {
          wqa_job = npu_chunk_.EnqueueDirect(Hy4NpuOp::kWqA, il,
                                            /*slot=*/1, /*is_peer=*/false,
                                            own_norm_f16, own_rows);
        }
        if (wqa_job.active) {
          if (wqa_job.npu_rows < own_rows) {
            gufo::hip::LaunchBatchedQuantGEMMFp16(
                l.wq_a.type, l.wq_a.data,
                static_cast<const __half*>(own_norm_f16) +
                    static_cast<std::size_t>(wqa_job.npu_rows) * hidden,
                b_qr_ + static_cast<std::size_t>(wqa_job.npu_rows) *
                             config_.q_lora_rank,
                own_rows - wqa_job.npu_rows, config_.q_lora_rank, hidden,
                nullptr);
          }
          std::uint32_t wqa_done = 0u;
          (void)npu_chunk_.offload->FinishLinear(&wqa_job, nullptr, b_qr_,
                                                 &wqa_done, nullptr);
          if (wqa_done > wqa_job.npu_rows) wqa_done = wqa_job.npu_rows;
          if (wqa_done < wqa_job.npu_rows) {
            gufo::hip::LaunchBatchedQuantGEMMFp16(
                l.wq_a.type, l.wq_a.data,
                static_cast<const __half*>(own_norm_f16) +
                    static_cast<std::size_t>(wqa_done) * hidden,
                b_qr_ +
                    static_cast<std::size_t>(wqa_done) * config_.q_lora_rank,
                wqa_job.npu_rows - wqa_done, config_.q_lora_rank, hidden,
                nullptr);
          }
        } else {
          DenseMatmulN(l.wq_a, nullptr, b_qr_, config_.q_lora_rank, own_rows,
                       hidden, nullptr, own_norm_f16);
        }
        CheckKernel(
            hy4_rms_norm_f16(b_qr_, l.q_a_norm.as<float>(), nullptr, own_qr_f16,
                             own_rows, config_.q_lora_rank, config_.rms_eps),
            "sp2 q_a norm f16");
        DenseMatmulN(l.wkv_a_mqa, nullptr, b_kv_, kv_width, own_rows, hidden,
                     nullptr, own_norm_f16);
        if (batch_mode) {
          const std::uint32_t* pos_own = b_rope_pos_ + own_row0;
          if (LayerUsesQ8Kv(il)) {
            CheckKernel(
                hy4_kv_store_q8kv_pos(
                    b_kv_, l.kv_a_norm.as<float>(), sp2_kv_f16_,
                    reinterpret_cast<const std::int32_t*>(pos_own), own_rows,
                    kv_width, config_.kv_lora_rank, rot, 0u, 0u,
                    config_.RopeThetaFor(il), config_.rms_eps),
                "sp2 batch kv store q8");
          } else {
            CheckKernel(
                hy4_kv_store_ring_f16_pos(
                    b_kv_, l.kv_a_norm.as<float>(), pos_own, sp2_kv_f16_,
                    own_rows, kv_width, config_.kv_lora_rank, rot, 0u, 0u,
                    config_.RopeThetaFor(il), config_.rms_eps),
                "sp2 batch kv store f16");
          }
        } else {
          StoreKvRows(*current_, il, b_kv_, l.kv_a_norm.as<float>(), sp2_kv_f16_,
                      own_rows, kv_width, config_.kv_lora_rank, rot,
                      start_pos + own_row0, 0u, 0u, config_.RopeThetaFor(il),
                      config_.rms_eps, "sp2 kv store");
        }
        if (has_idx) {
          DenseMatmulN(l.indexer_attn_k, nullptr, b_idx_ik_, idx_width,
                       own_rows, hidden, nullptr, own_norm_f16);
          CheckKernel(hy4_rms_norm(b_idx_ik_, l.indexer_k_norm.as<float>(),
                                   b_idx_ik_, own_rows, idx_width,
                                   config_.rms_eps),
                      "sp2 idx k norm");
          DenseMatmulN(l.indexer_kpool_value, b_idx_ik_, b_idx_iv_, idx_width,
                       own_rows, idx_width);
          DenseMatmulN(l.indexer_kpool_gate, b_idx_ik_, b_idx_ig_, idx_width,
                       own_rows, idx_width);
          DenseMatmulN(l.indexer_proj, b_norm_ + own_h_off, b_idx_weights_,
                       idx_heads, own_rows, hidden, nullptr, own_norm_f16);
        }
        static_assert(kQ8KvRowBytes % (8u * sizeof(__half)) == 0u,
                      "SP2 KV pack/unpack requires 16-byte aligned rows");
        const std::uint32_t sp2_kv_w =
            LayerUsesQ8Kv(il)
                ? static_cast<std::uint32_t>(kQ8KvRowBytes / sizeof(__half))
                : kv_width;
        CheckKernel(
            hy4_sp2_pack_attn(own_qr_f16, sp2_kv_f16_,
                              has_idx ? b_idx_iv_ : nullptr,
                              has_idx ? b_idx_ig_ : nullptr,
                              has_idx ? b_idx_weights_ : nullptr, sp2_pack_buf_,
                              own_rows, T0, config_.q_lora_rank, sp2_kv_w,
                              idx_width, idx_heads, has_idx ? 1 : 0),
            "sp2 pack attn");

        const std::size_t attn_pack_bytes =
            static_cast<std::size_t>(T0) *
            (config_.q_lora_rank * sizeof(__half) + sp2_kv_w * sizeof(__half) +
             (has_idx ? (2u * idx_width + idx_heads) * sizeof(float) : 0u));
        Communicator::QueuedPartial q_pack{};
        std::array<hipEvent_t, 4> prof_pack{};
        prof_pack.fill(nullptr);
        sp2_start_bytes(sp2_pack_buf_, attn_pack_bytes, attn_pack_bytes,
                        &q_pack, prof_pack.data());

        const auto run_wqb_absorb = [&](std::uint32_t r0, std::uint32_t rcnt,
                                        const void* qr_f16_ptr,
                                        bool allow_npu) {
          float* q_slice =
              b_q_ + static_cast<std::size_t>(r0) * layer_q_dim;
          __half* q_abs_slice =
              b_q_abs_half_ + static_cast<std::size_t>(r0) * l.heads * kv_width;
          // Step 30 Track 3 (arena 2): the own-row wq_b may share slot 1 with
          // its 512-row band on XDNA2 (the wq_a job has already been
          // collected). The peer call runs right beside the peer attn_gate
          // enqueue, so it stays on the GPU.
          Hy4NpuOffload::PendingJob wqb_job{};
          if (allow_npu && npu_chunk_.policy.wqb_enabled &&
              sp2_eng.npu_slots_used == 0u &&
              rcnt >= npu_chunk_.policy.min_op_rows) {
            wqb_job = npu_chunk_.EnqueueDirect(Hy4NpuOp::kWqB, il,
                                              /*slot=*/1, /*is_peer=*/false,
                                              qr_f16_ptr, rcnt);
          }
          if (!wqb_job.active) {
            DenseMatmulN(l.wq_b, nullptr, q_slice, layer_q_dim, rcnt,
                         config_.q_lora_rank, nullptr, qr_f16_ptr);
          } else {
            if (wqb_job.npu_rows < rcnt) {
              gufo::hip::LaunchBatchedQuantGEMMFp16(
                  l.wq_b.type, l.wq_b.data,
                  static_cast<const __half*>(qr_f16_ptr) +
                      static_cast<std::size_t>(wqb_job.npu_rows) *
                          config_.q_lora_rank,
                  q_slice + static_cast<std::size_t>(wqb_job.npu_rows) *
                                layer_q_dim,
                  rcnt - wqb_job.npu_rows, layer_q_dim, config_.q_lora_rank,
                  nullptr);
            }
            std::uint32_t wqb_done = 0u;
            (void)npu_chunk_.offload->FinishLinear(&wqb_job, nullptr, q_slice,
                                                   &wqb_done, nullptr);
            if (wqb_done > wqb_job.npu_rows) wqb_done = wqb_job.npu_rows;
            if (wqb_done < wqb_job.npu_rows) {
              gufo::hip::LaunchBatchedQuantGEMMFp16(
                  l.wq_b.type, l.wq_b.data,
                  static_cast<const __half*>(qr_f16_ptr) +
                      static_cast<std::size_t>(wqb_done) *
                          config_.q_lora_rank,
                  q_slice +
                      static_cast<std::size_t>(wqb_done) * layer_q_dim,
                  wqb_job.npu_rows - wqb_done, layer_q_dim,
                  config_.q_lora_rank, nullptr);
            }
          }
          bool f16_abs = false;
          if (!batch_mode && text_rope_pos0_ok && hy4_proj_gemm_tiled(rcnt) != 0) {
            f16_abs =
                hy4_absorb_q_packed_pos0_f16_tiled(
                    q_slice, l.wk_b.data, rcnt, l.heads, nope,
                    config_.kv_lora_rank, rot, text_rope_pos0 + r0,
                    config_.RopeThetaFor(il), q_abs_slice, nullptr) != 0;
          }
          if (!f16_abs) {
            CheckKernel(hy4_split_q(q_slice, b_q_nope_, b_q_pe_, rcnt, l.heads,
                                    config_.key_length_mla, nope, rot),
                        "sp2 split q");
            if (batch_mode) {
              CheckKernel(
                  hy4_rope_pairs_pos(b_q_pe_, b_rope_pos_ + r0, rcnt, l.heads,
                                     rot, config_.RopeThetaFor(il)),
                  "sp2 batch q rope");
            } else {
              ApplyRopePairs(*current_, b_q_pe_, rcnt, l.heads, rot,
                             start_pos + r0, config_.RopeThetaFor(il),
                             "sp2 q rope");
            }
            CheckKernel(hy4_absorb_q_f16(b_q_nope_, b_q_pe_, l.wk_b.data, rcnt,
                                         l.heads, nope, config_.kv_lora_rank,
                                         rot, q_abs_slice),
                        "sp2 absorb q f16");
          }
        };

        run_wqb_absorb(own_row0, own_rows, own_qr_f16, /*allow_npu=*/true);

        bool precomputed_idx_q = false;
        if (has_idx && !batch_mode &&
            !Hy4FileExists("/tmp/hy4-no-idx-q-overlap")) {
          const std::uint32_t max_pools_pre = std::max<std::uint32_t>(
              1u, config_.indexer_top_k / kpool -
                      (config_.indexer_select_tail ? 1u : 0u));
          const std::uint32_t full_keys_pre = max_pools_pre * kpool;
          const std::uint32_t fast_pre =
              start_pos < full_keys_pre
                  ? std::min<std::uint32_t>(T, full_keys_pre - start_pos)
                  : 0u;
          const std::uint32_t sparse_pre = T - fast_pre;
          const std::uint32_t s0_pre = (sparse_pre + 1u) / 2u;
          const IndexerState& st_pre = current_->indexers[il];
          const bool use_f16_pre =
              step5b_idx_f16pool_ && idx_width == 128u &&
              st_pre.pool_f16 != nullptr && st_pre.pool_norm != nullptr;
          if (fast_pre == 0u && sparse_pre >= 256u && use_f16_pre &&
              s0_pre == T0 && own_rows > 0u) {
            DenseMatmulN(
                l.indexer_attn_q_b, nullptr,
                b_idx_iq_ +
                    static_cast<std::size_t>(own_row0) * idx_heads * idx_width,
                idx_heads * idx_width, own_rows, config_.q_lora_rank, nullptr,
                own_qr_f16);
            RopeTailTokens(
                *current_,
                b_idx_iq_ +
                    static_cast<std::size_t>(own_row0) * idx_heads * idx_width,
                own_rows, idx_heads, idx_width, rot, start_pos + own_row0,
                config_.RopeThetaFor(il), "sp2 idx q rope pre");
            precomputed_idx_q = true;
          }
        }

        sp2_wait(q_pack, prof_pack.data());
        CheckKernel(
            hy4_sp2_unpack_attn(
                sp2_pack_buf_, q_pack.peer, b_qr_norm_f16_,
                batch_mode ? sp2_kv_all_ : current_->kv_cache[il],
                has_idx ? b_idx_iv_ : nullptr,
                has_idx ? b_idx_ig_ : nullptr,
                has_idx ? b_idx_weights_ : nullptr, own_row0, own_rows,
                peer_row0, peer_rows, T0, batch_mode ? 0u : start_pos,
                batch_mode ? 0u : (l.is_swa ? cache_rows : 0u),
                config_.q_lora_rank, sp2_kv_w, idx_width, idx_heads,
                has_idx ? 1 : 0),
            "sp2 unpack attn");
        if (batch_mode) {
          const std::size_t row_bytes = KvRowBytes(il);
          for (const auto& run : state_runs) {
            const std::uint32_t begin = run[0];
            const std::uint32_t rows = run[1] - begin;
            State& s = *batch_states_[run[2]];
            const auto* src_base = static_cast<const std::byte*>(sp2_kv_all_) +
                                   static_cast<std::size_t>(begin) * row_bytes;
            auto* dst_base = static_cast<std::byte*>(s.kv_cache[il]);
            if (l.is_swa) {
              std::uint32_t copied = 0u;
              while (copied < rows) {
                const std::uint32_t slot =
                    (tok_pos[begin] + copied) % cache_rows;
                const std::uint32_t part =
                    std::min<std::uint32_t>(rows - copied, cache_rows - slot);
                Check(hipMemcpyAsync(
                          dst_base + static_cast<std::size_t>(slot) * row_bytes,
                          src_base +
                              static_cast<std::size_t>(copied) * row_bytes,
                          static_cast<std::size_t>(part) * row_bytes,
                          hipMemcpyDeviceToDevice, nullptr),
                      "sp2 batch swa kv scatter");
                copied += part;
              }
            } else {
              Check(hipMemcpyAsync(
                        dst_base +
                            static_cast<std::size_t>(tok_pos[begin]) * row_bytes,
                        src_base, static_cast<std::size_t>(rows) * row_bytes,
                        hipMemcpyDeviceToDevice, nullptr),
                    "sp2 batch mla kv scatter");
            }
          }
        }
        sp2_close_prof(prof_pack.data(), kArAttnOut,
                       static_cast<std::uint32_t>(attn_pack_bytes / 4u));

        // Step 4: Send q_norm SECOND (own_norm_f16 -> peer_norm_f16, 12 MiB),
        // 100% hidden under wq_b + absorb_q(peer) + Indexer / Attention Core!
        Communicator::QueuedPartial q_norm{};
        std::array<hipEvent_t, 4> prof_norm{};
        prof_norm.fill(nullptr);
        sp2_start_bytes(
            own_norm_f16,
            static_cast<std::size_t>(own_rows) * hidden * sizeof(__half),
            static_cast<std::size_t>(T0) * hidden * sizeof(__half), &q_norm,
            prof_norm.data());
        bool q_norm_open = true;
        const auto finish_q_norm = [&]() {
          if (q_norm_open) {
            sp2_wait(q_norm, prof_norm.data());
            Check(hipMemcpyAsync(peer_norm_f16, q_norm.peer,
                                 static_cast<std::size_t>(peer_rows) * hidden *
                                     sizeof(__half),
                                 hipMemcpyDeviceToDevice, nullptr),
                  "sp2 copy peer norm f16");
            sp2_close_prof(prof_norm.data(), kArAttnOut, T0 * (hidden / 2u));
            q_norm_open = false;
          }
        };

        run_wqb_absorb(peer_row0, peer_rows, peer_qr_f16, /*allow_npu=*/false);

        bool npu_peer_enqueued = false;
        const auto maybe_enqueue_npu_peer = [&]() {
          if (npu_peer_enqueued) return;
          if (!npu_chunk_.WillOffload(il, /*is_peer=*/true, peer_rows)) return;
          finish_q_norm();
          npu_chunk_.TryEnqueue(il, 1, /*is_peer=*/true, peer_norm_f16,
                                peer_rows);
          npu_peer_enqueued = true;
        };

        if (prefill_timing) {
          Check(hipEventRecord(pf_ev[2]), "sp2 pf ev 2");
        }

        // Step 5 & 6: Indexer split-query selection + out_half Attention!
        if (batch_mode) {
          if (has_idx) {
            const float theta = config_.RopeThetaFor(il);
            const std::uint32_t ring_rows = IndexerRingRows();
            const std::uint32_t max_pools = std::max<std::uint32_t>(
                1u, config_.indexer_top_k / kpool -
                        (config_.indexer_select_tail ? 1u : 0u));
            const std::uint32_t mask_cells = max_pools * kpool + kpool;
            const float idx_wscale =
                1.0F / std::sqrt(static_cast<float>(idx_width * idx_heads));
            std::vector<std::uint32_t> tap_rows(batch_states_.size(), 0u);
            maybe_enqueue_npu_peer();
            for (const auto& run : state_runs) {
              const std::uint32_t begin = run[0];
              const std::uint32_t end = run[1];
              const std::uint32_t rows = end - begin;
              const std::uint32_t pos0 = tok_pos[begin];
              State& s = *batch_states_[run[2]];
              IndexerState& st = s.indexers[il];
              CheckKernel(
                  hy4_indexer_store_chunk(
                      b_idx_iv_ + static_cast<std::size_t>(begin) * idx_width,
                      b_idx_ig_ + static_cast<std::size_t>(begin) * idx_width,
                      st.iv, st.ig, rows, idx_width, pos0, ring_rows),
                  "sp2 batch idx store");
              const std::uint32_t first_end =
                  pos0 + (kpool - 1u - pos0 % kpool) % kpool;
              const std::uint32_t pools =
                  first_end < pos0 + rows
                      ? (pos0 + rows - 1u - first_end) / kpool + 1u
                      : 0u;
              if (pools > 0u) {
                if (s.HasVisionRope()) {
                  CheckKernel(
                      hy4_indexer_pool_batch_mrope(
                          st.iv, st.ig, l.indexer_kpool_ape.as<float>(),
                          l.indexer_kpool_norm.as<float>(),
                          st.pool + static_cast<std::size_t>(st.pool_count) *
                                        idx_width,
                          first_end + 1u - kpool, pools, kpool, idx_width, rot,
                          s.DeviceRope(), theta, config_.rms_eps, ring_rows),
                      "sp2 batch idx pool mrope");
                } else {
                  CheckKernel(
                      hy4_indexer_pool_batch(
                          st.iv, st.ig, l.indexer_kpool_ape.as<float>(),
                          l.indexer_kpool_norm.as<float>(),
                          st.pool + static_cast<std::size_t>(st.pool_count) *
                                        idx_width,
                          first_end + 1u - kpool, pools, kpool, idx_width, rot,
                          theta, config_.rms_eps, ring_rows),
                      "sp2 batch idx pool");
                }
                st.pool_count += pools;
              }
              std::uint32_t fast = 0u;
              while (fast < rows && pos0 + fast < mask_cells) ++fast;
              if (fast > 0u) {
                CheckKernel(
                    (LayerUsesQ8Kv(il) ? hy4_mla_prefill_q8kv_out_half
                                       : hy4_mla_prefill_f16_out_half)(
                        static_cast<const __half*>(b_q_abs_half_) +
                            static_cast<std::size_t>(begin) * l.heads *
                                kv_width,
                        s.kv_cache[il], context_, 0,
                        static_cast<std::int32_t>(pos0), 0, nullptr, 0,
                        l.attn_sinks.as<float>(), mla_scale,
                        reinterpret_cast<__half*>(b_attn_heads_) +
                            static_cast<std::size_t>(begin) * l.heads *
                                config_.kv_lora_rank,
                        fast, l.heads, kv_width, config_.kv_lora_rank),
                    "sp2 batch mla fast out_half");
              }
              if (fast < rows) {
                const std::uint32_t sparse = rows - fast;
                const std::uint32_t first = begin + fast;
                if (st.pool_count > 0u) {
                  const bool use_f16pool = step5b_idx_f16pool_ &&
                                           idx_width == 128u &&
                                           st.pool_f16 != nullptr &&
                                           st.pool_norm != nullptr;
                  if (use_f16pool) {
                    SyncIndexerPoolF16(st, st.pool_count, idx_width);
                  }
                  CheckKernel(
                      hy4_indexer_fill_pool_counts(b_idx_pool_counts_,
                                                   pos0 + fast, sparse,
                                                   st.pool_count, kpool),
                      "sp2 batch idx pool counts");
                  idx_alloc_ms += EnsureIndexerScores(
                      static_cast<std::size_t>(sparse) *
                      ((st.pool_count + 7u) & ~7u) * sizeof(float));
                  DenseMatmulN(
                      l.indexer_attn_q_b, nullptr,
                      b_idx_iq_ + static_cast<std::size_t>(first) * idx_heads *
                                      idx_width,
                      idx_heads * idx_width, sparse, config_.q_lora_rank,
                      nullptr,
                      static_cast<const __half*>(b_qr_norm_f16_) +
                          static_cast<std::size_t>(first) *
                              config_.q_lora_rank);
                  RopeTailTokens(
                      s,
                      b_idx_iq_ + static_cast<std::size_t>(first) * idx_heads *
                                      idx_width,
                      sparse, idx_heads, idx_width, rot, pos0 + fast, theta,
                      "sp2 batch idx q rope");
                  if (use_f16pool) {
                    CheckKernel(
                        hy4_indexer_select_batch_f16pool(
                            b_idx_iq_ + static_cast<std::size_t>(first) *
                                            idx_heads * idx_width,
                            b_idx_weights_ +
                                static_cast<std::size_t>(first) * idx_heads,
                            st.pool, st.pool_f16, st.pool_norm,
                            b_idx_pool_counts_, sparse, st.pool_count,
                            idx_heads, idx_width, idx_wscale, max_pools,
                            config_.indexer_top_k, kpool, pos0 + fast,
                            mask_cells, b_idx_scores_batch_,
                            b_idx_selected_batch_,
                            b_mask_cells_ +
                                static_cast<std::size_t>(first) * mask_cells),
                        "sp2 batch idx select f16pool");
                  } else {
                    CheckKernel(
                        hy4_indexer_select_batch(
                            b_idx_iq_ + static_cast<std::size_t>(first) *
                                            idx_heads * idx_width,
                            b_idx_weights_ +
                                static_cast<std::size_t>(first) * idx_heads,
                            st.pool, b_idx_pool_counts_, sparse, st.pool_count,
                            idx_heads, idx_width, idx_wscale, max_pools,
                            config_.indexer_top_k, kpool, pos0 + fast,
                            mask_cells, b_idx_scores_batch_,
                            b_idx_selected_batch_,
                            b_mask_cells_ +
                                static_cast<std::size_t>(first) * mask_cells),
                        "sp2 batch idx select f32");
                  }
                  CheckKernel(
                      (LayerUsesQ8Kv(il) ? hy4_mla_prefill_q8kv_out_half
                                         : hy4_mla_prefill_f16_out_half)(
                          static_cast<const __half*>(b_q_abs_half_) +
                              static_cast<std::size_t>(first) * l.heads *
                                  kv_width,
                          s.kv_cache[il], context_, 0,
                          static_cast<std::int32_t>(pos0 + fast), 0,
                          b_mask_cells_ +
                              static_cast<std::size_t>(first) * mask_cells,
                          mask_cells, l.attn_sinks.as<float>(), mla_scale,
                          reinterpret_cast<__half*>(b_attn_heads_) +
                              static_cast<std::size_t>(first) * l.heads *
                                  config_.kv_lora_rank,
                          sparse, l.heads, kv_width, config_.kv_lora_rank),
                      "sp2 batch mla sparse out_half");
                } else {
                  CheckKernel(
                      (LayerUsesQ8Kv(il) ? hy4_mla_prefill_q8kv_out_half
                                         : hy4_mla_prefill_f16_out_half)(
                          static_cast<const __half*>(b_q_abs_half_) +
                              static_cast<std::size_t>(first) * l.heads *
                                  kv_width,
                          s.kv_cache[il], context_, 0,
                          static_cast<std::int32_t>(pos0 + fast), 0, nullptr, 0,
                          l.attn_sinks.as<float>(), mla_scale,
                          reinterpret_cast<__half*>(b_attn_heads_) +
                              static_cast<std::size_t>(first) * l.heads *
                                  config_.kv_lora_rank,
                          sparse, l.heads, kv_width, config_.kv_lora_rank),
                      "sp2 batch mla nopool out_half");
                }
              }
              if (begin == 0u && st.pool_count > 0u) {
                capture_in_pass_taps(il, end, begin + fast, b_mask_cells_,
                                     mask_cells, true, 0u);
              }
              if (s.dfly_tap_rows == 1u && rows > 1u) {
                const std::uint32_t last_t = end - 1u;
                const std::uint32_t last_pos = tok_pos[last_t];
                const std::int32_t* last_sel =
                    (last_pos >= mask_cells && st.pool_count > 0u)
                        ? b_mask_cells_ +
                              static_cast<std::size_t>(last_t) * mask_cells
                        : nullptr;
                CaptureDflySelection(s, il, last_sel, last_sel != nullptr);
                tap_rows[run[2]] = 1u;
              } else {
                for (std::uint32_t t = begin; t < end; ++t) {
                  const std::uint32_t pos = tok_pos[t];
                  const std::int32_t* sel =
                      (pos >= mask_cells && st.pool_count > 0u)
                          ? b_mask_cells_ +
                                static_cast<std::size_t>(t) * mask_cells
                          : nullptr;
                  CaptureDflySelectionRow(s, il, sel, sel != nullptr,
                                          tap_rows[run[2]]++);
                }
              }
            }
          } else if (l.is_swa) {
            maybe_enqueue_npu_peer();
            for (const auto& run : state_runs) {
              const std::uint32_t begin = run[0];
              const std::uint32_t rows = run[1] - begin;
              State& s = *batch_states_[run[2]];
              CheckKernel(
                  hy4_mla_prefill_f16_out_half(
                      static_cast<const __half*>(b_q_abs_half_) +
                          static_cast<std::size_t>(begin) * l.heads * kv_width,
                      s.kv_cache[il], cache_rows, 0,
                      static_cast<std::int32_t>(tok_pos[begin]),
                      config_.sliding_window, nullptr, 0,
                      l.attn_sinks.as<float>(), mla_scale,
                      reinterpret_cast<__half*>(b_attn_heads_) +
                          static_cast<std::size_t>(begin) * l.heads *
                              config_.kv_lora_rank,
                      rows, l.heads, kv_width, config_.kv_lora_rank),
                  "sp2 batch swa prefill out_half");
            }
          } else {
            maybe_enqueue_npu_peer();
            for (const auto& run : state_runs) {
              const std::uint32_t begin = run[0];
              const std::uint32_t rows = run[1] - begin;
              State& s = *batch_states_[run[2]];
              CheckKernel(
                  (LayerUsesQ8Kv(il) ? hy4_mla_prefill_q8kv_out_half
                                     : hy4_mla_prefill_f16_out_half)(
                      static_cast<const __half*>(b_q_abs_half_) +
                          static_cast<std::size_t>(begin) * l.heads * kv_width,
                      s.kv_cache[il], cache_rows, 0,
                      static_cast<std::int32_t>(tok_pos[begin]), 0, nullptr, 0,
                      l.attn_sinks.as<float>(), mla_scale,
                      reinterpret_cast<__half*>(b_attn_heads_) +
                          static_cast<std::size_t>(begin) * l.heads *
                              config_.kv_lora_rank,
                      rows, l.heads, kv_width, config_.kv_lora_rank),
                  "sp2 batch dense prefill out_half");
            }
          }
        } else if (has_idx) {
          hipEvent_t idx_ev[4] = {};
          if (prefill_timing) {
            for (auto& ev : idx_ev) {
              Check(hipEventCreate(&ev), "sp2 idx ev");
            }
            Check(hipEventRecord(idx_ev[0]), "sp2 idx ev 0");
          }
          const float theta = config_.RopeThetaFor(il);
          IndexerState& st = current_->indexers[il];
          const std::uint32_t max_pools = std::max<std::uint32_t>(
              1u, config_.indexer_top_k / kpool -
                      (config_.indexer_select_tail ? 1u : 0u));
          const std::uint32_t mask_cells = max_pools * kpool + kpool;
          const std::uint32_t full_keys = max_pools * kpool;
          std::uint32_t fast = 0u;
          if (start_pos < full_keys) {
            fast = std::min<std::uint32_t>(T, full_keys - start_pos);
          }
          const std::uint32_t first_end =
              start_pos + (kpool - 1u - start_pos % kpool) % kpool;
          const std::uint32_t pools =
              first_end < start_pos + T
                  ? (start_pos + T - 1u - first_end) / kpool + 1u
                  : 0u;
          CheckKernel(hy4_indexer_store_chunk(b_idx_iv_, b_idx_ig_, st.iv,
                                              st.ig, T, idx_width, start_pos,
                                              IndexerRingRows()),
                      "sp2 idx store");
          if (pools > 0u) {
            if (current_->HasVisionRope()) {
              CheckKernel(
                  hy4_indexer_pool_batch_mrope(
                      st.iv, st.ig, l.indexer_kpool_ape.as<float>(),
                      l.indexer_kpool_norm.as<float>(),
                      st.pool +
                          static_cast<std::size_t>(st.pool_count) * idx_width,
                      first_end + 1u - kpool, pools, kpool, idx_width, rot,
                      current_->DeviceRope(), theta, config_.rms_eps,
                      IndexerRingRows()),
                  "sp2 idx pool mrope");
            } else {
              CheckKernel(
                  hy4_indexer_pool_batch(
                      st.iv, st.ig, l.indexer_kpool_ape.as<float>(),
                      l.indexer_kpool_norm.as<float>(),
                      st.pool +
                          static_cast<std::size_t>(st.pool_count) * idx_width,
                      first_end + 1u - kpool, pools, kpool, idx_width, rot,
                      theta, config_.rms_eps, IndexerRingRows()),
                  "sp2 idx pool");
            }
            st.pool_count += pools;
          }
          if (prefill_timing) {
            Check(hipEventRecord(idx_ev[1]), "sp2 idx ev 1");
          }
          if (fast < T && st.pool_count > 0u) {
            const std::uint32_t sparse = T - fast;
            const bool use_f16pool = step5b_idx_f16pool_ &&
                                     idx_width == 128u &&
                                     st.pool_f16 != nullptr &&
                                     st.pool_norm != nullptr;
            if (use_f16pool) {
              SyncIndexerPoolF16(st, st.pool_count, idx_width);
            }
            CheckKernel(hy4_indexer_fill_pool_counts(
                            b_idx_pool_counts_, start_pos + fast, sparse,
                            st.pool_count, kpool),
                        "sp2 idx pool counts");
            const float idx_wscale =
                1.0F / std::sqrt(static_cast<float>(idx_width * idx_heads));
            if (sparse >= 256u && use_f16pool) {
              const std::uint32_t s0 = (sparse + 1u) / 2u;
              const std::uint32_t s1 = sparse - s0;
              const std::uint32_t s_row0 = (rank_ == 0u) ? 0u : s0;
              const std::uint32_t s_rows = (rank_ == 0u) ? s0 : s1;
              const std::uint32_t s_peer0 = (rank_ == 0u) ? s0 : 0u;
              const std::uint32_t s_peer_rows = (rank_ == 0u) ? s1 : s0;
              const std::uint32_t q_row0 = fast + s_row0;
              idx_alloc_ms += EnsureIndexerScores(
                  static_cast<std::size_t>(s_rows) *
                  ((st.pool_count + 7u) & ~7u) * sizeof(float));
              if (!precomputed_idx_q) {
                DenseMatmulN(
                    l.indexer_attn_q_b, nullptr,
                    b_idx_iq_ +
                        static_cast<std::size_t>(q_row0) * idx_heads * idx_width,
                    idx_heads * idx_width, s_rows, config_.q_lora_rank, nullptr,
                    static_cast<const __half*>(b_qr_norm_f16_) +
                        static_cast<std::size_t>(q_row0) * config_.q_lora_rank);
                RopeTailTokens(
                    *current_,
                    b_idx_iq_ +
                        static_cast<std::size_t>(q_row0) * idx_heads * idx_width,
                    s_rows, idx_heads, idx_width, rot, start_pos + q_row0, theta,
                    "sp2 idx q rope");
              }
              CheckKernel(
                  hy4_indexer_select_batch_f16pool(
                      b_idx_iq_ + static_cast<std::size_t>(q_row0) * idx_heads *
                                      idx_width,
                      b_idx_weights_ +
                          static_cast<std::size_t>(q_row0) * idx_heads,
                      st.pool, st.pool_f16, st.pool_norm,
                      b_idx_pool_counts_ + s_row0, s_rows, st.pool_count,
                      idx_heads, idx_width, idx_wscale, max_pools,
                      config_.indexer_top_k, kpool, start_pos + q_row0,
                      mask_cells, b_idx_scores_batch_,
                      b_idx_selected_batch_ +
                          static_cast<std::size_t>(s_row0) * max_pools,
                      /*cells=*/nullptr),
                  "sp2 idx select split");

              // Expand own s_rows cells FIRST, start q_sel RDMA, and overlap
              // MlaPrefill on (fast + own s_rows) while q_sel flies!
              if (s_rows > 0u) {
                CheckKernel(
                    hy4_indexer_expand_cells(
                        b_idx_selected_batch_ +
                            static_cast<std::size_t>(s_row0) * max_pools,
                        b_idx_pool_counts_ + s_row0, s_rows, max_pools,
                        mask_cells, kpool, start_pos + fast + s_row0,
                        config_.indexer_top_k,
                        b_mask_cells_ +
                            static_cast<std::size_t>(fast + s_row0) *
                                mask_cells),
                    "sp2 idx expand own cells");
              }

              // Finish q_norm (already arrived ~6 ms ago!) before q_sel so
              // strictly at most 1 RDMA exchange is ever in flight!
              finish_q_norm();
              maybe_enqueue_npu_peer();

              Communicator::QueuedPartial q_sel{};
              std::array<hipEvent_t, 4> prof_sel{};
              prof_sel.fill(nullptr);
              const bool sel_u16 = (st.pool_count < 65535u);
              const std::uint32_t total_u16 = (s0 * max_pools + 1u) & ~1u;
              if (sel_u16) {
                const std::size_t sel_wire =
                    static_cast<std::size_t>(total_u16) * sizeof(std::uint16_t);
                CheckKernel(
                    hy4_sp2_pack_sel_u16(
                        b_idx_selected_batch_ +
                            static_cast<std::size_t>(s_row0) * max_pools,
                        sp2_pack_buf_, s_rows * max_pools, total_u16),
                    "sp2 pack sel u16");
                sp2_start_bytes(sp2_pack_buf_, sel_wire, sel_wire, &q_sel,
                                prof_sel.data());
              } else {
                const std::size_t valid_b =
                    static_cast<std::size_t>(s_rows) * max_pools *
                    sizeof(std::int32_t);
                const std::size_t wire_b =
                    static_cast<std::size_t>(s0) * max_pools *
                    sizeof(std::int32_t);
                sp2_start_bytes(
                    b_idx_selected_batch_ +
                        static_cast<std::size_t>(s_row0) * max_pools,
                    valid_b, wire_b, &q_sel, prof_sel.data());
              }

              if (prefill_timing) {
                Check(hipEventRecord(idx_ev[2]), "sp2 idx ev 2");
              }

              const auto run_mla_slice = [&](std::uint32_t sub_t0,
                                             std::uint32_t sub_n,
                                             bool use_sel) {
                if (sub_n == 0u) return;
                const auto* q_sub =
                    static_cast<const __half*>(b_q_abs_half_) +
                    static_cast<std::size_t>(sub_t0) * l.heads * kv_width;
                const std::int32_t* sel_sub =
                    use_sel ? (b_mask_cells_ +
                               static_cast<std::size_t>(sub_t0) * mask_cells)
                            : nullptr;
                auto* out_sub =
                    reinterpret_cast<__half*>(b_attn_heads_) +
                    static_cast<std::size_t>(sub_t0) * l.heads *
                        config_.kv_lora_rank;
                CheckKernel(
                    LayerUsesQ8Kv(il)
                        ? hy4_mla_prefill_q8kv_out_half(
                              q_sub, current_->kv_cache[il], context_, 0,
                              static_cast<std::int32_t>(start_pos + sub_t0), 0,
                              sel_sub, mask_cells, l.attn_sinks.as<float>(),
                              mla_scale, out_sub, sub_n, l.heads, kv_width,
                              config_.kv_lora_rank)
                        : hy4_mla_prefill_f16_out_half(
                              q_sub, current_->kv_cache[il], context_, 0,
                              static_cast<std::int32_t>(start_pos + sub_t0), 0,
                              sel_sub, mask_cells, l.attn_sinks.as<float>(),
                              mla_scale, out_sub, sub_n, l.heads, kv_width,
                              config_.kv_lora_rank),
                    "sp2 mla prefill slice");
              };

              if (!Hy4FileExists("/tmp/hy4-no-sel-overlap")) {
                if (s_row0 == 0u) {
                  run_mla_slice(0u, fast + s_rows, fast + s_rows > fast);
                } else {
                  if (fast > 0u) run_mla_slice(0u, fast, false);
                  run_mla_slice(fast + s_row0, s_rows, true);
                }
              }

              sp2_wait(q_sel, prof_sel.data());
              if (sel_u16) {
                CheckKernel(
                    hy4_sp2_unpack_sel_u16(
                        q_sel.peer,
                        b_idx_selected_batch_ +
                            static_cast<std::size_t>(s_peer0) * max_pools,
                        s_peer_rows * max_pools),
                    "sp2 unpack sel u16");
                sp2_close_prof(prof_sel.data(), kArAttnRow, total_u16 / 2u);
              } else {
                Check(hipMemcpyAsync(
                          b_idx_selected_batch_ +
                              static_cast<std::size_t>(s_peer0) * max_pools,
                          q_sel.peer,
                          static_cast<std::size_t>(s_peer_rows) * max_pools *
                              sizeof(std::int32_t),
                          hipMemcpyDeviceToDevice, nullptr),
                      "sp2 copy sel i32");
                sp2_close_prof(prof_sel.data(), kArAttnRow, s0 * max_pools);
              }
              if (s_peer_rows > 0u) {
                CheckKernel(
                    hy4_indexer_expand_cells(
                        b_idx_selected_batch_ +
                            static_cast<std::size_t>(s_peer0) * max_pools,
                        b_idx_pool_counts_ + s_peer0, s_peer_rows, max_pools,
                        mask_cells, kpool, start_pos + fast + s_peer0,
                        config_.indexer_top_k,
                        b_mask_cells_ +
                            static_cast<std::size_t>(fast + s_peer0) *
                                mask_cells),
                    "sp2 idx expand peer cells");
              }
              CaptureDflyBatchSelections(*current_, il, T, fast, b_mask_cells_,
                                         mask_cells, true);
              capture_in_pass_taps(il, T, fast, b_mask_cells_, mask_cells,
                                   true, 0u);
              if (!Hy4FileExists("/tmp/hy4-no-sel-overlap")) {
                run_mla_slice(fast + s_peer0, s_peer_rows, true);
              } else {
                run_mla_slice(0u, T, true);
              }
            } else {
              idx_alloc_ms += EnsureIndexerScores(
                  static_cast<std::size_t>(sparse) *
                  ((st.pool_count + 7u) & ~7u) * sizeof(float));
              DenseMatmulN(
                  l.indexer_attn_q_b, nullptr,
                  b_idx_iq_ +
                      static_cast<std::size_t>(fast) * idx_heads * idx_width,
                  idx_heads * idx_width, sparse, config_.q_lora_rank, nullptr,
                  static_cast<const __half*>(b_qr_norm_f16_) +
                      static_cast<std::size_t>(fast) * config_.q_lora_rank);
              RopeTailTokens(
                  *current_,
                  b_idx_iq_ +
                      static_cast<std::size_t>(fast) * idx_heads * idx_width,
                  sparse, idx_heads, idx_width, rot, start_pos + fast, theta,
                  "sp2 idx q rope small");
              if (use_f16pool) {
                CheckKernel(
                    hy4_indexer_select_batch_f16pool(
                        b_idx_iq_ + static_cast<std::size_t>(fast) * idx_heads *
                                        idx_width,
                        b_idx_weights_ +
                            static_cast<std::size_t>(fast) * idx_heads,
                        st.pool, st.pool_f16, st.pool_norm, b_idx_pool_counts_,
                        sparse, st.pool_count, idx_heads, idx_width, idx_wscale,
                        max_pools, config_.indexer_top_k, kpool,
                        start_pos + fast, mask_cells, b_idx_scores_batch_,
                        b_idx_selected_batch_,
                        b_mask_cells_ +
                            static_cast<std::size_t>(fast) * mask_cells),
                    "sp2 idx select full");
              } else {
                CheckKernel(
                    hy4_indexer_select_batch(
                        b_idx_iq_ + static_cast<std::size_t>(fast) * idx_heads *
                                        idx_width,
                        b_idx_weights_ +
                            static_cast<std::size_t>(fast) * idx_heads,
                        st.pool, b_idx_pool_counts_, sparse, st.pool_count,
                        idx_heads, idx_width, idx_wscale, max_pools,
                        config_.indexer_top_k, kpool, start_pos + fast,
                        mask_cells, b_idx_scores_batch_, b_idx_selected_batch_,
                        b_mask_cells_ +
                            static_cast<std::size_t>(fast) * mask_cells),
                    "sp2 idx select f32");
              }
              if (prefill_timing) {
                Check(hipEventRecord(idx_ev[2]), "sp2 idx ev 2");
              }
              CaptureDflyBatchSelections(*current_, il, T, fast, b_mask_cells_,
                                         mask_cells, true);
              capture_in_pass_taps(il, T, fast, b_mask_cells_, mask_cells,
                                   true, 0u);
              maybe_enqueue_npu_peer();
              CheckKernel(
                  LayerUsesQ8Kv(il)
                      ? hy4_mla_prefill_q8kv_out_half(
                            b_q_abs_half_, current_->kv_cache[il], context_, 0,
                            static_cast<std::int32_t>(start_pos), 0,
                            b_mask_cells_, mask_cells, l.attn_sinks.as<float>(),
                            mla_scale, b_attn_heads_, T, l.heads, kv_width,
                            config_.kv_lora_rank)
                      : hy4_mla_prefill_f16_out_half(
                            b_q_abs_half_, current_->kv_cache[il], context_, 0,
                            static_cast<std::int32_t>(start_pos), 0,
                            b_mask_cells_, mask_cells, l.attn_sinks.as<float>(),
                            mla_scale, b_attn_heads_, T, l.heads, kv_width,
                            config_.kv_lora_rank),
                  "sp2 mla prefill out_half small");
            }
          } else {
            if (prefill_timing) {
              Check(hipEventRecord(idx_ev[2]), "sp2 idx ev 2");
            }
            current_->dfly_tap_rows = 0;
            maybe_enqueue_npu_peer();
            CheckKernel(
                LayerUsesQ8Kv(il)
                    ? hy4_mla_prefill_q8kv_out_half(
                          b_q_abs_half_, current_->kv_cache[il], context_, 0,
                          static_cast<std::int32_t>(start_pos), 0, nullptr,
                          mask_cells, l.attn_sinks.as<float>(), mla_scale,
                          b_attn_heads_, T, l.heads, kv_width,
                          config_.kv_lora_rank)
                    : hy4_mla_prefill_f16_out_half(
                          b_q_abs_half_, current_->kv_cache[il], context_, 0,
                          static_cast<std::int32_t>(start_pos), 0, nullptr,
                          mask_cells, l.attn_sinks.as<float>(), mla_scale,
                          b_attn_heads_, T, l.heads, kv_width,
                          config_.kv_lora_rank),
                "sp2 mla prefill dense fast");
          }
          if (prefill_timing) {
            Check(hipEventRecord(idx_ev[3]), "sp2 idx ev 3");
            indexer_events.push_back(
                {idx_ev[0], idx_ev[1], idx_ev[2], idx_ev[3]});
          }
        } else if (l.is_swa) {
          const std::uint32_t swa_t0 = (T / 2u) & ~15u;
          const bool swa_2half =
              !NoStep12() && !Hy4FileExists("/tmp/hy4-no-step12-swa-split") &&
              T >= 1536u && swa_t0 >= 512u && (T - swa_t0) >= 512u &&
              !npu_peer_enqueued &&
              npu_chunk_.WillOffload(il, /*is_peer=*/true, peer_rows);
          if (swa_2half) {
            CheckKernel(
                hy4_mla_prefill_f16_out_half(
                    b_q_abs_half_, current_->kv_cache[il], cache_rows, 0,
                    static_cast<std::int32_t>(start_pos), config_.sliding_window,
                    nullptr, 0, l.attn_sinks.as<float>(), mla_scale,
                    b_attn_heads_, swa_t0, l.heads, kv_width,
                    config_.kv_lora_rank),
                "sp2 swa prefill out_half s0");
            maybe_enqueue_npu_peer();
            CheckKernel(
                hy4_mla_prefill_f16_out_half(
                    static_cast<const __half*>(b_q_abs_half_) +
                        static_cast<std::size_t>(swa_t0) * l.heads * kv_width,
                    current_->kv_cache[il], cache_rows, 0,
                    static_cast<std::int32_t>(start_pos + swa_t0),
                    config_.sliding_window, nullptr, 0,
                    l.attn_sinks.as<float>(), mla_scale,
                    reinterpret_cast<__half*>(b_attn_heads_) +
                        static_cast<std::size_t>(swa_t0) * l.heads *
                            config_.kv_lora_rank,
                    T - swa_t0, l.heads, kv_width, config_.kv_lora_rank),
                "sp2 swa prefill out_half s1");
          } else {
            maybe_enqueue_npu_peer();
            CheckKernel(
                hy4_mla_prefill_f16_out_half(
                    b_q_abs_half_, current_->kv_cache[il], cache_rows, 0,
                    static_cast<std::int32_t>(start_pos), config_.sliding_window,
                    nullptr, 0, l.attn_sinks.as<float>(), mla_scale,
                    b_attn_heads_, T, l.heads, kv_width, config_.kv_lora_rank),
                "sp2 swa prefill out_half");
          }
        } else {
          maybe_enqueue_npu_peer();
          CheckKernel(
              LayerUsesQ8Kv(il)
                  ? hy4_mla_prefill_q8kv_out_half(
                        b_q_abs_half_, current_->kv_cache[il], cache_rows, 0,
                        static_cast<std::int32_t>(start_pos), 0, nullptr, 0,
                        l.attn_sinks.as<float>(), mla_scale, b_attn_heads_, T,
                        l.heads, kv_width, config_.kv_lora_rank)
                  : hy4_mla_prefill_f16_out_half(
                        b_q_abs_half_, current_->kv_cache[il], cache_rows, 0,
                        static_cast<std::int32_t>(start_pos), 0, nullptr, 0,
                        l.attn_sinks.as<float>(), mla_scale, b_attn_heads_, T,
                        l.heads, kv_width, config_.kv_lora_rank),
              "sp2 dense prefill out_half");
        }
        finish_q_norm();
        if (prefill_timing) {
          Check(hipEventRecord(pf_ev[3]), "sp2 pf ev 3");
        }

        std::uint32_t partial_moe_prep = 0u;
        const auto run_moe_prep_slice = [&](std::uint32_t r0,
                                            std::uint32_t rcnt) {
          if (rcnt == 0u) return;
          const DeviceTensor router_eff = MaybeMirrorF32AsQ8(
              RouterFor(l, T), config_.num_experts, T, hidden);
          const std::size_t abs_r0 = static_cast<std::size_t>(own_row0) + r0;
          const __half* norm_sub =
              own_norm_f16 + static_cast<std::size_t>(r0) * hidden;
          float* rlogits_sub =
              b_router_logits_ + abs_r0 * config_.num_experts;
          float* rin_sub = b_routed_in_ + abs_r0 * latent;
          std::int32_t* sel_sub = b_selected_ + abs_r0 * used;
          float* rw_sub = b_router_weights_ + abs_r0 * used;
          __half* xh_sub = moe_x_half_ + abs_r0 * latent;
          DenseMatmulN(router_eff, nullptr, rlogits_sub, config_.num_experts,
                       rcnt, hidden, nullptr, norm_sub);
          DenseMatmulN(l.routed_down, nullptr, rin_sub, latent, rcnt, hidden,
                       nullptr, norm_sub);
          CheckKernel(
              hy4_router_topk(
                  rlogits_sub,
                  l.router_bias.empty() ? nullptr : l.router_bias.as<float>(),
                  rcnt, config_.num_experts, used, config_.expert_weights_scale,
                  sel_sub, rw_sub),
              "sp2 router topk");
          qrocm::NarrowActivations(rin_sub, xh_sub, false,
                                   static_cast<std::size_t>(rcnt) * latent,
                                   nullptr);
        };

        // Step 7: Peer-first wv_b + attn_gate + wo -> q_attn (12.58 MiB FP16
        // RS) overlapped with ALL THREE of own wv_b + attn_gate + wo (~8.9 ms
        // WMMA compute completely hiding ~6.2 ms wire) -> 1-launch fused HC!
        const bool did_full_wv_gate =
            (std::getenv("HY4_SP2_FULL_WV") != nullptr ||
             Hy4FileExists("/tmp/hy4-sp2-full-wv") ||
             Hy4FileExists("/tmp/hy4-no-peer-first-out") ||
             Hy4FileExists("/tmp/hy4-sp2-wo-2slice")) &&
            sp2_full_wv && up16_enabled_ && T >= 256u && T0 >= 256u &&
            (layer_v_dim % 256u) == 0u && (hidden % 256u) == 0u &&
            l.attn_gate.type == GgmlType::kQ8_0 &&
            l.wo.type == GgmlType::kQ8_0 &&
            !Hy4FileExists("/tmp/hy4-no-fused-attn-gate") &&
            !Hy4FileExists("/tmp/hy4-no-wv-f16") && sp2_f16_rs && attn_ar_f16 &&
            hy4_apply_wv_f16_in_half(b_attn_heads_, l.wv_b.data, T, l.heads,
                                     config_.kv_lora_rank, v_head, b_attn_proj_,
                                     nullptr) != 0;
        if (did_full_wv_gate) {
          auto* npu_peer_job =
              npu_chunk_.FindJob(il, peer_norm_f16, peer_rows);
          auto* npu_own_job = npu_chunk_.FindJob(il, own_norm_f16, own_rows);
          if (npu_peer_job == nullptr && npu_own_job == nullptr) {
            gufo::hip::LaunchBatchedQuantGEMMAttnGateFp16InHalf(
                l.attn_gate.type, l.attn_gate.data, b_norm_f16_, b_attn_proj_,
                b_attn_gate_, T, layer_v_dim, hidden, nullptr);
          } else {
            const auto run_half_gate = [&](Hy4NpuOffload::PendingJob* job,
                                           std::uint32_t row0,
                                           std::uint32_t rows) {
              const __half* x_ptr = static_cast<const __half*>(b_norm_f16_) +
                                    static_cast<std::size_t>(row0) * hidden;
              const __half* proj_ptr =
                  reinterpret_cast<const __half*>(b_attn_proj_) +
                  static_cast<std::size_t>(row0) * layer_v_dim;
              __half* gate_ptr = reinterpret_cast<__half*>(b_attn_gate_) +
                                 static_cast<std::size_t>(row0) * layer_v_dim;
              std::uint32_t done_rows = 0u;
              if (job != nullptr) {
                (void)npu_chunk_.offload->FinishAttnGate(
                    job, proj_ptr, /*proj_is_half=*/true, gate_ptr, &done_rows,
                    nullptr);
              }
              if (done_rows < rows) {
                gufo::hip::LaunchBatchedQuantGEMMAttnGateFp16InHalf(
                    l.attn_gate.type, l.attn_gate.data,
                    x_ptr + static_cast<std::size_t>(done_rows) * hidden,
                    proj_ptr +
                        static_cast<std::size_t>(done_rows) * layer_v_dim,
                    gate_ptr +
                        static_cast<std::size_t>(done_rows) * layer_v_dim,
                    rows - done_rows, layer_v_dim, hidden, nullptr);
              }
            };
            run_half_gate(npu_peer_job, peer_row0, peer_rows);
            run_half_gate(npu_own_job, own_row0, own_rows);
          }
          const __half* gate_all_f16 =
              reinterpret_cast<const __half*>(b_attn_gate_);
          const std::uint32_t w0 =
              (Hy4FileExists("/tmp/hy4-sp2-wo-2slice") && T0 >= 512u)
                  ? (((T0 / 2u) + 127u) & ~127u)
                  : T0;
          if (w0 > 0u && w0 < T0) {
            const std::uint32_t w1 = T0 - w0;
            const std::uint32_t p_s0 = std::min(w0, peer_rows);
            const std::uint32_t p_s1 =
                peer_rows > w0 ? (peer_rows - w0) : 0u;
            const std::uint32_t o_s0 = std::min(w0, own_rows);
            const std::uint32_t o_s1 =
                own_rows > w0 ? (own_rows - w0) : 0u;

            if (p_s0 > 0u) {
              gufo::hip::LaunchBatchedQuantGEMMFp16(
                  l.wo.type, l.wo.data,
                  gate_all_f16 + static_cast<std::size_t>(peer_row0) * layer_v_dim,
                  b_attn_out_ + peer_h_off, p_s0, hidden, layer_v_dim, nullptr);
            }
            Communicator::QueuedPartial q_attn0{};
            std::array<hipEvent_t, 4> prof_attn0{};
            prof_attn0.fill(nullptr);
            sp2_start_f16(b_attn_out_ + peer_h_off, p_s0 * hidden, w0 * hidden,
                          &q_attn0, prof_attn0.data());

            if (p_s1 > 0u) {
              gufo::hip::LaunchBatchedQuantGEMMFp16(
                  l.wo.type, l.wo.data,
                  gate_all_f16 +
                      static_cast<std::size_t>(peer_row0 + w0) * layer_v_dim,
                  b_attn_out_ +
                      static_cast<std::size_t>(peer_row0 + w0) * hidden,
                  p_s1, hidden, layer_v_dim, nullptr);
            }
            if (o_s0 > 0u) {
              gufo::hip::LaunchBatchedQuantGEMMFp16(
                  l.wo.type, l.wo.data,
                  gate_all_f16 + static_cast<std::size_t>(own_row0) * layer_v_dim,
                  b_attn_out_ + own_h_off, o_s0, hidden, layer_v_dim, nullptr);
            }

            sp2_wait(q_attn0, prof_attn0.data());
            if (o_s0 > 0u) {
              CheckKernel(hy4_sp2_finish_rs(b_attn_out_ + own_h_off,
                                            q_attn0.peer, o_s0 * hidden, 1),
                          "sp2 attn rs0");
            }
            sp2_close_prof(prof_attn0.data(), kArAttnOut, w0 * hidden);

            Communicator::QueuedPartial q_attn1{};
            std::array<hipEvent_t, 4> prof_attn1{};
            prof_attn1.fill(nullptr);
            sp2_start_f16(
                b_attn_out_ + static_cast<std::size_t>(peer_row0 + w0) * hidden,
                p_s1 * hidden, w1 * hidden, &q_attn1, prof_attn1.data());

            if (o_s1 > 0u) {
              gufo::hip::LaunchBatchedQuantGEMMFp16(
                  l.wo.type, l.wo.data,
                  gate_all_f16 +
                      static_cast<std::size_t>(own_row0 + w0) * layer_v_dim,
                  b_attn_out_ +
                      static_cast<std::size_t>(own_row0 + w0) * hidden,
                  o_s1, hidden, layer_v_dim, nullptr);
            }

            sp2_wait(q_attn1, prof_attn1.data());
            if (o_s1 > 0u) {
              CheckKernel(
                  hy4_sp2_finish_rs(
                      b_attn_out_ +
                          static_cast<std::size_t>(own_row0 + w0) * hidden,
                      q_attn1.peer, o_s1 * hidden, 1),
                  "sp2 attn rs1");
            }
            sp2_close_prof(prof_attn1.data(), kArAttnOut, w1 * hidden);

            CheckKernel(
                hy4_hc_step_fused_f16(
                    b_hc_state_ + own_hc_off, b_attn_out_ + own_h_off, nullptr,
                    0, l.attn_post_norm.as<float>(), b_hc_post_ + own_pre_off,
                    l.hc_ffn_fn.as<float>(), l.hc_ffn_scale.as<float>(),
                    l.hc_ffn_base.as<float>(), l.ffn_norm.as<float>(),
                    b_hc_state_ + own_hc_off, nullptr, b_hc_post_ + own_pre_off,
                    /*out_norm_f32=*/nullptr, own_norm_f16, hc, hidden,
                    own_rows, config_.rms_eps, config_.hc_magnitude,
                    config_.hc_eps),
                "sp2 hc post attn fused 2slice");
          } else {
            gufo::hip::LaunchBatchedQuantGEMMFp16(
                l.wo.type, l.wo.data,
                gate_all_f16 + static_cast<std::size_t>(peer_row0) * layer_v_dim,
                b_attn_out_ + peer_h_off, peer_rows, hidden, layer_v_dim,
                nullptr);
            Communicator::QueuedPartial q_attn{};
            std::array<hipEvent_t, 4> prof_attn{};
            prof_attn.fill(nullptr);
            sp2_start_f16(b_attn_out_ + peer_h_off, peer_rows * hidden,
                          T0 * hidden, &q_attn, prof_attn.data());
            gufo::hip::LaunchBatchedQuantGEMMFp16(
                l.wo.type, l.wo.data,
                gate_all_f16 + static_cast<std::size_t>(own_row0) * layer_v_dim,
                b_attn_out_ + own_h_off, own_rows, hidden, layer_v_dim,
                nullptr);
            sp2_wait(q_attn, prof_attn.data());
            CheckKernel(
                hy4_hc_step_fused_f16(
                    b_hc_state_ + own_hc_off, b_attn_out_ + own_h_off,
                    q_attn.peer, 1, l.attn_post_norm.as<float>(),
                    b_hc_post_ + own_pre_off, l.hc_ffn_fn.as<float>(),
                    l.hc_ffn_scale.as<float>(), l.hc_ffn_base.as<float>(),
                    l.ffn_norm.as<float>(), b_hc_state_ + own_hc_off, nullptr,
                    b_hc_post_ + own_pre_off, /*out_norm_f32=*/nullptr,
                    own_norm_f16, hc, hidden, own_rows, config_.rms_eps,
                    config_.hc_magnitude, config_.hc_eps),
                "sp2 hc post attn fused 1slice");
            sp2_close_prof(prof_attn.data(), kArAttnOut, T0 * hidden);
          }
        } else {
          const std::size_t own_v_off =
              static_cast<std::size_t>(own_row0) * layer_v_dim;
          const std::size_t peer_v_off =
              static_cast<std::size_t>(peer_row0) * layer_v_dim;
          const std::size_t own_heads_off =
              static_cast<std::size_t>(own_row0) * l.heads *
              config_.kv_lora_rank;
          const std::size_t peer_heads_off =
              static_cast<std::size_t>(peer_row0) * l.heads *
              config_.kv_lora_rank;

          const std::uint32_t mla_w0 = ((T0 / 2u) + 127u) & ~127u;
          const bool mla_2slice =
              !NoStep12() && !Hy4FileExists("/tmp/hy4-no-step12-mla2s") &&
              !l.is_swa && T0 >= 1536u && mla_w0 > 0u && mla_w0 < T0 &&
              peer_rows >= 128u && own_rows >= 128u && sp2_f16_rs &&
              attn_ar_f16 && up16_enabled_ && (layer_v_dim % 256u) == 0u &&
              (hidden % 256u) == 0u && l.attn_gate.type == GgmlType::kQ8_0 &&
              l.wo.type == GgmlType::kQ8_0 &&
              !Hy4FileExists("/tmp/hy4-no-fused-attn-gate");
          if (mla_2slice) {
            const std::uint32_t mla_w1 = T0 - mla_w0;
            const std::uint32_t p_s0 = std::min(mla_w0, peer_rows);
            const std::uint32_t p_s1 =
                peer_rows > mla_w0 ? (peer_rows - mla_w0) : 0u;
            const std::uint32_t o_s0 = std::min(mla_w0, own_rows);
            const std::uint32_t o_s1 =
                own_rows > mla_w0 ? (own_rows - mla_w0) : 0u;

            (void)ProjectAttnGateOnly(l, peer_rows, peer_v_off, peer_heads_off,
                                      hidden, layer_v_dim, v_head,
                                      peer_norm_f16, /*allow_wv_f16=*/true,
                                      /*heads_is_half=*/true);
            const __half* peer_gate_f16 =
                reinterpret_cast<const __half*>(b_attn_gate_ + peer_v_off);
            const __half* own_gate_f16 =
                reinterpret_cast<const __half*>(b_attn_gate_ + own_v_off);
            if (p_s0 > 0u) {
              RunAttnWoRows(l, p_s0, peer_gate_f16, b_attn_out_ + peer_h_off,
                            layer_v_dim, hidden, 1);
            }

            Communicator::QueuedPartial q_attn0{};
            std::array<hipEvent_t, 4> prof_attn0{};
            prof_attn0.fill(nullptr);
            sp2_start_f16(b_attn_out_ + peer_h_off, p_s0 * hidden,
                          mla_w0 * hidden, &q_attn0, prof_attn0.data());

            if (p_s1 > 0u) {
              RunAttnWoRows(
                  l, p_s1,
                  peer_gate_f16 +
                      static_cast<std::size_t>(mla_w0) * layer_v_dim,
                  b_attn_out_ +
                      static_cast<std::size_t>(peer_row0 + mla_w0) * hidden,
                  layer_v_dim, hidden, -1);
            }
            (void)ProjectAttnGateOnly(l, own_rows, own_v_off, own_heads_off,
                                      hidden, layer_v_dim, v_head, own_norm_f16,
                                      /*allow_wv_f16=*/true,
                                      /*heads_is_half=*/true);
            if (o_s0 > 0u) {
              RunAttnWoRows(l, o_s0, own_gate_f16, b_attn_out_ + own_h_off,
                            layer_v_dim, hidden, -1);
            }

            sp2_wait(q_attn0, prof_attn0.data());
            if (o_s0 > 0u) {
              CheckKernel(
                  hy4_hc_step_fused_f16(
                      b_hc_state_ + own_hc_off, b_attn_out_ + own_h_off,
                      q_attn0.peer, 1, l.attn_post_norm.as<float>(),
                      b_hc_post_ + own_pre_off, l.hc_ffn_fn.as<float>(),
                      l.hc_ffn_scale.as<float>(), l.hc_ffn_base.as<float>(),
                      l.ffn_norm.as<float>(), b_hc_state_ + own_hc_off, nullptr,
                      b_hc_post_ + own_pre_off, /*out_norm_f32=*/nullptr,
                      own_norm_f16, hc, hidden, o_s0, config_.rms_eps,
                      config_.hc_magnitude, config_.hc_eps),
                  "sp2 hc post attn fused mla s0");
            }
            sp2_close_prof(prof_attn0.data(), kArAttnOut, mla_w0 * hidden);

            Communicator::QueuedPartial q_attn1{};
            std::array<hipEvent_t, 4> prof_attn1{};
            prof_attn1.fill(nullptr);
            sp2_start_f16(
                b_attn_out_ +
                    static_cast<std::size_t>(peer_row0 + mla_w0) * hidden,
                p_s1 * hidden, mla_w1 * hidden, &q_attn1, prof_attn1.data());

            if (o_s1 > 0u) {
              RunAttnWoRows(
                  l, o_s1,
                  own_gate_f16 + static_cast<std::size_t>(mla_w0) * layer_v_dim,
                  b_attn_out_ +
                      static_cast<std::size_t>(own_row0 + mla_w0) * hidden,
                  layer_v_dim, hidden, 0);
            }
            if (!l.dense_ffn && o_s0 > 0u) {
              run_moe_prep_slice(0u, o_s0);
              partial_moe_prep = o_s0;
            }

            sp2_wait(q_attn1, prof_attn1.data());
            if (o_s1 > 0u) {
              const std::size_t s_hc =
                  own_hc_off + static_cast<std::size_t>(o_s0) * hc * hidden;
              const std::size_t s_h =
                  own_h_off + static_cast<std::size_t>(o_s0) * hidden;
              const std::size_t s_pre =
                  own_pre_off + static_cast<std::size_t>(o_s0) * hc;
              CheckKernel(
                  hy4_hc_step_fused_f16(
                      b_hc_state_ + s_hc, b_attn_out_ + s_h, q_attn1.peer, 1,
                      l.attn_post_norm.as<float>(), b_hc_post_ + s_pre,
                      l.hc_ffn_fn.as<float>(), l.hc_ffn_scale.as<float>(),
                      l.hc_ffn_base.as<float>(), l.ffn_norm.as<float>(),
                      b_hc_state_ + s_hc, nullptr, b_hc_post_ + s_pre,
                      /*out_norm_f32=*/nullptr,
                      own_norm_f16 + static_cast<std::size_t>(o_s0) * hidden,
                      hc, hidden, o_s1, config_.rms_eps, config_.hc_magnitude,
                      config_.hc_eps),
                  "sp2 hc post attn fused mla s1");
            }
            sp2_close_prof(prof_attn1.data(), kArAttnOut, mla_w1 * hidden);
          } else {
            ProjectAttnOutRows(l, peer_rows, peer_h_off, peer_v_off,
                               peer_heads_off, hidden, layer_v_dim, v_head,
                               nullptr, nullptr, peer_norm_f16,
                               /*allow_wv_f16=*/true, /*heads_is_half=*/true,
                               /*npu_wo_slot=*/1);

            Communicator::QueuedPartial q_attn{};
            std::array<hipEvent_t, 4> prof_attn{};
            prof_attn.fill(nullptr);
            int attn_peer_mode = 2;
            if (sp2_f16_rs && attn_ar_f16) {
              sp2_start_f16(b_attn_out_ + peer_h_off, peer_rows * hidden,
                            T0 * hidden, &q_attn, prof_attn.data());
              attn_peer_mode = 1;
            } else {
              sp2_start_bytes(
                  b_attn_out_ + peer_h_off,
                  static_cast<std::size_t>(peer_rows) * hidden * sizeof(float),
                  static_cast<std::size_t>(T0) * hidden * sizeof(float), &q_attn,
                  prof_attn.data());
              attn_peer_mode = attn_ar_f16 ? (rank_ == 0u ? 4 : 3) : 2;
            }

            ProjectAttnOutRows(l, own_rows, own_h_off, own_v_off, own_heads_off,
                               hidden, layer_v_dim, v_head, nullptr, nullptr,
                               own_norm_f16, /*allow_wv_f16=*/true,
                               /*heads_is_half=*/true, /*npu_wo_slot=*/0);

            sp2_wait(q_attn, prof_attn.data());
            CheckKernel(
                hy4_hc_step_fused_f16(
                    b_hc_state_ + own_hc_off, b_attn_out_ + own_h_off,
                    q_attn.peer, attn_peer_mode, l.attn_post_norm.as<float>(),
                    b_hc_post_ + own_pre_off, l.hc_ffn_fn.as<float>(),
                    l.hc_ffn_scale.as<float>(), l.hc_ffn_base.as<float>(),
                    l.ffn_norm.as<float>(), b_hc_state_ + own_hc_off, nullptr,
                    b_hc_post_ + own_pre_off, /*out_norm_f32=*/nullptr,
                    own_norm_f16, hc, hidden, own_rows, config_.rms_eps,
                    config_.hc_magnitude, config_.hc_eps),
                "sp2 hc post attn fused");
            sp2_close_prof(prof_attn.data(), kArAttnOut, T0 * hidden);
          }
        }

        if (prefill_timing) {
          Check(hipDeviceSynchronize(), "sp2 attn sync");
          Check(hipEventRecord(pf_ev[4]), "sp2 pf ev 4");
          pf_attn_ms += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - pf_attn0)
                            .count();
        }

        // Step 8: Sequence-parallel Dense FFN / MoE Router + Shared + RoutedUp
        // with full-T TP2 64-slot Coalesced Experts + Async Cross-Layer Engram!
        const auto pf_ffn0 = std::chrono::steady_clock::now();
        if (prefill_timing) {
          Check(hipEventRecord(pf_ev[5]), "sp2 pf ev 5");
        }
        float* ffn_post_src = b_ffn_out_ + own_h_off;
        const bool next_has_engram =
            (il + 1u < run_layers_) && layers_[il + 1u].engram_index >= 0 &&
            std::getenv("HY4_NO_ENGRAM") == nullptr;
        std::uint32_t partial_post_ffn_hc = 0u;
        const auto run_post_ffn_hc = [&](const float* post_base,
                                         std::uint32_t sub_off,
                                         std::uint32_t sub_rows) {
          if (sub_rows == 0u) return;
          const std::size_t s_hc =
              own_hc_off + static_cast<std::size_t>(sub_off) * hc * hidden;
          const std::size_t s_pre =
              own_pre_off + static_cast<std::size_t>(sub_off) * hc;
          const std::size_t s_h = static_cast<std::size_t>(sub_off) * hidden;
          if (il + 1u < run_layers_ && !next_has_engram) {
            const DeviceLayer& nl = layers_[il + 1u];
            const bool nl_has_idx =
                nl.owns_indexer && std::getenv("HY4_NO_INDEXER") == nullptr;
            CheckKernel(
                hy4_hc_step_fused_f16(
                    b_hc_state_ + s_hc, post_base + s_h, nullptr, 0,
                    l.ffn_post_norm.as<float>(), b_hc_post_ + s_pre,
                    nl.hc_attn_fn.as<float>(), nl.hc_attn_scale.as<float>(),
                    nl.hc_attn_base.as<float>(), nl.attn_norm.as<float>(),
                    b_hc_state_ + s_hc, nullptr, b_hc_post_ + s_pre,
                    nl_has_idx ? (b_norm_ + own_h_off + s_h) : nullptr,
                    own_norm_f16 + s_h, hc, hidden, sub_rows, config_.rms_eps,
                    config_.hc_magnitude, config_.hc_eps),
                "sp2 hc post ffn + next attn fused");
          } else {
            CheckKernel(
                hy4_hc_step_fused_f16(
                    b_hc_state_ + s_hc, post_base + s_h, nullptr, 0,
                    l.ffn_post_norm.as<float>(), b_hc_post_ + s_pre, nullptr,
                    nullptr, nullptr, nullptr, b_hc_state_ + s_hc, nullptr,
                    nullptr, nullptr, nullptr, hc, hidden, sub_rows,
                    config_.rms_eps, config_.hc_magnitude, config_.hc_eps),
                "sp2 hc post ffn fused");
          }
        };

        if (l.dense_ffn) {
          const auto run_dense_bg_eng_step = [&](std::uint32_t slice_cap,
                                                 auto&& compute_fn) {
            const bool step_bg = sp2_eng.active && sp2_eng.off < T0;
            std::uint32_t bg_off = 0u, bg_w = 0u, bg_own = 0u, bg_peer = 0u;
            int bg_mode = 2;
            Communicator::QueuedPartial q_bg_eng{};
            std::array<hipEvent_t, 4> prof_bg_eng{};
            prof_bg_eng.fill(nullptr);
            if (step_bg) {
              bg_off = sp2_eng.off;
              bg_w = std::min(slice_cap, T0 - bg_off);
              sp2_eng.off += bg_w;
              bg_own =
                  bg_off < own_rows ? std::min(bg_w, own_rows - bg_off) : 0u;
              bg_peer =
                  bg_off < peer_rows ? std::min(bg_w, peer_rows - bg_off) : 0u;
              const bool eng_f16 = UseArF16(
                  kArEngram,
                  static_cast<std::uint32_t>(std::min<std::size_t>(
                      static_cast<std::size_t>(bg_w) * eng_out_w,
                      std::size_t(1) << 20)));
              const DeviceLayer& tl = layers_[sp2_eng.target_il];
              if (bg_peer > 0u) {
                DenseMatmulN(
                    tl.engram_kv,
                    b_engram_rows_ +
                        static_cast<std::size_t>(peer_row0 + bg_off) * eng_in_w,
                    b_engram_kv_ +
                        static_cast<std::size_t>(peer_row0 + bg_off) *
                            eng_out_w,
                    eng_out_w, bg_peer, eng_in_w);
              }
              float* peer_src =
                  b_engram_kv_ +
                  static_cast<std::size_t>(peer_row0 + bg_off) * eng_out_w;
              if (sp2_f16_rs && eng_f16) {
                sp2_start_f16(peer_src, bg_peer * eng_out_w, bg_w * eng_out_w,
                              &q_bg_eng, prof_bg_eng.data());
                bg_mode = 1;
              } else {
                sp2_start_bytes(
                    peer_src,
                    static_cast<std::size_t>(bg_peer) * eng_out_w *
                        sizeof(float),
                    static_cast<std::size_t>(bg_w) * eng_out_w * sizeof(float),
                    &q_bg_eng, prof_bg_eng.data());
                bg_mode = eng_f16 ? (rank_ == 0u ? 4 : 3) : 2;
              }
            }
            compute_fn();
            if (step_bg) {
              const DeviceLayer& tl = layers_[sp2_eng.target_il];
              if (bg_own > 0u) {
                DenseMatmulN(
                    tl.engram_kv,
                    b_engram_rows_ +
                        static_cast<std::size_t>(own_row0 + bg_off) * eng_in_w,
                    b_engram_kv_ +
                        static_cast<std::size_t>(own_row0 + bg_off) * eng_out_w,
                    eng_out_w, bg_own, eng_in_w);
              }
              sp2_wait(q_bg_eng, prof_bg_eng.data());
              if (bg_own > 0u) {
                CheckKernel(
                    hy4_sp2_finish_rs(
                        b_engram_kv_ +
                            static_cast<std::size_t>(own_row0 + bg_off) *
                                eng_out_w,
                        q_bg_eng.peer, bg_own * eng_out_w, bg_mode),
                    "sp2 bg dense engram rs");
              }
              sp2_close_prof(prof_bg_eng.data(), kArEngram, bg_w * eng_out_w);
            }
          };

          float* d_mid =
              b_dense_mid_ +
              static_cast<std::size_t>(own_row0) * config_.dense_ff;
          bool did_dual_dense = false;
          const bool dense_eng_in_rs =
              sp2_eng_in_mode && sp2_eng.active &&
              sp2_eng.phase == Sp2EngState::Phase::kNeedInputRs;
          Communicator::QueuedPartial q_dense_eng_in{};
          std::array<hipEvent_t, 4> prof_dense_eng_in{};
          prof_dense_eng_in.fill(nullptr);
          int dense_eng_in_mode = 2;
          if (dense_eng_in_rs) {
            sp2_eng_in_start_rs(&q_dense_eng_in, prof_dense_eng_in.data(),
                                &dense_eng_in_mode);
          }
          const auto run_dense_gate_up = [&]() {
            if (!Hy4FileExists("/tmp/hy4-no-dual-swiglu") &&
                gufo::hip::TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
                    l.dense_gate.type, l.dense_up.type, l.dense_gate.data,
                    l.dense_up.data, own_norm_f16, d_mid, own_rows,
                    config_.dense_ff, hidden, nullptr)) {
              did_dual_dense = true;
            } else {
              DenseMatmulN(l.dense_gate, nullptr, b_dense_gate_,
                           config_.dense_ff, own_rows, hidden, nullptr,
                           own_norm_f16);
              DenseMatmulN(l.dense_up, nullptr, b_dense_up_, config_.dense_ff,
                           own_rows, hidden, nullptr, own_norm_f16);
              CheckKernel(
                  hy4_swiglu_clamp(b_dense_gate_, b_dense_up_, d_mid,
                                   own_rows * config_.dense_ff,
                                   std::numeric_limits<float>::infinity()),
                  "sp2 dense swiglu");
            }
          };
          if (sp2_eng_in_mode) {
            run_dense_gate_up();
            if (dense_eng_in_rs) {
              sp2_eng_in_finish_rs(q_dense_eng_in, prof_dense_eng_in.data(),
                                   dense_eng_in_mode);
              sp2_eng_in_enqueue_npu();
            }
          } else {
            run_dense_bg_eng_step(eng_dense_slice, run_dense_gate_up);
          }
          const auto run_dense_down = [&]() {
            if (did_dual_dense) {
              gufo::hip::LaunchBatchedQuantGEMMFp16(
                  l.dense_down.type, l.dense_down.data, d_mid, ffn_post_src,
                  own_rows, hidden, config_.dense_ff, nullptr);
            } else {
              DenseMatmulN(l.dense_down, d_mid, ffn_post_src, hidden, own_rows,
                           config_.dense_ff);
            }
          };
          if (!sp2_eng_in_mode && sp2_eng_f16_wide && sp2_eng.active &&
              sp2_eng.off < T0) {
            run_dense_bg_eng_step(eng_dense_slice, run_dense_down);
          } else {
            run_dense_down();
          }
        } else {
          if (sp2_eng_in_mode && sp2_eng.active &&
              sp2_eng.phase == Sp2EngState::Phase::kNeedKvGemm) {
            sp2_eng_in_enqueue_npu();
          }
          std::int32_t* own_sel =
              b_selected_ + static_cast<std::size_t>(own_row0) * used;
          float* own_rw =
              b_router_weights_ + static_cast<std::size_t>(own_row0) * used;
          __half* own_xh =
              moe_x_half_ + static_cast<std::size_t>(own_row0) * latent;

          if (partial_moe_prep < own_rows) {
            run_moe_prep_slice(partial_moe_prep, own_rows - partial_moe_prep);
          }
          CheckKernel(hy4_sp2_pack_moe(own_xh, own_sel, own_rw, sp2_pack_buf_,
                                       own_rows, T0, latent, used),
                      "sp2 pack moe");

          // ---- Step 30 Track 3 (arena 2): shared expert on XDNA2 -----------
          // The dense shared expert (~1.6 ms of GEMM + SwiGLU) is the only
          // dense FFN work in this layer besides the 512-expert MoE, so it
          // moves to NPU slot 0: gate/up is enqueued BEFORE the MoE input
          // exchange, finished in the shadow of the MoE gate+up launch,
          // `down_shexp` runs while the MoE down launches, and its result
          // lands in `sh_out` just before routed_up adds into it. Slot 0 is
          // free here (the layer's attn_gate job was finished in the attention
          // stage), and an engram-input layer skips the whole overlap because
          // `sp2_eng_in_mode` owns both NPU slots from the MoE phase on.
          __half* sh_mid_f16 = nullptr;
          Hy4NpuOffload::PendingJob shexp_gu_job{};
          Hy4NpuOffload::PendingJob shexp_dn_job{};
          bool shexp_down_needed = false;
          const bool shexp_npu_ok =
              npu_chunk_.policy.shexp_enabled && b_shared_mid_f16_ != nullptr &&
              sp2_eng.npu_slots_used == 0u &&
              own_rows >= npu_chunk_.policy.min_op_rows &&
              !(sp2_eng_in_mode && sp2_eng.active &&
                sp2_eng.phase != Sp2EngState::Phase::kReady);
          if (shexp_npu_ok) {
            sh_mid_f16 =
                b_shared_mid_f16_ +
                static_cast<std::size_t>(own_row0) * config_.expert_ff;
            shexp_gu_job = npu_chunk_.EnqueueDirect(
                Hy4NpuOp::kShexpGateUp, il, /*slot=*/0, /*is_peer=*/false,
                own_norm_f16, own_rows);
          }
          Communicator::QueuedPartial q_moe_in{};
          std::array<hipEvent_t, 4> prof_moe_in{};
          prof_moe_in.fill(nullptr);
          sp2_start_bytes(sp2_pack_buf_, moe_pack_bytes, moe_pack_bytes,
                          &q_moe_in, prof_moe_in.data());

          // Overlap BOTH gate_shexp + up_shexp AND down_shexp (~1.6 ms total)
          // under q_moe_in (~2.2 ms RDMA), freeing q_lat to overlap wsum +
          // bg_engram + 2-slice routed_up!
          float* sh_mid =
              b_shared_mid_ +
              static_cast<std::size_t>(own_row0) * config_.expert_ff;
          float* sh_out = b_shared_out_ + own_h_off;
          // Dense shared-expert SwiGLU on the GPU for rows [r0, r0 + rcnt),
          // emitting FP16 directly into `sh_mid_f16 + r0 * expert_ff` so NPU
          // and GPU tail rows share one FP16 layout.
          const auto run_shexp_gpu = [&](std::uint32_t r0,
                                        std::uint32_t rcnt) {
            if (rcnt == 0u || sh_mid_f16 == nullptr) return;
            const void* norm_f16_r = static_cast<const __half*>(own_norm_f16) +
                                     static_cast<std::size_t>(r0) * hidden;
            __half* mid_f16_r =
                sh_mid_f16 + static_cast<std::size_t>(r0) * config_.expert_ff;
            if (!Hy4FileExists("/tmp/hy4-no-dual-swiglu") &&
                gufo::hip::TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
                    l.gate_shexp.type, l.up_shexp.type, l.gate_shexp.data,
                    l.up_shexp.data, norm_f16_r, mid_f16_r, rcnt,
                    config_.expert_ff, hidden, nullptr)) {
              return;
            }
            float* gate_r =
                b_shared_gate_ +
                static_cast<std::size_t>(r0) * config_.expert_ff;
            float* up_r = b_shared_up_ +
                          static_cast<std::size_t>(r0) * config_.expert_ff;
            float* mid_r = b_shared_mid_ +
                           static_cast<std::size_t>(r0) * config_.expert_ff;
            DenseMatmulN(l.gate_shexp, nullptr, gate_r, config_.expert_ff, rcnt,
                         hidden, nullptr, norm_f16_r);
            DenseMatmulN(l.up_shexp, nullptr, up_r, config_.expert_ff, rcnt,
                         hidden, nullptr, norm_f16_r);
            CheckKernel(hy4_swiglu_clamp(
                            gate_r, up_r, mid_r, rcnt * config_.expert_ff,
                            std::numeric_limits<float>::infinity()),
                        "sp2 shared swiglu");
            gufo::hip::LaunchFloatToFp16(
                mid_r, mid_f16_r,
                static_cast<std::size_t>(rcnt) * config_.expert_ff, nullptr);
          };
          // Dense shared-expert down projection on the GPU for rows
          // [r0, r0 + rcnt) from the FP16 mid (overwrites `sh_out`).
          const auto run_shexp_down_gpu = [&](std::uint32_t r0,
                                             std::uint32_t rcnt) {
            if (rcnt == 0u || sh_mid_f16 == nullptr) return;
            gufo::hip::LaunchBatchedQuantGEMMFp16(
                l.down_shexp.type, l.down_shexp.data,
                sh_mid_f16 + static_cast<std::size_t>(r0) * config_.expert_ff,
                sh_out + static_cast<std::size_t>(r0) * hidden, rcnt, hidden,
                config_.expert_ff, nullptr);
          };
          // Collect the XDNA2 `down_shexp` job into `sh_out` (overwriting, like
          // the GPU kernel it replaces) and finish any tail rows (or the full
          // projection if `shexp_dn_job` failed to enqueue) on the GPU.
          const auto finish_shexp_down = [&]() {
            if (!shexp_down_needed) return;
            shexp_down_needed = false;
            std::uint32_t dn_done = 0u;
            if (shexp_dn_job.active) {
              (void)npu_chunk_.offload->FinishLinear(&shexp_dn_job, nullptr,
                                                     sh_out, &dn_done, nullptr);
            }
            if (dn_done > own_rows) dn_done = own_rows;
            if (dn_done < own_rows) {
              run_shexp_down_gpu(dn_done, own_rows - dn_done);
            }
          };
          // Step 30 Track 3 (arena 2): routed_up for one contiguous row block,
          // split between XDNA2 slot 0 (`npu_rows`, 512-row bands) and the GPU
          // tail. Both halves accumulate into `out`, exactly like the residual
          // GEMM it replaces, so the result is the same sum in the same places.
          const auto run_routed_up = [&](const void* x_f16, float* out,
                                        std::uint32_t rows) {
            if (rows == 0u) return;
            Hy4NpuOffload::PendingJob ru_job{};
            if (npu_chunk_.policy.routed_up_enabled && x_f16 != nullptr &&
                sp2_eng.npu_slots_used == 0u) {
              ru_job = npu_chunk_.EnqueueDirect(Hy4NpuOp::kRoutedUp, il,
                                                /*slot=*/0, /*is_peer=*/false,
                                                x_f16, rows);
            }
            if (!ru_job.active) {
              gufo::hip::LaunchBatchedQuantGEMMResidualFp16(
                  l.routed_up.type, l.routed_up.data, x_f16, out, rows, hidden,
                  latent, nullptr);
              return;
            }
            if (ru_job.npu_rows < rows) {
              gufo::hip::LaunchBatchedQuantGEMMResidualFp16(
                  l.routed_up.type, l.routed_up.data,
                  static_cast<const __half*>(x_f16) +
                      static_cast<std::size_t>(ru_job.npu_rows) * latent,
                  out + static_cast<std::size_t>(ru_job.npu_rows) * hidden,
                  rows - ru_job.npu_rows, hidden, latent, nullptr);
            }
            std::uint32_t ru_done = 0u;
            (void)npu_chunk_.offload->FinishLinearAdd(&ru_job, out, &ru_done,
                                                      nullptr);
            if (ru_done > ru_job.npu_rows) ru_done = ru_job.npu_rows;
            if (ru_done < ru_job.npu_rows) {
              gufo::hip::LaunchBatchedQuantGEMMResidualFp16(
                  l.routed_up.type, l.routed_up.data,
                  static_cast<const __half*>(x_f16) +
                      static_cast<std::size_t>(ru_done) * latent,
                  out + static_cast<std::size_t>(ru_done) * hidden,
                  ru_job.npu_rows - ru_done, hidden, latent, nullptr);
            }
          };
          if (!shexp_gu_job.active) {
            const bool dual_shexp =
                !Hy4FileExists("/tmp/hy4-no-dual-swiglu") &&
                gufo::hip::TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
                    l.gate_shexp.type, l.up_shexp.type, l.gate_shexp.data,
                    l.up_shexp.data, own_norm_f16, sh_mid, own_rows,
                    config_.expert_ff, hidden, nullptr);
            if (!dual_shexp) {
              DenseMatmulN(l.gate_shexp, nullptr, b_shared_gate_,
                           config_.expert_ff, own_rows, hidden, nullptr,
                           own_norm_f16);
              DenseMatmulN(l.up_shexp, nullptr, b_shared_up_, config_.expert_ff,
                           own_rows, hidden, nullptr, own_norm_f16);
              CheckKernel(
                  hy4_swiglu_clamp(b_shared_gate_, b_shared_up_, sh_mid,
                                   own_rows * config_.expert_ff,
                                   std::numeric_limits<float>::infinity()),
                  "sp2 shared swiglu");
            }
            if (dual_shexp) {
              gufo::hip::LaunchBatchedQuantGEMMFp16(
                  l.down_shexp.type, l.down_shexp.data, sh_mid, sh_out,
                  own_rows, hidden, config_.expert_ff, nullptr);
            } else {
              DenseMatmulN(l.down_shexp, sh_mid, sh_out, hidden, own_rows,
                           config_.expert_ff);
            }
          }

          const bool do_bg_eng =
              !sp2_eng_in_mode && sp2_eng.active && sp2_eng.off < T0;
          const bool do_eng_in_rs =
              sp2_eng_in_mode && sp2_eng.active &&
              sp2_eng.phase == Sp2EngState::Phase::kNeedInputRs;
          std::uint32_t bg_off = 0u, bg_w = 0u, bg_own = 0u, bg_peer = 0u;
          bool bg_eng_f16 = false;
          int bg_mode = 2;
          Communicator::QueuedPartial q_bg_eng{};
          std::array<hipEvent_t, 4> prof_bg_eng{};
          prof_bg_eng.fill(nullptr);
          Communicator::QueuedPartial q_eng_in{};
          std::array<hipEvent_t, 4> prof_eng_in{};
          prof_eng_in.fill(nullptr);
          int eng_in_mode = 2;
          if (do_bg_eng) {
            bg_off = sp2_eng.off;
            bg_w = std::min(eng_moe_slice, T0 - bg_off);
            sp2_eng.off += bg_w;
            bg_own = bg_off < own_rows ? std::min(bg_w, own_rows - bg_off) : 0u;
            bg_peer =
                bg_off < peer_rows ? std::min(bg_w, peer_rows - bg_off) : 0u;
            bg_eng_f16 = UseArF16(
                kArEngram,
                static_cast<std::uint32_t>(std::min<std::size_t>(
                    static_cast<std::size_t>(bg_w) * eng_out_w,
                    std::size_t(1) << 20)));
            const DeviceLayer& tl = layers_[sp2_eng.target_il];
            if (bg_peer > 0u) {
              DenseMatmulN(
                  tl.engram_kv,
                  b_engram_rows_ +
                      static_cast<std::size_t>(peer_row0 + bg_off) * eng_in_w,
                  b_engram_kv_ +
                      static_cast<std::size_t>(peer_row0 + bg_off) * eng_out_w,
                  eng_out_w, bg_peer, eng_in_w);
            }
          }

          sp2_wait(q_moe_in, prof_moe_in.data());
          CheckKernel(
              hy4_sp2_unpack_moe(q_moe_in.peer, moe_x_half_, b_selected_,
                                 b_router_weights_, peer_row0, peer_rows, T0,
                                 latent, used),
              "sp2 unpack moe");
          sp2_close_prof(prof_moe_in.data(), kArLatent,
                         static_cast<std::uint32_t>(moe_pack_bytes / 4u));

          // Window B: Fly 1 Cross-Layer Engram RS slice under Full-T Coalesced
          // Experts (~16 ms pure GPU compute)!
          if (do_eng_in_rs) {
            sp2_eng_in_start_rs(&q_eng_in, prof_eng_in.data(), &eng_in_mode);
          } else if (do_bg_eng) {
            float* peer_src =
                b_engram_kv_ +
                static_cast<std::size_t>(peer_row0 + bg_off) * eng_out_w;
            if (sp2_f16_rs && bg_eng_f16) {
              sp2_start_f16(peer_src, bg_peer * eng_out_w, bg_w * eng_out_w,
                            &q_bg_eng, prof_bg_eng.data());
              bg_mode = 1;
            } else {
              sp2_start_bytes(
                  peer_src,
                  static_cast<std::size_t>(bg_peer) * eng_out_w * sizeof(float),
                  static_cast<std::size_t>(bg_w) * eng_out_w * sizeof(float),
                  &q_bg_eng, prof_bg_eng.data());
              bg_mode = bg_eng_f16 ? (rank_ == 0u ? 4 : 3) : 2;
            }
          }

          // Asymmetric Full-T TP2 coalesced experts: 160-slot 1024-thread for
          // Q4_K gate+up + 128-slot or 160-slot 2-WG (vgpr<=192) for Q6_K down!
          const std::size_t slots = static_cast<std::size_t>(T) * used;
          const std::uint32_t gpu_max_tiles_128 = static_cast<std::uint32_t>(
              std::min<std::size_t>(
                  slots, static_cast<std::size_t>(config_.num_experts) +
                             slots / 128u));
          const std::uint32_t gpu_max_tiles_160 = static_cast<std::uint32_t>(
              std::min<std::size_t>(
                  slots, static_cast<std::size_t>(config_.num_experts) +
                             slots / 160u));
          qrocm::ExpertCounts(b_selected_, moe_counts_, T, config_.num_experts,
                              used, nullptr);
          qrocm::RoutedCompact(b_selected_, moe_counts_, moe_pad_bounds_,
                               moe_cursors_, moe_rows_token_, moe_rows_slot_, T,
                               used, config_.num_experts, nullptr);
          const std::uint64_t expert_bytes_gu =
              static_cast<std::uint64_t>(latent / 256u) * 144u * local_ff;
          const std::uint64_t down_block_bytes =
              l.down_exps.type == GgmlType::kQ6_K ? 210u : 144u;
          const std::uint64_t expert_bytes_dn =
              static_cast<std::uint64_t>(local_ff / 256u) * down_block_bytes *
              latent;
          const float clamp =
              il < config_.swiglu_clamp_exp.size()
                  ? config_.swiglu_clamp_exp[il]
                  : 0.0F;
          const bool swap_gu160 =
              !Hy4FileExists("/tmp/hy4-no-moe-gu160-swap");
          const bool gu_wide160 = sp2_moe_wide1024 && swap_gu160;
          const bool dn_wide160 =
              sp2_moe_wide1024 &&
              (!swap_gu160 ||
               (!NoStep12() && !Hy4FileExists("/tmp/hy4-no-moe-dn160")));
          if (gu_wide160) {
            if (hy4_f16_routed_tiles_gpu_sized(moe_counts_, config_.num_experts,
                                               160u, moe_tiles_,
                                               gpu_max_tiles_160,
                                               nullptr) != 0 ||
                hy4_f16_routed_coalesced_wide1024(
                    static_cast<int>(l.gate_exps.type), l.gate_exps.data,
                    l.up_exps.data, expert_bytes_gu, moe_x_half_, used,
                    moe_rows_slot_, moe_pad_bounds_, moe_tiles_,
                    gpu_max_tiles_160, nullptr, clamp > 1e-6F ? clamp : 0.0F,
                    moe_up_half_, local_ff, latent, /*out_half=*/1,
                    nullptr) != 0) {
              throw std::runtime_error("sp2 routed f16 gu 160 failed");
            }
          } else {
            if (hy4_f16_routed_tiles_gpu_sized(moe_counts_, config_.num_experts,
                                               128u, moe_tiles_,
                                               gpu_max_tiles_128,
                                               nullptr) != 0 ||
                hy4_f16_routed_coalesced(
                    static_cast<int>(l.gate_exps.type), l.gate_exps.data,
                    l.up_exps.data, expert_bytes_gu, moe_x_half_, used,
                    moe_rows_slot_, moe_pad_bounds_, moe_tiles_,
                    gpu_max_tiles_128, nullptr, clamp > 1e-6F ? clamp : 0.0F,
                    moe_up_half_, local_ff, latent, /*out_half=*/1,
                    nullptr) != 0) {
              throw std::runtime_error("sp2 routed f16 gu coalesced failed");
            }
          }
          if (shexp_gu_job.active) {
            // Step 30 Track 3: the shared-expert gate/up had the whole MoE
            // gate+up (~10 ms) to run on XDNA2. Collect it now, fill any tail
            // rows the NPU did not take on the GPU, and start `down_shexp` so
            // it covers the MoE down.
            std::uint32_t gu_done = 0u;
            (void)npu_chunk_.offload->FinishShexpGateUp(
                &shexp_gu_job, sh_mid_f16, &gu_done, nullptr);
            if (gu_done > own_rows) gu_done = own_rows;
            if (gu_done < own_rows) {
              run_shexp_gpu(gu_done, own_rows - gu_done);
            }
            shexp_down_needed = true;
            shexp_dn_job = npu_chunk_.EnqueueDirect(
                Hy4NpuOp::kShexpDown, il, /*slot=*/0, /*is_peer=*/false,
                sh_mid_f16, own_rows);
          }
          if (dn_wide160) {
            if (!gu_wide160 &&
                hy4_f16_routed_tiles_gpu_sized(moe_counts_, config_.num_experts,
                                               160u, moe_tiles_,
                                               gpu_max_tiles_160,
                                               nullptr) != 0) {
              throw std::runtime_error("sp2 routed f16 dn 160 tiles failed");
            }
            if (hy4_f16_routed_coalesced_wide1024(
                    static_cast<int>(l.down_exps.type), l.down_exps.data,
                    nullptr, expert_bytes_dn, moe_up_half_, 1u, moe_rows_slot_,
                    moe_pad_bounds_, moe_tiles_, gpu_max_tiles_160, nullptr,
                    0.0F, b_expert_down_, latent, local_ff, /*out_half=*/1,
                    nullptr) != 0) {
              throw std::runtime_error("sp2 routed f16 dn 160 failed");
            }
          } else {
            if (gu_wide160 &&
                hy4_f16_routed_tiles_gpu_sized(moe_counts_, config_.num_experts,
                                               128u, moe_tiles_,
                                               gpu_max_tiles_128,
                                               nullptr) != 0) {
              throw std::runtime_error("sp2 routed f16 dn 128 tiles failed");
            }
            if (hy4_f16_routed_coalesced(
                    static_cast<int>(l.down_exps.type), l.down_exps.data,
                    nullptr, expert_bytes_dn, moe_up_half_, 1u, moe_rows_slot_,
                    moe_pad_bounds_, moe_tiles_, gpu_max_tiles_128, nullptr,
                    0.0F, b_expert_down_, latent, local_ff, /*out_half=*/1,
                    nullptr) != 0) {
              throw std::runtime_error("sp2 routed f16 dn 128 failed");
            }
          }

          if (do_eng_in_rs) {
            sp2_eng_in_finish_rs(q_eng_in, prof_eng_in.data(), eng_in_mode);
          }

          const auto run_wsum_slice = [&](std::uint32_t r0,
                                          std::uint32_t rcnt) {
            if (rcnt == 0u) return;
            CheckKernel(
                hy4_moe_weighted_sum_f16(
                    reinterpret_cast<const __half*>(b_expert_down_) +
                        static_cast<std::size_t>(r0) * used * latent,
                    b_router_weights_ + static_cast<std::size_t>(r0) * used,
                    b_moe_latent_ + static_cast<std::size_t>(r0) * latent, rcnt,
                    used, latent),
                "sp2 moe wsum f16 slice");
          };

          const std::uint32_t lat_h0 =
              (T0 >= 1536u && sp2_f16_rs && lat_ar_f16 &&
               !Hy4FileExists("/tmp/hy4-no-sp2-lat-2slice"))
                  ? (((T0 / 2u) + 255u) & ~255u)
                  : T0;
          if (lat_h0 > 0u && lat_h0 < T0) {
            const std::uint32_t lat_h1 = T0 - lat_h0;
            const std::uint32_t p_s0 = std::min(lat_h0, peer_rows);
            const std::uint32_t p_s1 =
                peer_rows > lat_h0 ? (peer_rows - lat_h0) : 0u;
            const std::uint32_t o_s0 = std::min(lat_h0, own_rows);
            const std::uint32_t o_s1 =
                own_rows > lat_h0 ? (own_rows - lat_h0) : 0u;

            // Ensure previous q_bg_eng wire transfer has landed before starting
            // q_lat0 so strictly at most 1 RDMA exchange is ever in flight!
            if (do_bg_eng) {
              sp2_wait(q_bg_eng, prof_bg_eng.data());
            }

            run_wsum_slice(peer_row0, p_s0);
            Communicator::QueuedPartial q_lat0{};
            std::array<hipEvent_t, 4> prof_lat0{};
            prof_lat0.fill(nullptr);
            sp2_start_f16(
                b_moe_latent_ + static_cast<std::size_t>(peer_row0) * latent,
                p_s0 * latent, lat_h0 * latent, &q_lat0, prof_lat0.data());

            // Overlap peer_h1 + own wsum + bg_own engram_kv under q_lat0!
            run_wsum_slice(peer_row0 + lat_h0, p_s1);
            run_wsum_slice(own_row0, own_rows);
            if (do_bg_eng) {
              const DeviceLayer& tl = layers_[sp2_eng.target_il];
              if (bg_own > 0u) {
                DenseMatmulN(
                    tl.engram_kv,
                    b_engram_rows_ +
                        static_cast<std::size_t>(own_row0 + bg_off) * eng_in_w,
                    b_engram_kv_ +
                        static_cast<std::size_t>(own_row0 + bg_off) * eng_out_w,
                    eng_out_w, bg_own, eng_in_w);
                CheckKernel(
                    hy4_sp2_finish_rs(
                        b_engram_kv_ +
                            static_cast<std::size_t>(own_row0 + bg_off) *
                                eng_out_w,
                        q_bg_eng.peer, bg_own * eng_out_w, bg_mode),
                    "sp2 bg moe engram rs 2s");
              }
              sp2_close_prof(prof_bg_eng.data(), kArEngram, bg_w * eng_out_w);
            }

            sp2_wait(q_lat0, prof_lat0.data());
            if (o_s0 > 0u) {
              CheckKernel(
                  hy4_sp2_finish_rs(
                      b_moe_latent_ +
                          static_cast<std::size_t>(own_row0) * latent,
                      q_lat0.peer, o_s0 * latent, 1, dense_x_f16_),
                  "sp2 latent rs0 f16");
            }
            sp2_close_prof(prof_lat0.data(), kArLatent, lat_h0 * latent);

            Communicator::QueuedPartial q_lat1{};
            std::array<hipEvent_t, 4> prof_lat1{};
            prof_lat1.fill(nullptr);
            sp2_start_f16(b_moe_latent_ +
                              static_cast<std::size_t>(peer_row0 + lat_h0) *
                                  latent,
                          p_s1 * latent, lat_h1 * latent, &q_lat1,
                          prof_lat1.data());

            // Overlap routed_up(o_s0) + hc_step_fused_f16(o_s0) (~1.75 ms total
            // compute) under q_lat1 (~1.45 ms RDMA wire)!
            finish_shexp_down();
            if (o_s0 > 0u) {
              run_routed_up(dense_x_f16_, sh_out, o_s0);
              if (!Hy4FileExists("/tmp/hy4-no-hc-lat-overlap")) {
                run_post_ffn_hc(sh_out, 0u, o_s0);
                partial_post_ffn_hc = o_s0;
              }
            }

            sp2_wait(q_lat1, prof_lat1.data());
            __half* dx_h1 =
                static_cast<__half*>(dense_x_f16_) +
                static_cast<std::size_t>(o_s0) * latent;
            if (o_s1 > 0u) {
              CheckKernel(
                  hy4_sp2_finish_rs(
                      b_moe_latent_ +
                          static_cast<std::size_t>(own_row0 + lat_h0) * latent,
                      q_lat1.peer, o_s1 * latent, 1, dx_h1),
                  "sp2 latent rs1 f16");
              run_routed_up(
                  dx_h1,
                  sh_out + static_cast<std::size_t>(o_s0) * hidden, o_s1);
            }
            sp2_close_prof(prof_lat1.data(), kArLatent, lat_h1 * latent);
            ffn_post_src = sh_out;
          } else {
            if (do_bg_eng) {
              sp2_wait(q_bg_eng, prof_bg_eng.data());
            }
            run_wsum_slice(peer_row0, peer_rows);
            Communicator::QueuedPartial q_lat{};
            std::array<hipEvent_t, 4> prof_lat{};
            prof_lat.fill(nullptr);
            float* peer_lat =
                b_moe_latent_ + static_cast<std::size_t>(peer_row0) * latent;
            float* own_lat =
                b_moe_latent_ + static_cast<std::size_t>(own_row0) * latent;
            int lat_peer_mode = 2;
            if (sp2_f16_rs && lat_ar_f16) {
              sp2_start_f16(peer_lat, peer_rows * latent, T0 * latent, &q_lat,
                            prof_lat.data());
              lat_peer_mode = 1;
            } else {
              sp2_start_bytes(
                  peer_lat,
                  static_cast<std::size_t>(peer_rows) * latent * sizeof(float),
                  static_cast<std::size_t>(T0) * latent * sizeof(float), &q_lat,
                  prof_lat.data());
              lat_peer_mode = lat_ar_f16 ? (rank_ == 0u ? 4 : 3) : 2;
            }
            // Overlap own wsum + bg_own engram_kv under q_lat!
            run_wsum_slice(own_row0, own_rows);
            if (do_bg_eng) {
              const DeviceLayer& tl = layers_[sp2_eng.target_il];
              if (bg_own > 0u) {
                DenseMatmulN(
                    tl.engram_kv,
                    b_engram_rows_ +
                        static_cast<std::size_t>(own_row0 + bg_off) * eng_in_w,
                    b_engram_kv_ +
                        static_cast<std::size_t>(own_row0 + bg_off) * eng_out_w,
                    eng_out_w, bg_own, eng_in_w);
                CheckKernel(
                    hy4_sp2_finish_rs(
                        b_engram_kv_ +
                            static_cast<std::size_t>(own_row0 + bg_off) *
                                eng_out_w,
                        q_bg_eng.peer, bg_own * eng_out_w, bg_mode),
                    "sp2 bg moe engram rs 1s");
              }
              sp2_close_prof(prof_bg_eng.data(), kArEngram, bg_w * eng_out_w);
            }

            sp2_wait(q_lat, prof_lat.data());
            CheckKernel(
                hy4_sp2_finish_rs(own_lat, q_lat.peer, own_rows * latent,
                                  lat_peer_mode, dense_x_f16_),
                "sp2 latent rs f16");
            sp2_close_prof(prof_lat.data(), kArLatent, T0 * latent);

            finish_shexp_down();
            run_routed_up(dense_x_f16_, sh_out, own_rows);
            ffn_post_src = sh_out;
          }
          if (sp2_eng_in_mode && sp2_eng.active && il != sp2_eng.start_il &&
              (sp2_eng.phase == Sp2EngState::Phase::kNpuInFlight ||
               sp2_eng.phase == Sp2EngState::Phase::kNeedKvGemm)) {
            sp2_eng_in_finish_kv(layers_[sp2_eng.target_il]);
          }
        }
        if (prefill_timing) {
          Check(hipEventRecord(pf_ev[6]), "sp2 pf ev 6");
        }

        // Step 9: Post-FFN 1-launch fused HC transition (+ next layer's
        // attention input norm when next layer has no Engram)!
        if (partial_post_ffn_hc < own_rows) {
          run_post_ffn_hc(ffn_post_src, partial_post_ffn_hc,
                          own_rows - partial_post_ffn_hc);
        }
        own_attn_norm_ready = (il + 1u < run_layers_ && !next_has_engram);

        if (prefill_timing) {
          Check(hipDeviceSynchronize(), "sp2 ffn sync");
          pf_ffn_ms += std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - pf_ffn0)
                           .count();
          Check(hipEventRecord(pf_ev[7]), "sp2 pf ev 7");
          Check(hipDeviceSynchronize(), "sp2 pf ev sync");
          float ms[7] = {};
          for (int e = 0; e < 7; ++e) {
            Check(hipEventElapsedTime(&ms[e], pf_ev[e], pf_ev[e + 1]),
                  "sp2 pf ev elapsed");
          }
          pf_proj_ms += ms[1];
          pf_core_ms += ms[2];
          pf_out_ms += ms[3];
          pf_experts_ms += ms[5];
          for (auto& ev : pf_ev) Check(hipEventDestroy(ev), "sp2 pf ev free");
        }
      }

      // Broadcast final HC rows needed on both ranks (run tails for
      // PrefillBatchMulti / want_prefill_logits, plus decoder argmax rows for
      // PrefillBesideDecode; in-pass checkpoint boundaries on both ranks; or
      // row T - 1 for single-stream OutputHead).
      const auto broadcast_hc_rows =
          [&](std::vector<std::uint32_t> need_rows) {
            if (need_rows.empty()) return;
            std::sort(need_rows.begin(), need_rows.end());
            need_rows.erase(std::unique(need_rows.begin(), need_rows.end()),
                            need_rows.end());
            std::vector<std::uint32_t> r0_rows, r1_rows;
            for (const std::uint32_t r : need_rows) {
              if (r < T0) {
                r0_rows.push_back(r);
              } else {
                r1_rows.push_back(r);
              }
            }
            const std::size_t wire_rows =
                std::max(r0_rows.size(), r1_rows.size());
            if (wire_rows == 0u) return;
            const auto& send_rows = (rank_ == 0u) ? r0_rows : r1_rows;
            const auto& recv_rows = (rank_ == 0u) ? r1_rows : r0_rows;
            const std::size_t row_floats =
                static_cast<std::size_t>(hc) * hidden;
            const std::size_t row_bytes = row_floats * sizeof(float);
            const std::size_t wire_bytes = wire_rows * row_bytes;
            EnsureSp2Buf(&sp2_pack_buf_, &sp2_pack_buf_cap_, wire_bytes);
            auto* pack_dst = static_cast<std::byte*>(sp2_pack_buf_);
            for (std::size_t i = 0; i < send_rows.size(); ++i) {
              Check(hipMemcpyAsync(
                        pack_dst + i * row_bytes,
                        b_hc_state_ +
                            static_cast<std::size_t>(send_rows[i]) * row_floats,
                        row_bytes, hipMemcpyDeviceToDevice, nullptr),
                    "sp2 batch tail pack");
            }
            Communicator::QueuedPartial q_tail{};
            sp2_start_bytes(sp2_pack_buf_, send_rows.size() * row_bytes,
                            wire_bytes, &q_tail, nullptr);
            sp2_wait(q_tail, nullptr);
            const auto* peer_src =
                reinterpret_cast<const std::byte*>(q_tail.peer);
            for (std::size_t i = 0; i < recv_rows.size(); ++i) {
              Check(hipMemcpyAsync(
                        b_hc_state_ +
                            static_cast<std::size_t>(recv_rows[i]) * row_floats,
                        peer_src + i * row_bytes, row_bytes,
                        hipMemcpyDeviceToDevice, nullptr),
                    "sp2 batch tail unpack");
            }
          };
      if (batch_mode) {
        std::vector<std::uint32_t> need_rows;
        need_rows.reserve(state_runs.size() + in_pass_rows.size() +
                          (chunk_argmax != nullptr && argmax_first < T
                               ? (T - argmax_first)
                               : 0u));
        for (const auto& run : state_runs) {
          if (run[1] > run[0] && run[1] <= T) {
            need_rows.push_back(run[1] - 1u);
          }
        }
        for (const std::uint32_t r : in_pass_rows) {
          need_rows.push_back(r);
        }
        if (chunk_argmax != nullptr) {
          for (std::uint32_t r = argmax_first; r < T; ++r) {
            need_rows.push_back(r);
          }
        }
        broadcast_hc_rows(std::move(need_rows));
      } else if (has_in_pass) {
        std::vector<std::uint32_t> need_rows = in_pass_rows;
        if (want_logits || std::getenv("HY4_DUMP_LAST") != nullptr) {
          need_rows.push_back(T - 1u);
        }
        broadcast_hc_rows(std::move(need_rows));
      } else if (want_logits || std::getenv("HY4_DUMP_LAST") != nullptr) {
        const std::size_t last_off =
            static_cast<std::size_t>(T - 1u) * hc * hidden;
        const std::size_t last_bytes =
            static_cast<std::size_t>(hc) * hidden * sizeof(float);
        Communicator::QueuedPartial q_last{};
        const float* stage_src =
            (rank_ == 1u) ? (b_hc_state_ + last_off) : b_hc_state_;
        sp2_start_bytes(stage_src, last_bytes, last_bytes, &q_last, nullptr);
        sp2_wait(q_last, nullptr);
        if (rank_ == 0u) {
          Check(hipMemcpyAsync(b_hc_state_ + last_off, q_last.peer, last_bytes,
                               hipMemcpyDeviceToDevice, nullptr),
                "sp2 copy last hc state");
        }
      }
    } else if (use_dual_wave) {
      const std::uint32_t T0 = dw_T0;
      const std::uint32_t T1 = dw_T1;
      EnsureFp16Buf(&b_norm_f16_, &b_norm_f16_cap_,
                    static_cast<std::size_t>(T) * hidden);
      EnsureFp16Buf(&b_qr_norm_f16_, &b_qr_norm_f16_cap_,
                    static_cast<std::size_t>(T) * config_.q_lora_rank);
      EnsureFp16Buf(&dense_x_f16_, &dense_x_f16_cap_,
                    static_cast<std::size_t>(T) * config_.expert_latent);
      for (std::uint32_t il_s = 0; il_s < run_layers_; ++il_s) {
        if (layers_[il_s].owns_indexer) {
          const std::uint32_t est_pools =
              current_->indexers[il_s].pool_count +
              (T + config_.indexer_kpool - 1u) / config_.indexer_kpool + 8u;
          idx_alloc_ms += EnsureIndexerScores(
              static_cast<std::size_t>(std::max(T0, T1)) *
              ((est_pools + 7u) & ~7u) * sizeof(float));
          break;
        }
      }
      if (!NoStep7Proj()) {
        for (std::uint32_t il_r = 0; il_r < run_layers_; ++il_r) {
          if (!layers_[il_r].dense_ffn) {
            (void)MaybeMirrorF32AsQ8(RouterFor(layers_[il_r], T0),
                                     config_.num_experts, T0, hidden);
          }
        }
      }

      const std::size_t hc1_stride = static_cast<std::size_t>(T0) * hc * hidden;
      float* hc_cur[2] = {b_hc_state_, b_hc_state_ + hc1_stride};
      float* hc_nxt[2] = {b_hc_next_, b_hc_next_ + hc1_stride};
      bool half_attn_mixes_ready[2] = {false, false};
      const float mla_scale =
          1.0F / std::sqrt(static_cast<float>(config_.key_length_mla));
      const std::uint32_t latent = config_.expert_latent;
      const std::uint32_t used = config_.experts_used;
      const std::uint32_t local_ff = plan_.experts.ff_count;

      const auto run_engram_sync = [&](std::uint32_t il_e) {
        const DeviceLayer& le = layers_[il_e];
        const auto e0 = std::chrono::steady_clock::now();
        if (eng_async.active && il_e == eng_async.target_il) {
          finish_eng_target(le);
        } else if (le.engram_index >= 0 &&
                   std::getenv("HY4_NO_ENGRAM") == nullptr) {
          AddEngramBatch(le, il_e, tokens, start_pos);
        }
        half_attn_mixes_ready[0] = false;
        half_attn_mixes_ready[1] = false;
        if (prefill_timing) {
          pf_engram_ms += std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - e0)
                              .count();
        }
      };

      const auto run_attn_half = [&](std::uint32_t il_a, int w) {
        const DeviceLayer& la = layers_[il_a];
        const std::uint32_t row0 = (w == 0) ? 0u : T0;
        const std::uint32_t rows = (w == 0) ? T0 : T1;
        const std::uint32_t p0 = start_pos + row0;
        const std::uint32_t rope_p0 = text_rope_pos0 + row0;
        const std::uint32_t l_q_dim = la.heads * config_.key_length_mla;
        const std::uint32_t l_v_dim = la.heads * v_head;
        const std::size_t h_off = static_cast<std::size_t>(row0) * hidden;
        const std::size_t mix_off = static_cast<std::size_t>(row0) * 2u * hc;
        const std::size_t hc_off = static_cast<std::size_t>(row0) * hc;
        void* nf16 = static_cast<__half*>(b_norm_f16_) + h_off;

        if (half_attn_mixes_ready[w]) {
          half_attn_mixes_ready[w] = false;
        } else {
          CheckKernel(hy4_hc_norm_mix(hc_cur[w], la.hc_attn_fn.as<float>(),
                                      b_hc_mixes_ + mix_off, rows, hc * hidden,
                                      2u * hc, config_.rms_eps),
                      "dw hc attn norm mix");
        }
        CheckKernel(hy4_hc_mix_batch(b_hc_mixes_ + mix_off,
                                     la.hc_attn_scale.as<float>(),
                                     la.hc_attn_base.as<float>(), hc, rows,
                                     config_.hc_magnitude, config_.hc_eps,
                                     b_hc_pre_ + hc_off, b_hc_post_ + hc_off),
                    "dw hc attn mix");
        if (!NoStep7Proj()) {
          CheckKernel(
              hy4_hc_reduce_norm_f16(hc_cur[w], b_hc_pre_ + hc_off,
                                     la.attn_norm.as<float>(), b_norm_ + h_off,
                                     nf16, hc, hidden, rows, config_.rms_eps),
              "dw hc attn reduce norm f16");
        } else {
          CheckKernel(hy4_hc_reduce_norm(hc_cur[w], b_hc_pre_ + hc_off,
                                         la.attn_norm.as<float>(),
                                         b_norm_ + h_off, hc, hidden, rows,
                                         config_.rms_eps),
                      "dw hc attn reduce norm");
          gufo::hip::LaunchFloatToFp16(
              b_norm_ + h_off, nf16, static_cast<std::size_t>(rows) * hidden,
              nullptr);
        }
        npu_chunk_.TryEnqueue(il_a, w, /*is_peer=*/(w == 1), nf16, rows);

        DenseMatmulN(la.wq_a, b_norm_ + h_off, b_qr_, config_.q_lora_rank, rows,
                     hidden, nullptr, nf16);
        if (!NoStep7Proj()) {
          CheckKernel(
              hy4_rms_norm_f16(b_qr_, la.q_a_norm.as<float>(), b_qr_norm_,
                               b_qr_norm_f16_, rows, config_.q_lora_rank,
                               config_.rms_eps),
              "dw q_a norm f16");
        } else {
          CheckKernel(hy4_rms_norm(b_qr_, la.q_a_norm.as<float>(), b_qr_norm_,
                                   rows, config_.q_lora_rank, config_.rms_eps),
                      "dw q_a norm");
          gufo::hip::LaunchFloatToFp16(
              b_qr_norm_, b_qr_norm_f16_,
              static_cast<std::size_t>(rows) * config_.q_lora_rank, nullptr);
        }
        DenseMatmulN(la.wq_b, b_qr_norm_, b_q_, l_q_dim, rows,
                     config_.q_lora_rank, nullptr, b_qr_norm_f16_);

        bool f16_abs = false;
        if (!NoStep7Proj() && la.wk_b.type == GgmlType::kQ8_0 &&
            hy4_proj_gemm_tiled(rows) != 0) {
          f16_abs =
              hy4_absorb_q_packed_pos0_f16_tiled(
                  b_q_, la.wk_b.data, rows, la.heads, nope,
                  config_.kv_lora_rank, rot, rope_p0,
                  config_.RopeThetaFor(il_a), b_q_abs_half_, nullptr) != 0;
        }
        if (!f16_abs) {
          CheckKernel(hy4_split_q(b_q_, b_q_nope_, b_q_pe_, rows, la.heads,
                                  config_.key_length_mla, nope, rot),
                      "dw split q");
          ApplyRopePairs(*current_, b_q_pe_, rows, la.heads, rot, p0,
                         config_.RopeThetaFor(il_a), "dw q rope");
          CheckKernel(hy4_absorb_q_f16(b_q_nope_, b_q_pe_, la.wk_b.data, rows,
                                       la.heads, nope, config_.kv_lora_rank,
                                       rot, b_q_abs_half_),
                      "dw absorb q f16");
        }

        DenseMatmulN(la.wkv_a_mqa, b_norm_ + h_off, b_kv_, kv_width, rows,
                     hidden, nullptr, nf16);
        const std::uint32_t cache_rows = la.is_swa ? SwaRows() : context_;
        StoreKvRows(*current_, il_a, b_kv_, la.kv_a_norm.as<float>(),
                    current_->kv_cache[il_a], rows, kv_width,
                    config_.kv_lora_rank, rot, p0, p0,
                    la.is_swa ? cache_rows : 0u, config_.RopeThetaFor(il_a),
                    config_.rms_eps, "dw kv store");

        if (la.owns_indexer && std::getenv("HY4_NO_INDEXER") == nullptr) {
          const std::uint32_t width = config_.indexer_head_dim;
          const std::uint32_t indexer_heads = config_.indexer_heads;
          const std::uint32_t kpool = config_.indexer_kpool;
          const float theta = config_.RopeThetaFor(il_a);
          IndexerState& st = current_->indexers[il_a];
          DenseMatmulN(la.indexer_attn_k, b_norm_ + h_off, b_idx_ik_, width,
                       rows, hidden, nullptr, nf16);
          CheckKernel(hy4_rms_norm(b_idx_ik_, la.indexer_k_norm.as<float>(),
                                   b_idx_ik_, rows, width, config_.rms_eps),
                      "dw indexer k norm");
          DenseMatmulN(la.indexer_kpool_value, b_idx_ik_, b_idx_iv_, width,
                       rows, width);
          DenseMatmulN(la.indexer_kpool_gate, b_idx_ik_, b_idx_ig_, width, rows,
                       width);
          DenseMatmulN(la.indexer_attn_q_b, b_qr_norm_, b_idx_iq_,
                       indexer_heads * width, rows, config_.q_lora_rank,
                       nullptr, b_qr_norm_f16_);
          DenseMatmulN(la.indexer_proj, b_norm_ + h_off, b_idx_weights_,
                       indexer_heads, rows, hidden, nullptr, nf16);
          const std::uint32_t max_pools = std::max<std::uint32_t>(
              1u, config_.indexer_top_k / kpool -
                      (config_.indexer_select_tail ? 1u : 0u));
          const std::uint32_t mask_cells = max_pools * kpool + kpool;
          const std::uint32_t full_keys = max_pools * kpool;
          std::uint32_t fast = 0u;
          if (p0 < full_keys) {
            fast = std::min<std::uint32_t>(rows, full_keys - p0);
          }
          const std::uint32_t first_end =
              p0 + (kpool - 1u - p0 % kpool) % kpool;
          const std::uint32_t pools =
              first_end < p0 + rows
                  ? (p0 + rows - 1u - first_end) / kpool + 1u
                  : 0u;
          CheckKernel(hy4_indexer_store_chunk(b_idx_iv_, b_idx_ig_, st.iv,
                                              st.ig, rows, width, p0,
                                              IndexerRingRows()),
                      "dw indexer store");
          if (pools > 0u) {
            if (current_->HasVisionRope()) {
              CheckKernel(
                  hy4_indexer_pool_batch_mrope(
                      st.iv, st.ig, la.indexer_kpool_ape.as<float>(),
                      la.indexer_kpool_norm.as<float>(),
                      st.pool + static_cast<std::size_t>(st.pool_count) * width,
                      first_end + 1u - kpool, pools, kpool, width, rot,
                      current_->DeviceRope(), theta, config_.rms_eps,
                      IndexerRingRows()),
                  "dw indexer pool");
            } else {
              CheckKernel(
                  hy4_indexer_pool_batch(
                      st.iv, st.ig, la.indexer_kpool_ape.as<float>(),
                      la.indexer_kpool_norm.as<float>(),
                      st.pool + static_cast<std::size_t>(st.pool_count) * width,
                      first_end + 1u - kpool, pools, kpool, width, rot, theta,
                      config_.rms_eps, IndexerRingRows()),
                  "dw indexer pool");
            }
            st.pool_count += pools;
          }
          if (fast < rows && st.pool_count > 0u) {
            const std::uint32_t sparse = rows - fast;
            CheckKernel(hy4_indexer_fill_pool_counts(
                            b_idx_pool_counts_, p0 + fast, sparse,
                            st.pool_count, kpool),
                        "dw indexer pool counts");
            idx_alloc_ms += EnsureIndexerScores(
                static_cast<std::size_t>(sparse) * st.pool_count *
                sizeof(float));
            RopeTailTokens(
                *current_,
                b_idx_iq_ +
                    static_cast<std::size_t>(fast) * indexer_heads * width,
                sparse, indexer_heads, width, rot, p0 + fast, theta,
                "dw indexer q rope");
            const bool use_f16pool = step5b_idx_f16pool_ && width == 128u &&
                                     st.pool_f16 != nullptr &&
                                     st.pool_norm != nullptr;
            const float idx_wscale =
                1.0F / std::sqrt(static_cast<float>(width * indexer_heads));
            if (use_f16pool) {
              SyncIndexerPoolF16(st, st.pool_count, width);
              CheckKernel(
                  hy4_indexer_select_batch_f16pool(
                      b_idx_iq_ + static_cast<std::size_t>(fast) *
                                      indexer_heads * width,
                      b_idx_weights_ +
                          static_cast<std::size_t>(fast) * indexer_heads,
                      st.pool, st.pool_f16, st.pool_norm, b_idx_pool_counts_,
                      sparse, st.pool_count, indexer_heads, width, idx_wscale,
                      max_pools, config_.indexer_top_k, kpool, p0 + fast,
                      mask_cells, b_idx_scores_batch_, b_idx_selected_batch_,
                      b_mask_cells_ +
                          static_cast<std::size_t>(fast) * mask_cells),
                  "dw indexer selection");
            } else {
              CheckKernel(
                  hy4_indexer_select_batch(
                      b_idx_iq_ + static_cast<std::size_t>(fast) *
                                      indexer_heads * width,
                      b_idx_weights_ +
                          static_cast<std::size_t>(fast) * indexer_heads,
                      st.pool, b_idx_pool_counts_, sparse, st.pool_count,
                      indexer_heads, width, idx_wscale, max_pools,
                      config_.indexer_top_k, kpool, p0 + fast, mask_cells,
                      b_idx_scores_batch_, b_idx_selected_batch_,
                      b_mask_cells_ +
                          static_cast<std::size_t>(fast) * mask_cells),
                  "dw indexer selection");
            }
          }
          capture_in_pass_taps(il_a, rows, fast, b_mask_cells_, mask_cells,
                               true, row0);
          if (w == 1) {
            if (fast < rows) {
              CaptureDflyBatchSelections(*current_, il_a, rows, fast,
                                         b_mask_cells_, mask_cells, true);
              current_->dfly_tap_base += T0;
            } else {
              current_->dfly_tap_rows = 0;
            }
          }
          CheckKernel(
              (LayerUsesQ8Kv(il_a) ? hy4_mla_prefill_q8kv
                                   : hy4_mla_prefill_f16)(
                  b_q_abs_half_, current_->kv_cache[il_a], context_, 0,
                  static_cast<std::int32_t>(p0), 0,
                  fast < rows ? b_mask_cells_ : nullptr, mask_cells,
                  la.attn_sinks.as<float>(), mla_scale, b_attn_heads_, rows,
                  la.heads, kv_width, config_.kv_lora_rank),
              "dw fused mla prefill");
        } else if (la.is_swa) {
          CheckKernel(
              hy4_mla_prefill_f16(
                  b_q_abs_half_, current_->kv_cache[il_a], cache_rows, 0,
                  static_cast<std::int32_t>(p0), config_.sliding_window,
                  nullptr, 0, la.attn_sinks.as<float>(), mla_scale,
                  b_attn_heads_, rows, la.heads, kv_width,
                  config_.kv_lora_rank),
              "dw fused swa prefill");
        } else {
          CheckKernel(
              (LayerUsesQ8Kv(il_a) ? hy4_mla_prefill_q8kv
                                   : hy4_mla_prefill_f16)(
                  b_q_abs_half_, current_->kv_cache[il_a], cache_rows, 0,
                  static_cast<std::int32_t>(p0), 0, nullptr, 0,
                  la.attn_sinks.as<float>(), mla_scale, b_attn_heads_, rows,
                  la.heads, kv_width, config_.kv_lora_rank),
              "dw fused dense prefill");
        }

        ProjectAttnOutRows(la, rows, h_off, 0u, 0u, hidden, l_v_dim, v_head,
                           b_norm_, nullptr, nf16, true);
      };

      const auto run_post_attn_to_ffn_norm = [&](std::uint32_t il_f, int w) {
        const DeviceLayer& lf = layers_[il_f];
        const std::uint32_t row0 = (w == 0) ? 0u : T0;
        const std::uint32_t rows = (w == 0) ? T0 : T1;
        const std::size_t h_off = static_cast<std::size_t>(row0) * hidden;
        const std::size_t mix_off = static_cast<std::size_t>(row0) * 2u * hc;
        const std::size_t hc_off = static_cast<std::size_t>(row0) * hc;
        void* nf16 = static_cast<__half*>(b_norm_f16_) + h_off;
        CheckKernel(hy4_rms_norm(b_attn_out_ + h_off,
                                 lf.attn_post_norm.as<float>(),
                                 b_attn_out_ + h_off, rows, hidden,
                                 config_.rms_eps),
                    "dw attn post norm");
        CheckKernel(hy4_hc_post_norm_mix(
                        hc_cur[w], b_attn_out_ + h_off, b_hc_post_ + hc_off,
                        lf.hc_ffn_fn.as<float>(), hc_nxt[w],
                        b_hc_mixes_ + mix_off, hc, hidden, rows, 2u * hc,
                        config_.rms_eps),
                    "dw hc attn post mix");
        std::swap(hc_cur[w], hc_nxt[w]);
        CheckKernel(hy4_hc_mix_batch(b_hc_mixes_ + mix_off,
                                     lf.hc_ffn_scale.as<float>(),
                                     lf.hc_ffn_base.as<float>(), hc, rows,
                                     config_.hc_magnitude, config_.hc_eps,
                                     b_hc_pre_ + hc_off, b_hc_post_ + hc_off),
                    "dw hc ffn mix");
        if (!NoStep7Proj()) {
          CheckKernel(
              hy4_hc_reduce_norm_f16(hc_cur[w], b_hc_pre_ + hc_off,
                                     lf.ffn_norm.as<float>(), b_norm_ + h_off,
                                     nf16, hc, hidden, rows, config_.rms_eps),
              "dw hc ffn reduce norm f16");
        } else {
          CheckKernel(hy4_hc_reduce_norm(hc_cur[w], b_hc_pre_ + hc_off,
                                         lf.ffn_norm.as<float>(),
                                         b_norm_ + h_off, hc, hidden, rows,
                                         config_.rms_eps),
                      "dw hc ffn reduce norm");
          gufo::hip::LaunchFloatToFp16(
              b_norm_ + h_off, nf16, static_cast<std::size_t>(rows) * hidden,
              nullptr);
        }
      };

      const auto run_ffn_pre_ar_moe = [&](std::uint32_t il_f, int w) {
        run_post_attn_to_ffn_norm(il_f, w);
        const DeviceLayer& lf = layers_[il_f];
        const std::uint32_t row0 = (w == 0) ? 0u : T0;
        const std::uint32_t rows = (w == 0) ? T0 : T1;
        const std::size_t h_off = static_cast<std::size_t>(row0) * hidden;
        const void* nf16 = static_cast<const __half*>(b_norm_f16_) + h_off;
        const DeviceTensor& router_raw = RouterFor(lf, rows);
        const DeviceTensor router_eff =
            !NoStep7Proj()
                ? MaybeMirrorF32AsQ8(router_raw, config_.num_experts, rows,
                                     hidden)
                : router_raw;
        DenseMatmulN(router_eff, b_norm_ + h_off, b_router_logits_,
                     config_.num_experts, rows, hidden, nullptr, nf16);
        DenseMatmulN(lf.routed_down, b_norm_ + h_off, b_routed_in_, latent,
                     rows, hidden, nullptr, nf16);
        CheckKernel(
            hy4_router_topk(
                b_router_logits_,
                lf.router_bias.empty() ? nullptr : lf.router_bias.as<float>(),
                rows, config_.num_experts, used, config_.expert_weights_scale,
                b_selected_, b_router_weights_),
            "dw router");
        qrocm::NarrowActivations(b_routed_in_, moe_x_half_, false,
                                 static_cast<std::size_t>(rows) * latent,
                                 nullptr);
        const std::size_t slots = static_cast<std::size_t>(rows) * used;
        const std::uint32_t gpu_max_tiles = static_cast<std::uint32_t>(
            std::min<std::size_t>(slots,
                                  static_cast<std::size_t>(config_.num_experts) +
                                      slots / 128u));
        qrocm::ExpertCounts(b_selected_, moe_counts_, rows, config_.num_experts,
                            used, nullptr);
        if (hy4_f16_routed_tiles_gpu_sized(moe_counts_, config_.num_experts,
                                           128u, moe_tiles_, gpu_max_tiles,
                                           nullptr) != 0) {
          throw std::runtime_error("dw routed f16 gpu tiles failed");
        }
        qrocm::RoutedCompact(b_selected_, moe_counts_, moe_pad_bounds_,
                             moe_cursors_, moe_rows_token_, moe_rows_slot_,
                             rows, used, config_.num_experts, nullptr);
        const std::uint64_t expert_bytes_gu =
            static_cast<std::uint64_t>(latent / 256u) * 144u * local_ff;
        const std::uint64_t down_block_bytes =
            lf.down_exps.type == GgmlType::kQ6_K ? 210u : 144u;
        const std::uint64_t expert_bytes_dn =
            static_cast<std::uint64_t>(local_ff / 256u) * down_block_bytes *
            latent;
        const float clamp =
            il_f < config_.swiglu_clamp_exp.size()
                ? config_.swiglu_clamp_exp[il_f]
                : 0.0F;
        float* lat_out =
            b_moe_latent_ + static_cast<std::size_t>(row0) * latent;
        if (!NoStep7Moe()) {
          if (hy4_f16_routed_coalesced(
                  static_cast<int>(lf.gate_exps.type), lf.gate_exps.data,
                  lf.up_exps.data, expert_bytes_gu, moe_x_half_, used,
                  moe_rows_slot_, moe_pad_bounds_, moe_tiles_, gpu_max_tiles,
                  nullptr, clamp > 1e-6F ? clamp : 0.0F, moe_up_half_, local_ff,
                  latent, /*out_half=*/1, nullptr) != 0 ||
              hy4_f16_routed_coalesced(
                  static_cast<int>(lf.down_exps.type), lf.down_exps.data,
                  nullptr, expert_bytes_dn, moe_up_half_, 1u, moe_rows_slot_,
                  moe_pad_bounds_, moe_tiles_, gpu_max_tiles, nullptr, 0.0F,
                  b_expert_down_, latent, local_ff, /*out_half=*/1,
                  nullptr) != 0) {
            throw std::runtime_error("dw routed f16 coalesced failed");
          }
          CheckKernel(hy4_moe_weighted_sum_f16(b_expert_down_,
                                               b_router_weights_, lat_out, rows,
                                               used, latent),
                      "dw moe wsum f16");
        } else {
          if (hy4_f16_routed(
                  static_cast<int>(lf.gate_exps.type), lf.gate_exps.data,
                  lf.up_exps.data, expert_bytes_gu, moe_x_half_, used,
                  moe_rows_slot_, moe_pad_bounds_, moe_tiles_, gpu_max_tiles,
                  nullptr, clamp > 1e-6F ? clamp : 0.0F, moe_up_half_, local_ff,
                  latent, nullptr) != 0 ||
              hy4_f16_routed(
                  static_cast<int>(lf.down_exps.type), lf.down_exps.data,
                  nullptr, expert_bytes_dn, moe_up_half_, 1u, moe_rows_slot_,
                  moe_pad_bounds_, moe_tiles_, gpu_max_tiles, nullptr, 0.0F,
                  b_expert_down_, latent, local_ff, nullptr) != 0) {
            throw std::runtime_error("dw routed f16 fallback failed");
          }
          CheckKernel(hy4_moe_weighted_sum(b_expert_down_, b_router_weights_,
                                           lat_out, rows, used, latent),
                      "dw moe wsum");
        }
      };

      const auto run_shared_dw = [&](const DeviceLayer& lf, int w) {
        const std::uint32_t row0 = (w == 0) ? 0u : T0;
        const std::uint32_t rows = (w == 0) ? T0 : T1;
        const std::size_t h_off = static_cast<std::size_t>(row0) * hidden;
        const void* nf16 = static_cast<const __half*>(b_norm_f16_) + h_off;
        float* sh_mid =
            b_shared_mid_ + static_cast<std::size_t>(row0) * config_.expert_ff;
        float* sh_out = b_shared_out_ + h_off;
        if (lf.down_shexp.type == GgmlType::kQ8_0 &&
            config_.expert_ff % 256u == 0u &&
            !Hy4FileExists("/tmp/hy4-no-dual-swiglu") &&
            gufo::hip::TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
                lf.gate_shexp.type, lf.up_shexp.type, lf.gate_shexp.data,
                lf.up_shexp.data, nf16, sh_mid, rows, config_.expert_ff, hidden,
                nullptr)) {
          gufo::hip::LaunchBatchedQuantGEMMFp16(
              lf.down_shexp.type, lf.down_shexp.data, sh_mid, sh_out, rows,
              hidden, config_.expert_ff, nullptr);
        } else {
          float* sh_gate = b_shared_gate_ +
                           static_cast<std::size_t>(row0) * config_.expert_ff;
          float* sh_up =
              b_shared_up_ + static_cast<std::size_t>(row0) * config_.expert_ff;
          DenseMatmulN(lf.gate_shexp, b_norm_ + h_off, sh_gate,
                       config_.expert_ff, rows, hidden, nullptr, nf16);
          DenseMatmulN(lf.up_shexp, b_norm_ + h_off, sh_up, config_.expert_ff,
                       rows, hidden, nullptr, nf16);
          CheckKernel(hy4_swiglu_clamp(sh_gate, sh_up, sh_mid,
                                       rows * config_.expert_ff,
                                       std::numeric_limits<float>::infinity()),
                      "dw shared swiglu");
          DenseMatmulN(lf.down_shexp, sh_mid, sh_out, hidden, rows,
                       config_.expert_ff);
        }
      };

      const auto run_ffn_dense_half = [&](std::uint32_t il_f, int w) {
        run_post_attn_to_ffn_norm(il_f, w);
        const DeviceLayer& lf = layers_[il_f];
        const std::uint32_t row0 = (w == 0) ? 0u : T0;
        const std::uint32_t rows = (w == 0) ? T0 : T1;
        const std::size_t h_off = static_cast<std::size_t>(row0) * hidden;
        const void* nf16 = static_cast<const __half*>(b_norm_f16_) + h_off;
        float* d_mid =
            b_dense_mid_ + static_cast<std::size_t>(row0) * config_.dense_ff;
        float* d_out = b_ffn_out_ + h_off;
        if (!Hy4FileExists("/tmp/hy4-no-dual-swiglu") &&
            gufo::hip::TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
                lf.dense_gate.type, lf.dense_up.type, lf.dense_gate.data,
                lf.dense_up.data, nf16, d_mid, rows, config_.dense_ff, hidden,
                nullptr)) {
          gufo::hip::LaunchBatchedQuantGEMMFp16(
              lf.dense_down.type, lf.dense_down.data, d_mid, d_out, rows,
              hidden, config_.dense_ff, nullptr);
        } else {
          DenseMatmulN(lf.dense_gate, b_norm_ + h_off, b_dense_gate_,
                       config_.dense_ff, rows, hidden, nullptr, nf16);
          DenseMatmulN(lf.dense_up, b_norm_ + h_off, b_dense_up_,
                       config_.dense_ff, rows, hidden, nullptr, nf16);
          CheckKernel(hy4_swiglu_clamp(b_dense_gate_, b_dense_up_, d_mid,
                                       rows * config_.dense_ff,
                                       std::numeric_limits<float>::infinity()),
                      "dw dense swiglu");
          DenseMatmulN(lf.dense_down, d_mid, d_out, hidden, rows,
                       config_.dense_ff);
        }
      };

      const auto run_ffn_tail_half = [&](std::uint32_t il_f, int w,
                                         bool fuse_next_mix) {
        const DeviceLayer& lf = layers_[il_f];
        const std::uint32_t row0 = (w == 0) ? 0u : T0;
        const std::uint32_t rows = (w == 0) ? T0 : T1;
        const std::size_t h_off = static_cast<std::size_t>(row0) * hidden;
        const std::size_t mix_off = static_cast<std::size_t>(row0) * 2u * hc;
        const std::size_t hc_off = static_cast<std::size_t>(row0) * hc;
        float* ffn_post_src = b_ffn_out_ + h_off;
        if (!lf.dense_ffn) {
          float* lat_src =
              b_moe_latent_ + static_cast<std::size_t>(row0) * latent;
          if (!NoStep7Proj() &&
              (lf.routed_up.type == GgmlType::kQ8_0 ||
               lf.routed_up.type == GgmlType::kQ4_K ||
               lf.routed_up.type == GgmlType::kQ6_K)) {
            void* lat_f16 = static_cast<__half*>(dense_x_f16_) +
                            static_cast<std::size_t>(row0) * latent;
            gufo::hip::LaunchFloatToFp16(
                lat_src, lat_f16, static_cast<std::size_t>(rows) * latent,
                nullptr);
            gufo::hip::LaunchBatchedQuantGEMMResidualFp16(
                lf.routed_up.type, lf.routed_up.data, lat_f16,
                b_shared_out_ + h_off, rows, hidden, latent, nullptr);
            ffn_post_src = b_shared_out_ + h_off;
          } else {
            DenseMatmulN(lf.routed_up, lat_src, ffn_post_src, hidden, rows,
                         latent);
            CheckKernel(hy4_add_rows(ffn_post_src, b_shared_out_ + h_off,
                                     rows * hidden),
                        "dw shared add");
          }
        }
        CheckKernel(hy4_rms_norm(ffn_post_src, lf.ffn_post_norm.as<float>(),
                                 b_norm_ + h_off, rows, hidden,
                                 config_.rms_eps),
                    "dw ffn post norm");
        if (fuse_next_mix) {
          CheckKernel(
              hy4_hc_post_norm_mix(
                  hc_cur[w], b_norm_ + h_off, b_hc_post_ + hc_off,
                  layers_[il_f + 1u].hc_attn_fn.as<float>(), hc_nxt[w],
                  b_hc_mixes_ + mix_off, hc, hidden, rows, 2u * hc,
                  config_.rms_eps),
              "dw hc ffn post mix");
          half_attn_mixes_ready[w] = true;
        } else {
          CheckKernel(hy4_hc_post_batch(hc_cur[w], b_norm_ + h_off,
                                        b_hc_post_ + hc_off, hc, hidden, rows,
                                        hc_nxt[w]),
                      "dw hc ffn post");
          half_attn_mixes_ready[w] = false;
        }
        std::swap(hc_cur[w], hc_nxt[w]);
      };

      const bool half_attn0 = UseArF16(
          kArAttnOut,
          static_cast<std::uint32_t>(std::min<std::size_t>(
              static_cast<std::size_t>(T0) * hidden, std::size_t(1) << 20)));
      const bool half_attn1 = UseArF16(
          kArAttnOut,
          static_cast<std::uint32_t>(std::min<std::size_t>(
              static_cast<std::size_t>(T1) * hidden, std::size_t(1) << 20)));
      const bool half_lat0 = UseArF16(kArLatent, T0 * latent);
      const bool half_lat1 = UseArF16(kArLatent, T1 * latent);

      if (layers_[0].engram_index >= 0 &&
          std::getenv("HY4_NO_ENGRAM") == nullptr) {
        run_engram_sync(0u);
      }
      if (!eng_async.active && eng_async.job_cursor < eng_jobs.size() &&
          0u == eng_jobs[eng_async.job_cursor].start_il) {
        begin_eng_async(eng_jobs[eng_async.job_cursor].target_il);
      }
      advance_eng_window(2u);
      run_attn_half(0u, 0);
      drain_eng_window();

      for (std::uint32_t il = 0; il < run_layers_; ++il) {
        const DeviceLayer& l = layers_[il];
        ar_note_ = il * 128u;
        ArmArProfile();
        if (!ar_samples_.empty()) DrainArProfile();
        std::array<Communicator::QueuedPartial, 2> q_attn{};
        std::array<std::array<hipEvent_t, 4>, 2> prof_attn{};
        for (auto& p : prof_attn) p.fill(nullptr);

        // Step 1: H0 kArAttnOut (+ 1 Engram slice) overlapped with H1 Attention
        StartSliced(b_attn_out_, T0 * hidden, &q_attn[0], half_attn0,
                    prof_attn[0].data());
        advance_eng_window(1u);
        run_attn_half(il, 1);
        FinishSliced(q_attn[0], b_attn_out_, T0 * hidden, half_attn0,
                     kArAttnOut, prof_attn[0].data());
        drain_eng_window();

        // Step 2: H1 kArAttnOut overlapped with H0 FFN pre-AR
        const std::size_t h1_off = static_cast<std::size_t>(T0) * hidden;
        StartSliced(b_attn_out_ + h1_off, T1 * hidden, &q_attn[1], half_attn1,
                    prof_attn[1].data());
        if (!l.dense_ffn) {
          run_ffn_pre_ar_moe(il, 0);
        } else {
          run_ffn_dense_half(il, 0);
        }
        FinishSliced(q_attn[1], b_attn_out_ + h1_off, T1 * hidden, half_attn1,
                     kArAttnOut, prof_attn[1].data());

        const bool next_has_engram =
            (il + 1u < run_layers_) &&
            layers_[il + 1u].engram_index >= 0 &&
            std::getenv("HY4_NO_ENGRAM") == nullptr;
        const bool cross_next_h0 = (il + 1u < run_layers_) && !next_has_engram;

        if (!l.dense_ffn) {
          std::array<Communicator::QueuedPartial, 2> q_lat{};
          std::array<std::array<hipEvent_t, 4>, 2> prof_lat{};
          for (auto& p : prof_lat) p.fill(nullptr);

          // Step 3: H0 kArLatent (+ 1 Engram slice) overlapped with H0 shared +
          // H1 FFN pre-AR
          StartSliced(b_moe_latent_, T0 * latent, &q_lat[0], half_lat0,
                      prof_lat[0].data());
          advance_eng_window(1u);
          run_shared_dw(l, 0);
          run_ffn_pre_ar_moe(il, 1);
          FinishSliced(q_lat[0], b_moe_latent_, T0 * latent, half_lat0,
                       kArLatent, prof_lat[0].data());
          drain_eng_window();

          // Step 4: H1 kArLatent (+ 1 Engram slice) overlapped with H0 FFN
          // tail + H1 shared + H0 Layer(il+1) Attention!
          const std::size_t lat1_off = static_cast<std::size_t>(T0) * latent;
          StartSliced(b_moe_latent_ + lat1_off, T1 * latent, &q_lat[1],
                      half_lat1, prof_lat[1].data());
          if (cross_next_h0) {
            advance_eng_window(1u);
          }
          run_ffn_tail_half(il, 0, cross_next_h0);
          run_shared_dw(l, 1);
          if (cross_next_h0) {
            run_attn_half(il + 1u, 0);
          }
          FinishSliced(q_lat[1], b_moe_latent_ + lat1_off, T1 * latent,
                       half_lat1, kArLatent, prof_lat[1].data());
          drain_eng_window();
          run_ffn_tail_half(il, 1, cross_next_h0);
        } else {
          // Dense FFN layer (no kArLatent)
          advance_eng_window(2u);
          run_ffn_dense_half(il, 1);
          run_ffn_tail_half(il, 0, cross_next_h0);
          run_ffn_tail_half(il, 1, cross_next_h0);
          drain_eng_window();
          if (cross_next_h0) {
            advance_eng_window(2u);
            run_attn_half(il + 1u, 0);
            drain_eng_window();
          }
        }

        if (ltrace) {
          LogLayerTrace(
              "ltrace", "chunk", trace_u_pos, T, il,
              b_hc_state_ + static_cast<std::size_t>(trace_row) * hc * hidden,
              hc * hidden);
        }

        if (il + 1u < run_layers_) {
          if (next_has_engram) {
            run_engram_sync(il + 1u);
          }
          if (!eng_async.active && eng_async.job_cursor < eng_jobs.size() &&
              (il + 1u) == eng_jobs[eng_async.job_cursor].start_il) {
            begin_eng_async(eng_jobs[eng_async.job_cursor].target_il);
          }
          if (next_has_engram) {
            advance_eng_window(2u);
            run_attn_half(il + 1u, 0);
            drain_eng_window();
          }
        }
      }
    } else {
    const bool step15_mixed_opt = !NoStep15() && !NoStep15Mixed();
    const std::uint32_t min_slice_out_rows = step15_mixed_opt ? 1024u : 512u;
    const bool step31_hc_mid = Step31HcMidEnabled();
    const bool step31_idx_mid = Step31IdxMidEnabled();
    const bool step31_heads_f16_mid = Step31HeadsF16MidEnabled();
    const bool step31_swiglu_mid = Step31SwigluMidEnabled();
    const std::uint32_t step31_hc_max_t = step31_hc_mid ? 96u : 48u;
    const std::uint32_t step31_swiglu_max_t = step31_swiglu_mid ? 96u : 48u;
    const bool step9_hc_ok =
        !NoStep9() && !NoStep9Hc() && T <= step31_hc_max_t &&
        hidden <= 4096u && HcFused() && !nan_check && !ltrace &&
        !Hy4DumpBatchLayers() && !expert_timing && !prefill_timing;
    bool step9_norm_ready = false;
    std::uint32_t tree_idx_ord = 0u;
    for (std::uint32_t il = 0; il < run_layers_; ++il) {
      const DeviceLayer& l = layers_[il];
      const std::uint32_t idx_ord = l.owns_indexer ? tree_idx_ord++ : 0u;
      ar_note_ = il * 128;
      if (Hy4DumpBatchLayers()) {
        Check(hipDeviceSynchronize(), "batch top dump sync");
        char path[128];
        std::snprintf(path, sizeof(path), "/tmp/hy4-batch-top%u.bin", il);
        FILE* fd = std::fopen(path, "wb");
        if (fd != nullptr) {
          std::fwrite(b_hc_state_, sizeof(float),
                      static_cast<std::size_t>(T) * hc * hidden, fd);
          std::fclose(fd);
        }
      }
      const std::uint32_t layer_q_dim = l.heads * config_.key_length_mla;
      const std::uint32_t layer_v_dim = l.heads * v_head;
      // This layer's normalized activations, converted once for the dense GEMM
      // projections that read them (ConvertFp16Once / QuantizeOnce).
      const void* norm_q8 = nullptr;
      const void* qr_norm_q8 = nullptr;
      const void* norm_f16 = nullptr;
      const void* qr_norm_f16 = nullptr;
      hipEvent_t pf_ev[8] = {};
      if (prefill_timing) {
        for (auto& ev : pf_ev) {
          Check(hipEventCreate(&ev), "prefill timing event");
        }
        Check(hipEventRecord(pf_ev[0]), "prefill event 0");
      }
      const auto pf_engram0 = std::chrono::steady_clock::now();
      if (eng_async.active && il == eng_async.target_il) {
        finish_eng_target(l);
      } else if (l.engram_index >= 0 && std::getenv("HY4_NO_ENGRAM") == nullptr) {
        std::shared_ptr<EngramPrefetch> pf =
            il < engram_prefetch_.size() ? engram_prefetch_[il] : nullptr;
        if (batch_mode && (pf == nullptr || pf->hashes.size() != T)) {
          std::vector<hy4::EngramHash> hashes;
          HashEngramRuns(l, tokens, tok_state, tok_pos, &hashes);
          ApplyEngramHashes(l, il, hashes, T);
        } else if (batch_mode) {
          // Gathered since the pass began, under the layers before this one.
          const auto bt0 = std::chrono::steady_clock::now();
          pf->ready_future.get();
          const auto bt1 = std::chrono::steady_clock::now();
          ApplyEngramPrefetch(l, il, *pf, T);
          if (std::getenv("HY4_DETAIL_TIMING") != nullptr ||
              Hy4FileExists("/tmp/hy4-detail-timing")) {
            const auto bt2 = std::chrono::steady_clock::now();
            const auto ms = [](auto a, auto b) {
              return std::chrono::duration<double, std::milli>(b - a).count();
            };
            std::fprintf(
                stderr,
                "[hy4] engram batch: il=%u io=%.1f wait=%.1f total=%.1f ms "
                "rows=%llu/%llu hits=%llu/%llu reads=%llu bytes=%llu\n",
                il, pf->gather_ms, ms(bt0, bt1), ms(bt0, bt2),
                static_cast<unsigned long long>(pf->stats.unique_rows),
                static_cast<unsigned long long>(pf->stats.requested_rows),
                static_cast<unsigned long long>(pf->stats.cache_hits),
                static_cast<unsigned long long>(pf->stats.unique_rows),
                static_cast<unsigned long long>(pf->stats.read_ops),
                static_cast<unsigned long long>(pf->stats.bytes_read));
          }
          engram_prefetch_[il].reset();
        } else {
          AddEngramBatch(l, il, tokens, start_pos, tree);
          if (ltrace) {
            LogLayerTrace("ltrace-eng", "chunk", trace_u_pos, T, il,
                          b_hc_state_ +
                              static_cast<std::size_t>(trace_row) * hc * hidden,
                          hc * hidden);
          }
        }
      }
      if (!eng_async.active && eng_async.job_cursor < eng_jobs.size() &&
          il == eng_jobs[eng_async.job_cursor].start_il &&
          !eng_jobs[eng_async.job_cursor].start_w2) {
        begin_eng_async(eng_jobs[eng_async.job_cursor].target_il);
      }
      if (prefill_timing) {
        Check(hipDeviceSynchronize(), "prefill engram timing sync");
        pf_engram_ms += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - pf_engram0)
                            .count();
        Check(hipEventRecord(pf_ev[1]), "prefill event 1");
      }

      // Window W1: stage up to 2 slices of the upcoming Engram layer to fly
      // across USB4 RDMA while this layer's Attention executes on the GPU.
      advance_eng_window(2u);

      // Attention hyper-connection.
      const auto pf_attn0 = std::chrono::steady_clock::now();
      const bool hc_fused =
          HcFused() && l.hc_attn_fn.type == GgmlType::kF32 &&
          l.hc_ffn_fn.type == GgmlType::kF32;
      const bool fused_rn_f16 =
          hc_reduce_norm_fused && !NoStep7() && !NoStep7Proj() &&
          up16_enabled_ &&
          (T >= 64u ||
           (!NoStep9() && !NoStep9Hc() && T >= 9u &&
            T <= step31_hc_max_t)) &&
          hidden % 256u == 0u;
      // The mixes of this block came with the previous block's post update.
      if (step9_norm_ready) {
        step9_norm_ready = false;
        attn_mixes_ready = false;
        norm_f16 = (T >= 9u && up16_enabled_ && hidden % 256u == 0u)
                       ? b_norm_f16_
                       : nullptr;
      } else {
        if (attn_mixes_ready) {
          attn_mixes_ready = false;
        } else if (hc_fused) {
          CheckKernel(hy4_hc_norm_mix(b_hc_state_, l.hc_attn_fn.as<float>(),
                                      b_hc_mixes_, T, hc * hidden, 2 * hc,
                                      config_.rms_eps),
                      "batch hc attn norm mix");
        } else {
          CheckKernel(hy4_rms_norm(b_hc_state_, nullptr, b_flat_, T, hc * hidden,
                                   config_.rms_eps),
                      "batch hc attn norm");
          DenseMatmulN(l.hc_attn_fn, b_flat_, b_hc_mixes_, 2 * hc, T,
                       hc * hidden);
        }
        CheckKernel(hy4_hc_mix_batch(b_hc_mixes_, l.hc_attn_scale.as<float>(),
                                     l.hc_attn_base.as<float>(), hc, T,
                                     config_.hc_magnitude, config_.hc_eps,
                                     b_hc_pre_, b_hc_post_),
                    "batch hc attn mix");
        if (fused_rn_f16) {
          norm_f16 = EnsureFp16Buf(&b_norm_f16_, &b_norm_f16_cap_,
                                   static_cast<std::size_t>(T) * hidden);
          CheckKernel(hy4_hc_reduce_norm_f16(b_hc_state_, b_hc_pre_,
                                             l.attn_norm.as<float>(), b_norm_,
                                             b_norm_f16_, hc, hidden, T,
                                             config_.rms_eps),
                      "batch hc attn reduce norm f16");
        } else {
          if (hc_reduce_norm_fused) {
            CheckKernel(hy4_hc_reduce_norm(b_hc_state_, b_hc_pre_,
                                           l.attn_norm.as<float>(), b_norm_, hc,
                                           hidden, T, config_.rms_eps),
                        "batch hc attn reduce norm");
          } else {
            CheckKernel(hy4_hc_reduce_batch(b_hc_state_, b_hc_pre_, hc, hidden, T,
                                            b_cur_),
                        "batch hc attn reduce");
            CheckKernel(hy4_rms_norm(b_cur_, l.attn_norm.as<float>(), b_norm_, T,
                                     hidden, config_.rms_eps),
                        "batch attn norm");
          }
          norm_f16 =
              ConvertFp16Once(b_norm_, &b_norm_f16_, &b_norm_f16_cap_, T, hidden);
        }
      }
      // Step 27: a batched pass may hand the attention gate + wo to the NPU
      // from 256 rows on (the mixed-pipeline threshold) instead of 512, which
      // is what the FP16 heads path makes profitable: the gate then reads the
      // FP16 rows directly.
      const std::uint32_t npu_batch_min_rows =
          Step27BatchHalfEnabled() ? 256u : 512u;
      if (npu_chunk_.policy.enabled && norm_f16 != nullptr &&
          (!batch_mode || (step15_mixed_opt && T >= npu_batch_min_rows))) {
        const std::uint32_t npu_v_dim = l.heads * v_head;
        const std::uint32_t pipe_chunk_rows =
            ArChunkFloats() % hidden == 0 ? ArChunkFloats() / hidden : 0u;
        // `use_half_pipe` below does not exclude a batched pass, so this
        // decision has to match it row for row: with Step 27 on, a batched
        // pass takes the same two-slice NPU enqueue.
        const bool will_half_pipe =
            (!batch_mode || Step27BatchHalfEnabled()) && step7_pipe &&
            !l.dense_ffn && up16_enabled_ &&
            hc_reduce_norm_fused && hc_post_mix_fused && hc_fused &&
            pipe_chunk_rows >= 1024u && T >= 1024u &&
            T <= 2u * pipe_chunk_rows && hidden % 256u == 0u &&
            npu_v_dim % 256u == 0u && l.attn_gate.type == GgmlType::kQ8_0 &&
            l.wo.type == GgmlType::kQ8_0 &&
            l.gate_exps.type == GgmlType::kQ4_K &&
            l.up_exps.type == GgmlType::kQ4_K &&
            (l.down_exps.type == GgmlType::kQ6_K ||
             l.down_exps.type == GgmlType::kQ4_K) &&
            use_wmma && use_f16_experts &&
            std::getenv("HY4_DUMP_BATCH_EXPERT") == nullptr &&
            std::getenv("HY4_DUMP_BATCH_MOE") == nullptr;
        if (will_half_pipe) {
          const std::uint32_t half_t0 = std::min<std::uint32_t>(
              pipe_chunk_rows, ((T + 1u) / 2u + 127u) & ~127u);
          const std::uint32_t half_t1 = T - half_t0;
          npu_chunk_.TryEnqueue(il, 0, /*is_peer=*/false, norm_f16, half_t0);
          npu_chunk_.TryEnqueue(
              il, 1, /*is_peer=*/true,
              static_cast<const __half*>(norm_f16) +
                  static_cast<std::size_t>(half_t0) * hidden,
              half_t1);
        } else if (!SlicedExchangeEligible(T, min_slice_out_rows) &&
                   !nan_check && up16_enabled_ && T >= 128u &&
                   npu_v_dim % 256u == 0u && hidden % 256u == 0u &&
                   l.attn_gate.type == GgmlType::kQ8_0 &&
                   l.wo.type == GgmlType::kQ8_0 &&
                   !Hy4FileExists("/tmp/hy4-no-fused-attn-gate")) {
          const std::uint32_t npu_max_rows =
              (T > 512u && T < 768u) ? 512u : 0u;
          npu_chunk_.TryEnqueue(il, 0, /*is_peer=*/false, norm_f16, T,
                                npu_max_rows);
        }
      }
      norm_q8 = up16_enabled_ ? nullptr
                              : QuantizeOnce(b_norm_, &b_norm_q8t_,
                                             &b_norm_q8t_cap_, T, hidden);

      // Q / KV projections for all T tokens.
      const auto p_q0 = std::chrono::steady_clock::now();
      bool wkv_fused = false;
      bool idx_ik_fused = false;
      const bool can_fuse_idx =
          !NoStep14() && !NoStep14Proj() && l.owns_indexer &&
          std::getenv("HY4_NO_INDEXER") == nullptr;
      const std::uint32_t idx_width = config_.indexer_head_dim;
      if (!expert_timing && T <= 8 && l.wq_a.type == GgmlType::kQ8_0 &&
          l.wkv_a_mqa.type == GgmlType::kQ8_0 &&
          std::getenv("HY4_NO_GEMV_DENSE") == nullptr &&
          !Hy4FileExists("/tmp/hy4-no-gemv-dense")) {
        if (can_fuse_idx && l.indexer_attn_k.type == GgmlType::kQ8_0 &&
            hy4_gemv_triple(static_cast<int>(l.wq_a.type), l.wq_a.data, b_qr_,
                            config_.q_lora_rank, l.wkv_a_mqa.data, b_kv_,
                            kv_width, l.indexer_attn_k.data, b_idx_ik_,
                            idx_width, b_norm_, hidden, T, gemv_scratch_,
                            nullptr) == 0) {
          wkv_fused = true;
          idx_ik_fused = true;
        } else if (hy4_gemv_pair(static_cast<int>(l.wq_a.type), l.wq_a.data,
                                 b_qr_, config_.q_lora_rank, l.wkv_a_mqa.data,
                                 b_kv_, kv_width, b_norm_, hidden, T,
                                 gemv_scratch_, nullptr) == 0) {
          wkv_fused = true;
        }
      }
      if (!wkv_fused && !expert_timing && T >= 9 && T <= 128 &&
          norm_f16 != nullptr && l.wq_a.type == l.wkv_a_mqa.type &&
          (l.wq_a.type == GgmlType::kQ8_0 ||
           l.wq_a.type == GgmlType::kQ4_K ||
           l.wq_a.type == GgmlType::kQ6_K) &&
          config_.q_lora_rank % 16 == 0 && kv_width % 16 == 0 &&
          hidden % 256 == 0 &&
          std::getenv("HY4_NO_F16_DENSE") == nullptr &&
          !Hy4FileExists("/tmp/hy4-no-f16-dense-mid")) {
        const std::uint32_t triple_min_t =
            (!NoStep16() && !NoStep16Triple9()) ? 9u : 17u;
        const std::uint32_t step31_triple_max_t = step31_idx_mid ? 96u : 64u;
        if (can_fuse_idx && T >= triple_min_t && T <= step31_triple_max_t &&
            l.indexer_attn_k.type == l.wq_a.type &&
            config_.q_lora_rank % 64 == 0 && kv_width % 64 == 0 &&
            idx_width % 64 == 0 &&
            hy4_f16_dense_triple(
                static_cast<int>(l.wq_a.type), l.wq_a.data, b_qr_,
                config_.q_lora_rank, l.wkv_a_mqa.data, b_kv_, kv_width,
                l.indexer_attn_k.data, b_idx_ik_, idx_width, norm_f16, T,
                hidden, 1u, nullptr) == 0) {
          wkv_fused = true;
          idx_ik_fused = true;
        } else if (hy4_f16_dense_pair(
                       static_cast<int>(l.wq_a.type), l.wq_a.data, b_qr_,
                       config_.q_lora_rank, l.wkv_a_mqa.data, b_kv_, kv_width,
                       norm_f16, T, hidden, 1u, nullptr) == 0) {
          wkv_fused = true;
        }
      }
      if (!wkv_fused) {
        DenseMatmulN(l.wq_a, b_norm_, b_qr_, config_.q_lora_rank, T, hidden,
                     norm_q8, norm_f16);
      }
      if (expert_timing) {
        ex_sync("proj timing sync");
        p_wqa_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - p_q0)
                        .count();
      }
      const auto p_qb0 = std::chrono::steady_clock::now();
      if (!NoStep7() && !NoStep7Proj() && up16_enabled_ &&
          (T >= 64u ||
           (!NoStep9() && !NoStep9Hc() && T >= 9u &&
            T <= step31_hc_max_t)) &&
          config_.q_lora_rank % 256u == 0u) {
        qr_norm_f16 = EnsureFp16Buf(
            &b_qr_norm_f16_, &b_qr_norm_f16_cap_,
            static_cast<std::size_t>(T) * config_.q_lora_rank);
        CheckKernel(hy4_rms_norm_f16(b_qr_, l.q_a_norm.as<float>(), b_qr_norm_,
                                     b_qr_norm_f16_, T, config_.q_lora_rank,
                                     config_.rms_eps),
                    "batch q_a norm f16");
      } else {
        CheckKernel(hy4_rms_norm(b_qr_, l.q_a_norm.as<float>(), b_qr_norm_, T,
                                 config_.q_lora_rank, config_.rms_eps),
                    "batch q_a norm");
        qr_norm_f16 =
            ConvertFp16Once(b_qr_norm_, &b_qr_norm_f16_, &b_qr_norm_f16_cap_, T,
                            config_.q_lora_rank);
      }
      // Only the indexer's second projection shares this one under W8A8.
      if (!up16_enabled_ && l.owns_indexer) {
        qr_norm_q8 = QuantizeOnce(b_qr_norm_, &b_qr_norm_q8t_,
                                  &b_qr_norm_q8t_cap_, T, config_.q_lora_rank);
      }
      bool idx_iq_fused = false;
      const std::uint32_t idx_q_dim =
          config_.indexer_heads * config_.indexer_head_dim;
      if (can_fuse_idx && !expert_timing && T <= 8 &&
          l.wq_b.type == GgmlType::kQ8_0 &&
          l.indexer_attn_q_b.type == GgmlType::kQ8_0 &&
          layer_q_dim % 32 == 0 &&
          std::getenv("HY4_NO_GEMV_DENSE") == nullptr &&
          !Hy4FileExists("/tmp/hy4-no-gemv-dense") &&
          hy4_gemv_pair(static_cast<int>(l.wq_b.type), l.wq_b.data, b_q_,
                        layer_q_dim, l.indexer_attn_q_b.data, b_idx_iq_,
                        idx_q_dim, b_qr_norm_, config_.q_lora_rank, T,
                        gemv_scratch_, nullptr) == 0) {
        idx_iq_fused = true;
      } else if (can_fuse_idx && !expert_timing && T >= 9 &&
                 T <= (step31_idx_mid ? 128u : 64u) &&
                 qr_norm_f16 != nullptr &&
                 l.wq_b.type == l.indexer_attn_q_b.type &&
                 (l.wq_b.type == GgmlType::kQ8_0 ||
                  l.wq_b.type == GgmlType::kQ4_K ||
                  l.wq_b.type == GgmlType::kQ6_K) &&
                 layer_q_dim % 64 == 0 && idx_q_dim % 64 == 0 &&
                 config_.q_lora_rank % 256 == 0 &&
                 std::getenv("HY4_NO_F16_DENSE") == nullptr &&
                 !Hy4FileExists("/tmp/hy4-no-f16-dense-mid") &&
                 hy4_f16_dense_pair(
                     static_cast<int>(l.wq_b.type), l.wq_b.data, b_q_,
                     layer_q_dim, l.indexer_attn_q_b.data, b_idx_iq_, idx_q_dim,
                     qr_norm_f16, T, config_.q_lora_rank, 1u, nullptr) == 0) {
        idx_iq_fused = true;
      } else {
        DenseMatmulN(l.wq_b, b_qr_norm_, b_q_, layer_q_dim, T,
                     config_.q_lora_rank, qr_norm_q8, qr_norm_f16);
      }
      const bool can_f16_absorb =
          use_f16_absorb && T >= 1 && (T <= 64 || step7_absorb_wide) &&
          l.wk_b.type == GgmlType::kQ8_0 && (nope == 128 || nope == 192) &&
          config_.kv_lora_rank % 64 == 0 && rot > 0 && rot <= 64 &&
          rot % 8 == 0 && config_.key_length_mla == nope + rot;
      const bool fused_packed_absorb =
          can_f16_absorb && (all_text_rope || text_rope_pos0_ok);
      if (!fused_packed_absorb) {
        CheckKernel(hy4_split_q(b_q_, b_q_nope_, b_q_pe_, T, l.heads,
                                config_.key_length_mla, nope, rot),
                    "batch split q");
      }
      if (expert_timing) {
        ex_sync("proj timing sync");
        p_wqb_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - p_qb0)
                        .count();
      }
      const auto p_abs0 = std::chrono::steady_clock::now();
      bool f16_absorb = false;
      if (fused_packed_absorb) {
        if (text_rope_pos0_ok && T > 64u && rot == 64u &&
            hy4_proj_gemm_tiled(T) != 0) {
          f16_absorb =
              hy4_absorb_q_packed_pos0_f16_tiled(
                  b_q_, l.wk_b.data, T, l.heads, nope, config_.kv_lora_rank,
                  rot, text_rope_pos0, config_.RopeThetaFor(il), b_q_abs_half_,
                  nullptr) != 0;
        } else if (text_rope_pos0_ok) {
          f16_absorb =
              hy4_f16_absorb_q_packed_pos0_f16(
                  b_q_, l.wk_b.data, T, l.heads, nope, config_.kv_lora_rank,
                  rot, text_rope_pos0, config_.RopeThetaFor(il), b_q_abs_half_,
                  nullptr) == 0;
        } else {
          f16_absorb =
              hy4_f16_absorb_q_packed_f16(
                  b_q_, l.wk_b.data, T, l.heads, nope, config_.kv_lora_rank,
                  rot, b_rope_pos_, config_.RopeThetaFor(il), b_q_abs_half_,
                  nullptr) == 0;
        }
        if (!f16_absorb) {
          CheckKernel(hy4_split_q(b_q_, b_q_nope_, b_q_pe_, T, l.heads,
                                  config_.key_length_mla, nope, rot),
                      "batch split q");
        }
      }
      if (!f16_absorb) {
        if (tree_mode || batch_tree_mode) {
          CheckKernel(hy4_rope_pairs_pos(b_q_pe_, b_rope_pos_, T, l.heads, rot,
                                         config_.RopeThetaFor(il)),
                      "tree q rope");
        } else if (batch_mode) {
          for (const auto& run : state_runs) {
            const std::uint32_t begin = run[0];
            const std::uint32_t rows = run[1] - begin;
            const State& s = *batch_states_[run[2]];
            ApplyRopePairs(
                s, b_q_pe_ + static_cast<std::size_t>(begin) * l.heads * rot,
                rows, l.heads, rot, tok_pos[begin], config_.RopeThetaFor(il),
                "batch q rope");
          }
        } else {
          ApplyRopePairs(*current_, b_q_pe_, T, l.heads, rot, start_pos,
                         config_.RopeThetaFor(il), "batch q rope");
        }
        f16_absorb =
            can_f16_absorb &&
            hy4_f16_absorb_q_f16(b_q_nope_, b_q_pe_, l.wk_b.data, T, l.heads,
                                 nope, config_.kv_lora_rank, rot,
                                 b_q_abs_half_, nullptr) == 0;
      }
      if (!f16_absorb) {
        if (use_fused_attn && hy4_proj_gemm_tiled(T) != 0) {
          // The fused attention reads the absorbed query as F16: the tiled
          // projection writes it as F16 itself.
          CheckKernel(hy4_absorb_q_f16(b_q_nope_, b_q_pe_, l.wk_b.data, T,
                                       l.heads, nope, config_.kv_lora_rank, rot,
                                       b_q_abs_half_),
                      "batch absorb q f16");
        } else {
          CheckKernel(hy4_absorb_q(b_q_nope_, b_q_pe_, l.wk_b.data, T, l.heads,
                                   nope, config_.kv_lora_rank, rot, b_q_abs_),
                      "batch absorb q");
        }
        if ((use_fused_attn && hy4_proj_gemm_tiled(T) == 0) ||
            (!use_fused_attn && (batch_mode || tree_mode))) {
          CheckKernel(hy4_f32_to_f16_flat(
                          b_q_abs_, b_q_abs_half_,
                          static_cast<std::uint64_t>(T) * l.heads * kv_width),
                      "batch q f16");
        }
      }
      if (nan_check) {
        const std::uint32_t rows = NanProbeRows(T, il, 13);
        const std::size_t first = static_cast<std::size_t>(T - rows);
        const std::size_t width = static_cast<std::size_t>(l.heads) * kv_width;
        if (use_fused_attn) {
          NanProbeHalf(il * kNanProbes + 13, b_q_abs_half_ + first * width,
                       static_cast<std::uint32_t>(rows * width));
          Check(hipMemcpyAsync(
                    row_q_ + static_cast<std::size_t>(il) * archive_heads_ *
                                  kv_width,
                    b_q_abs_half_ + static_cast<std::size_t>(T - 1) * width,
                    width * sizeof(__half),
                    hipMemcpyDeviceToDevice, nullptr),
                "row query archive");
        } else {
          NanProbe(il * kNanProbes + 13, b_q_abs_ + first * width,
                   static_cast<std::uint32_t>(rows * width));
        }
      }
      if (expert_timing) {
        ex_sync("proj timing sync");
        p_abs_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - p_abs0)
                        .count();
        p_q_ms += std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - p_q0)
                      .count();
      }
      const auto p_kv0 = std::chrono::steady_clock::now();
      if (!wkv_fused) {
        DenseMatmulN(l.wkv_a_mqa, b_norm_, b_kv_, kv_width, T, hidden, norm_q8,
                     norm_f16);
      }
      const std::uint32_t cache_rows = l.is_swa ? SwaRows() : context_;
      if (tree_mode) {
        if (LayerUsesQ8Kv(il)) {
          // `hy4_kv_store_q8kv_pos` takes the cache before the per-token
          // positions; `b_rope_pos_` holds the same 32-bit values as needed.
          CheckKernel(hy4_kv_store_q8kv_pos(
                          b_kv_, l.kv_a_norm.as<float>(),
                          current_->kv_cache[il],
                          reinterpret_cast<const std::int32_t*>(b_rope_pos_),
                          T, kv_width, config_.kv_lora_rank, rot, start_pos,
                          l.is_swa ? cache_rows : 0,
                          config_.RopeThetaFor(il), config_.rms_eps),
                      "tree kv store");
        } else {
          CheckKernel(hy4_kv_store_ring_f16_pos(
                          b_kv_, l.kv_a_norm.as<float>(), b_rope_pos_,
                          current_->kv_cache[il], T, kv_width,
                          config_.kv_lora_rank, rot, start_pos,
                          l.is_swa ? cache_rows : 0, config_.RopeThetaFor(il),
                          config_.rms_eps),
                      "tree kv store");
        }
      } else if (batch_mode) {
        if (batch_kv_dev != nullptr && all_text_rope) {
          CheckKernel(
              (LayerUsesQ8Kv(il) ? hy4_kv_store_q8kv_multi
                                 : hy4_kv_store_ring_f16_multi)(
                  b_kv_, l.kv_a_norm.as<float>(),
                  batch_kv_dev->kv_by_layer[il], batch_kv_dev->tok_state,
                  batch_kv_dev->q_pos, batch_kv_dev->rope_pos, T, kv_width,
                  config_.kv_lora_rank, rot, l.is_swa ? cache_rows : 0,
                  config_.RopeThetaFor(il), config_.rms_eps),
              "batch kv store multi");
        } else if (batch_tree_mode) {
          for (std::size_t s = 0; s < batch_states_.size(); ++s) {
            const std::uint32_t begin = batch_tree_runs_[s][0];
            const std::uint32_t rows = batch_tree_runs_[s][1] - begin;
            State& st_s = *batch_states_[s];
            const std::uint32_t sp = batch_tree_start_pos_[s];
            if (LayerUsesQ8Kv(il)) {
              CheckKernel(
                  hy4_kv_store_q8kv_pos(
                      b_kv_ + static_cast<std::size_t>(begin) * kv_width,
                      l.kv_a_norm.as<float>(), st_s.kv_cache[il],
                      reinterpret_cast<const std::int32_t*>(b_rope_pos_ + begin),
                      rows, kv_width, config_.kv_lora_rank, rot, sp,
                      l.is_swa ? cache_rows : 0, config_.RopeThetaFor(il),
                      config_.rms_eps),
                  "batch tree kv store q8");
            } else {
              CheckKernel(
                  hy4_kv_store_ring_f16_pos(
                      b_kv_ + static_cast<std::size_t>(begin) * kv_width,
                      l.kv_a_norm.as<float>(), b_rope_pos_ + begin,
                      st_s.kv_cache[il], rows, kv_width, config_.kv_lora_rank,
                      rot, sp, l.is_swa ? cache_rows : 0,
                      config_.RopeThetaFor(il), config_.rms_eps),
                  "batch tree kv store f16");
            }
          }
        } else {
          for (const auto& run : state_runs) {
            const std::uint32_t begin = run[0];
            const std::uint32_t rows = run[1] - begin;
            State& s = *batch_states_[run[2]];
            StoreKvRows(s, il, b_kv_ + static_cast<std::size_t>(begin) * kv_width,
                        l.kv_a_norm.as<float>(), s.kv_cache[il], rows, kv_width,
                        config_.kv_lora_rank, rot, tok_pos[begin],
                        tok_pos[begin], l.is_swa ? cache_rows : 0,
                        config_.RopeThetaFor(il), config_.rms_eps,
                        "batch kv store");
          }
        }
      } else {
        StoreKvRows(*current_, il, b_kv_, l.kv_a_norm.as<float>(),
                    current_->kv_cache[il], T, kv_width, config_.kv_lora_rank,
                    rot, start_pos, start_pos, l.is_swa ? cache_rows : 0,
                    config_.RopeThetaFor(il), config_.rms_eps,
                    "batch kv store");
      }
      if (expert_timing) {
        ex_sync("proj timing sync");
        p_kv_ms += std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - p_kv0)
                       .count();
      }
      if (prefill_timing) {
        Check(hipEventRecord(pf_ev[2]), "prefill event 2");
      }

      const auto p_attn0 = std::chrono::steady_clock::now();
      const bool decode_heads_half_eligible =
          !NoStep16() && !NoStep16HeadsF16() && !nan_check &&
          !Hy4DumpBatchLayers() && !SlicedExchangeEligible(T, min_slice_out_rows) &&
          use_fused_attn && T >= 2u &&
          T <= (step31_heads_f16_mid ? 127u : 64u) &&
          l.wv_b.type == GgmlType::kQ8_0 && v_head % 16u == 0u &&
          config_.kv_lora_rank % 256u == 0u &&
          std::getenv("HY4_NO_WV_Q8") == nullptr &&
          !Hy4FileExists("/tmp/hy4-no-wv-q8");
      // Step 27: the same FP16 attention-heads path for a batched pass wide
      // enough to amortise the FP32 write (`T >= 128`). It is exact because
      // every attention kernel writes the row's heads through an identical
      // FP32 -> FP16 rounding either way and the projection below then reads
      // them as FP16 (`hy4_apply_wv_f16_in_half`, i.e. the `heads_is_half`
      // branch the single-stream prompt path already uses at the same T).
      //
      // `layer_heads_half` is a whole-layer property: a layer takes this path
      // only when EVERY attention launch of that layer covers its rows with
      // the `_out_half` kernel, so each launch site below pairs its FP32 call
      // with an FP16 one (the `_out_half` kernels take `void*` where the FP32
      // ones take `float*`, hence one call per branch and no shared lambda).
      // A half layer's row `r` sits at `reinterpret_cast<__half*>(`
      // `b_attn_heads_) + r * l.heads * kv_lora_rank`.
      const bool batch_heads_half_eligible =
          batch_mode && Step27BatchHalfEnabled() && !nan_check &&
          !Hy4DumpBatchLayers() &&
          !SlicedExchangeEligible(T, min_slice_out_rows) && use_fused_attn &&
          up16_enabled_ && T >= 128u && !NoStep7() && !NoStep7Proj() &&
          !Hy4FileExists("/tmp/hy4-no-wv-f16") &&
          !Hy4FileExists("/tmp/hy4-no-fused-attn-gate") &&
          l.wv_b.type == GgmlType::kQ8_0 &&
          l.attn_gate.type == GgmlType::kQ8_0 &&
          l.wo.type == GgmlType::kQ8_0 && layer_v_dim % 256u == 0u &&
          hidden % 256u == 0u && config_.kv_lora_rank % 256u == 0u &&
          v_head % 16u == 0u;
      // Every row of every launched kernel of this layer goes through
      // `_out_half`, so the projection reads FP16 heads from the start.
      bool layer_heads_half = batch_heads_half_eligible;
      if (nan_check) {
        const std::uint32_t norm_rows = NanProbeRows(T, il, 9);
        NanProbe(il * kNanProbes + 9,
                 b_norm_ + static_cast<std::size_t>(T - norm_rows) * hidden,
                 norm_rows * hidden);
        const std::uint32_t mix_rows = NanProbeRows(T, il, 14);
        NanProbe(il * kNanProbes + 14,
                 b_hc_mixes_ + static_cast<std::size_t>(T - mix_rows) * 2 * hc,
                 mix_rows * 2 * hc);
        Check(hipMemcpyAsync(row_norm_ + static_cast<std::size_t>(il) * hidden,
                             b_norm_ + static_cast<std::size_t>(T - 1) * hidden,
                             hidden * sizeof(float),
                             hipMemcpyDeviceToDevice, nullptr),
              "row norm archive");
      }
      if (l.owns_indexer && std::getenv("HY4_NO_INDEXER") == nullptr) {
        hipEvent_t idx_ev[4] = {};
        bool idx_ev_split = false;
        if (prefill_timing) {
          for (auto& ev : idx_ev) {
            Check(hipEventCreate(&ev), "indexer timing event");
          }
          Check(hipEventRecord(idx_ev[0]), "indexer timing event 0");
        }
        const std::uint32_t width = config_.indexer_head_dim;
        const std::uint32_t indexer_heads = config_.indexer_heads;
        const std::uint32_t kpool = config_.indexer_kpool;
        const float theta = config_.RopeThetaFor(il);
        IndexerState& st = current_->indexers[il];
        if (!idx_ik_fused) {
          DenseMatmulN(l.indexer_attn_k, b_norm_, b_idx_ik_, width, T, hidden,
                       norm_q8, norm_f16);
        }
        std::size_t tree_off = 0u;
        if (tree_mode) {
          if (idx_ord >= tree_idx_layers_) {
            throw std::runtime_error("tree indexer ordinal out of range");
          }
          tree_off =
              static_cast<std::size_t>(idx_ord) * kMaxTreeNodes * width;
        }
        const bool idx_kv_fused =
            !NoStep9() && !NoStep9Idx() && width == 128u &&
            l.indexer_kpool_value.type == GgmlType::kQ8_0 &&
            l.indexer_kpool_gate.type == GgmlType::kQ8_0;
        if (idx_kv_fused) {
          CheckKernel(hy4_indexer_kv_fused_q8(
                          b_idx_ik_, l.indexer_k_norm.as<float>(),
                          l.indexer_kpool_value.data, l.indexer_kpool_gate.data,
                          b_idx_iv_, b_idx_ig_,
                          tree_mode ? (tree_idx_iv_ + tree_off) : nullptr,
                          tree_mode ? (tree_idx_ig_ + tree_off) : nullptr, T,
                          width, config_.rms_eps),
                      "batch indexer kv fused q8");
        } else {
          CheckKernel(hy4_rms_norm(b_idx_ik_, l.indexer_k_norm.as<float>(),
                                   b_idx_ik_, T, width, config_.rms_eps),
                      "batch indexer k norm");
          DenseMatmulN(l.indexer_kpool_value, b_idx_ik_, b_idx_iv_, width, T,
                       width);
          DenseMatmulN(l.indexer_kpool_gate, b_idx_ik_, b_idx_ig_, width, T,
                       width);
        }
        if (!idx_iq_fused) {
          DenseMatmulN(l.indexer_attn_q_b, b_qr_norm_, b_idx_iq_,
                       indexer_heads * width, T, config_.q_lora_rank,
                       qr_norm_q8, qr_norm_f16);
        }
        DenseMatmulN(l.indexer_proj, b_norm_, b_idx_weights_, indexer_heads, T,
                     hidden, norm_q8, norm_f16);
        const std::uint32_t max_pools = std::max<std::uint32_t>(
            1, config_.indexer_top_k / kpool -
                   (config_.indexer_select_tail ? 1U : 0U));
        const std::uint32_t mask_cells =
            std::max<std::uint32_t>(1,
                                    config_.indexer_top_k / kpool -
                                        (config_.indexer_select_tail ? 1U : 0U)) *
                kpool +
            kpool;
        if (tree_mode) {
          if (!idx_kv_fused) {
            Check(hipMemcpyAsync(tree_idx_iv_ + tree_off, b_idx_iv_,
                                 static_cast<std::size_t>(T) * width *
                                     sizeof(float),
                                 hipMemcpyDeviceToDevice, nullptr),
                  "tree idx iv copy");
            Check(hipMemcpyAsync(tree_idx_ig_ + tree_off, b_idx_ig_,
                                 static_cast<std::size_t>(T) * width *
                                     sizeof(float),
                                 hipMemcpyDeviceToDevice, nullptr),
                  "tree idx ig copy");
          }
          if (st.pool_count != tree_old_pool_count) {
            throw std::runtime_error("tree indexer pool_count mismatch");
          }
          bool any_sparse = false;
          for (std::uint32_t u = 0u; u < T; ++u) {
            if (tree_meta_host.tok_pos[u] >= mask_cells) {
              any_sparse = true;
              break;
            }
          }
          if (any_sparse && st.pool_f16 != nullptr && st.pool_norm != nullptr &&
              width == 128u) {
            SyncIndexerPoolF16(st, tree_old_pool_count, width);
            CheckKernel(
                hy4_indexer_tree_prep(
                    b_idx_iv_, b_idx_ig_, b_idx_iq_,
                    l.indexer_kpool_ape.as<float>(),
                    l.indexer_kpool_norm.as<float>(), st.iv, st.ig,
                    st.pool +
                        static_cast<std::size_t>(tree_old_pool_count) * width,
                    st.pool_f16 +
                        static_cast<std::size_t>(tree_old_pool_count) * width,
                    st.pool_norm + tree_old_pool_count, tree_meta_dev_, T,
                    n_tree_pools, tree_old_pool_count, indexer_heads, kpool,
                    width, rot, theta, config_.rms_eps),
                "tree indexer prep");
            if (prefill_timing) {
              Check(hipEventRecord(idx_ev[1]), "indexer timing event 1");
            }
            const std::uint32_t total_pools =
                tree_old_pool_count + n_tree_pools;
            const std::uint32_t pool_stride = (total_pools + 7u) & ~7u;
            idx_alloc_ms += EnsureIndexerScores(
                static_cast<std::size_t>(T) * pool_stride * sizeof(float));
            CheckKernel(
                hy4_indexer_tree_select_f16pool(
                    b_idx_iq_, b_idx_weights_, st.pool, st.pool_f16,
                    st.pool_norm, tree_meta_dev_, T, tree_old_pool_count,
                    n_tree_pools, pool_stride, indexer_heads, width,
                    1.0F / std::sqrt(static_cast<float>(width * indexer_heads)),
                    max_pools, config_.indexer_top_k, kpool, mask_cells,
                    b_idx_scores_batch_, b_idx_selected_batch_, b_mask_cells_),
                "tree indexer select");
            if (prefill_timing) {
              Check(hipEventRecord(idx_ev[2]), "indexer timing event 2");
              idx_ev_split = true;
            }
            if (DflyTapSlot(il) >= 0 && !current_->dfly_taps.empty()) {
              bool all_sel = !NoStep9() && !NoStep9Idx() && T > 0u;
              if (all_sel) {
                for (std::uint32_t u = 0u; u < T; ++u) {
                  if (tree_meta_host.tok_pos[u] < mask_cells) {
                    all_sel = false;
                    break;
                  }
                }
              }
              if (all_sel) {
                CaptureDflySelectionRun(*current_, il, b_mask_cells_, mask_cells,
                                        0u, T);
              } else {
                for (std::uint32_t u = 0u; u < T; ++u) {
                  const bool has_sel = tree_meta_host.tok_pos[u] >= mask_cells;
                  CaptureDflySelectionRow(
                      *current_, il,
                      b_mask_cells_ + static_cast<std::size_t>(u) * mask_cells,
                      has_sel, u);
                }
              }
              current_->dfly_tap_base = 0u;
              current_->dfly_tap_rows = T;
              current_->dfly_tap_row = 0u;
            }
          } else {
            if (any_sparse) {
              throw std::runtime_error(
                  "tree indexer requires f16pool and width=128");
            }
            if (prefill_timing) {
              Check(hipEventRecord(idx_ev[1]), "indexer timing event 1");
              Check(hipEventRecord(idx_ev[2]), "indexer timing event 2");
              idx_ev_split = true;
            }
            current_->dfly_tap_rows = 0u;
          }
          const float mla_scale =
              1.0F / std::sqrt(static_cast<float>(config_.key_length_mla));
          if (decode_heads_half_eligible) {
            CheckKernel(
                (LayerUsesQ8Kv(il) ? hy4_mla_prefill_tree_q8kv_out_half
                                   : hy4_mla_prefill_tree_f16_out_half)(
                    b_q_abs_half_, current_->kv_cache[il], tree_q_pos_dev_,
                    tree_anc_dev_, static_cast<std::int32_t>(start_pos),
                    context_, 0, 0, any_sparse ? b_mask_cells_ : nullptr,
                    mask_cells, l.attn_sinks.as<float>(), mla_scale,
                    b_attn_heads_, T, l.heads, kv_width, config_.kv_lora_rank),
                "tree mla prefill out_half");
            layer_heads_half = true;
          } else {
            CheckKernel(
                (LayerUsesQ8Kv(il) ? hy4_mla_prefill_tree_q8kv
                                   : hy4_mla_prefill_tree_f16)(
                    b_q_abs_half_, current_->kv_cache[il], tree_q_pos_dev_,
                    tree_anc_dev_, static_cast<std::int32_t>(start_pos),
                    context_, 0, 0, any_sparse ? b_mask_cells_ : nullptr,
                    mask_cells, l.attn_sinks.as<float>(), mla_scale,
                    b_attn_heads_, T, l.heads, kv_width, config_.kv_lora_rank),
                "tree mla prefill");
          }
        } else if (batch_tree_mode) {
          if (idx_ord >= tree_idx_layers_) {
            throw std::runtime_error("batch tree indexer ordinal out of range");
          }
          const float mla_scale =
              1.0F / std::sqrt(static_cast<float>(config_.key_length_mla));
          const float idx_wscale =
              1.0F / std::sqrt(static_cast<float>(width * indexer_heads));
          // Step 29 Track 3: stage every session's iv/ig rows for this layer in
          // TWO contiguous copies, laid out `(layer, pass row)` exactly as the
          // fused commit reads them. The buffer already has the capacity:
          // kMaxBatchTreeSessions * kMaxTreeNodes == 96 == kMaxBatchVerifyRows.
          const bool fused_tree =
              batch_tree_fused_base && !LayerUsesQ8Kv(il);
          if (fused_tree) {
            const std::size_t fused_off =
                static_cast<std::size_t>(idx_ord) * kMaxBatchVerifyRows * width;
            Check(hipMemcpyAsync(
                      batch_tree_idx_iv_ + fused_off, b_idx_iv_,
                      static_cast<std::size_t>(T) * width * sizeof(float),
                      hipMemcpyDeviceToDevice, nullptr),
                  "batch tree idx iv batch copy");
            Check(hipMemcpyAsync(
                      batch_tree_idx_ig_ + fused_off, b_idx_ig_,
                      static_cast<std::size_t>(T) * width * sizeof(float),
                      hipMemcpyDeviceToDevice, nullptr),
                  "batch tree idx ig batch copy");
            batch_tree_fused_idx_layout_ = true;
          }
          // Step 29 Track 3: the fused launch needs the whole pass's sparse
          // mask and a bound on the key positions it may read.
          bool any_sparse_batch = false;
          std::uint32_t max_pos_batch = 0u;
          for (std::size_t s = 0; s < batch_states_.size(); ++s) {
            const std::uint32_t begin = batch_tree_runs_[s][0];
            const std::uint32_t m_s = batch_tree_runs_[s][1] - begin;
            const std::uint32_t sp = batch_tree_start_pos_[s];
            const std::uint32_t old_pc = batch_tree_old_pools[s];
            const std::uint32_t n_tp = batch_tree_new_pools[s];
            State& st_s = *batch_states_[s];
            IndexerState& ix = st_s.indexers[il];
            const std::size_t s_tree_off =
                (s * tree_idx_layers_ + idx_ord) * kMaxTreeNodes * width;
            // Step 29 Track 3: the contiguous staging above already covers
            // every session's rows for the fused path.
            if (!fused_tree) {
              Check(hipMemcpyAsync(
                        batch_tree_idx_iv_ + s_tree_off,
                        b_idx_iv_ + static_cast<std::size_t>(begin) * width,
                        static_cast<std::size_t>(m_s) * width * sizeof(float),
                        hipMemcpyDeviceToDevice, nullptr),
                    "batch tree idx iv copy");
              Check(hipMemcpyAsync(
                        batch_tree_idx_ig_ + s_tree_off,
                        b_idx_ig_ + static_cast<std::size_t>(begin) * width,
                        static_cast<std::size_t>(m_s) * width * sizeof(float),
                        hipMemcpyDeviceToDevice, nullptr),
                    "batch tree idx ig copy");
            }
            if (ix.pool_count != old_pc) {
              throw std::runtime_error(
                  "batch tree indexer pool_count mismatch");
            }
            const Hy4IdxTreeMeta& meta_s = batch_tree_meta_host[s];
            bool any_sparse_s = false;
            for (std::uint32_t u = 0u; u < m_s; ++u) {
              if (meta_s.tok_pos[u] >= mask_cells) {
                any_sparse_s = true;
                break;
              }
            }
            // Step 29 Track 3: the pass-wide mask flag and the highest key
            // position any row of any session reaches.
            any_sparse_batch = any_sparse_batch || any_sparse_s;
            for (std::uint32_t u = 0u; u < m_s; ++u) {
              max_pos_batch = std::max(max_pos_batch, meta_s.tok_pos[u]);
            }
            if (any_sparse_s && ix.pool_f16 != nullptr &&
                ix.pool_norm != nullptr && width == 128u) {
              SyncIndexerPoolF16(ix, old_pc, width);
              CheckKernel(
                  hy4_indexer_tree_prep(
                      b_idx_iv_ + static_cast<std::size_t>(begin) * width,
                      b_idx_ig_ + static_cast<std::size_t>(begin) * width,
                      b_idx_iq_ + static_cast<std::size_t>(begin) *
                                      indexer_heads * width,
                      l.indexer_kpool_ape.as<float>(),
                      l.indexer_kpool_norm.as<float>(), ix.iv, ix.ig,
                      ix.pool + static_cast<std::size_t>(old_pc) * width,
                      ix.pool_f16 + static_cast<std::size_t>(old_pc) * width,
                      ix.pool_norm + old_pc, batch_tree_meta_dev_ + s, m_s,
                      n_tp, old_pc, indexer_heads, kpool, width, rot, theta,
                      config_.rms_eps),
                  "batch tree indexer prep");
              const std::uint32_t total_pools = old_pc + n_tp;
              const std::uint32_t pool_stride = (total_pools + 7u) & ~7u;
              idx_alloc_ms += EnsureIndexerScores(
                  static_cast<std::size_t>(m_s) * pool_stride * sizeof(float));
              CheckKernel(
                  hy4_indexer_tree_select_f16pool(
                      b_idx_iq_ + static_cast<std::size_t>(begin) *
                                      indexer_heads * width,
                      b_idx_weights_ +
                          static_cast<std::size_t>(begin) * indexer_heads,
                      ix.pool, ix.pool_f16, ix.pool_norm,
                      batch_tree_meta_dev_ + s, m_s, old_pc, n_tp, pool_stride,
                      indexer_heads, width, idx_wscale, max_pools,
                      config_.indexer_top_k, kpool, mask_cells,
                      b_idx_scores_batch_, b_idx_selected_batch_,
                      b_mask_cells_ +
                          static_cast<std::size_t>(begin) * mask_cells),
                  "batch tree indexer select");
              if (DflyTapSlot(il) >= 0 && !st_s.dfly_taps.empty()) {
                bool all_sel = !NoStep9() && !NoStep9Idx() && m_s > 0u;
                if (all_sel) {
                  for (std::uint32_t u = 0u; u < m_s; ++u) {
                    if (meta_s.tok_pos[u] < mask_cells) {
                      all_sel = false;
                      break;
                    }
                  }
                }
                if (all_sel) {
                  CaptureDflySelectionRun(
                      st_s, il,
                      b_mask_cells_ +
                          static_cast<std::size_t>(begin) * mask_cells,
                      mask_cells, 0u, m_s);
                } else {
                  for (std::uint32_t u = 0u; u < m_s; ++u) {
                    const bool has_sel = meta_s.tok_pos[u] >= mask_cells;
                    CaptureDflySelectionRow(
                        st_s, il,
                        b_mask_cells_ +
                            static_cast<std::size_t>(begin + u) * mask_cells,
                        has_sel, u);
                  }
                }
                st_s.dfly_tap_base = 0u;
                st_s.dfly_tap_rows = m_s;
                st_s.dfly_tap_row = 0u;
              }
            } else {
              if (any_sparse_s) {
                throw std::runtime_error(
                    "batch tree indexer requires f16pool and width=128");
              }
              st_s.dfly_tap_rows = 0u;
            }
            // Step 29 Track 3: the fused path launches once after this loop.
            if (fused_tree) {
            } else if (decode_heads_half_eligible) {
              CheckKernel(
                  (LayerUsesQ8Kv(il) ? hy4_mla_prefill_tree_q8kv_out_half
                                     : hy4_mla_prefill_tree_f16_out_half)(
                      b_q_abs_half_ +
                          static_cast<std::size_t>(begin) * l.heads * kv_width,
                      st_s.kv_cache[il], batch_tree_q_pos_dev_ + begin,
                      batch_tree_anc_dev_ + begin,
                      static_cast<std::int32_t>(sp), context_, 0, 0,
                      any_sparse_s
                          ? (b_mask_cells_ +
                             static_cast<std::size_t>(begin) * mask_cells)
                          : nullptr,
                      mask_cells, l.attn_sinks.as<float>(), mla_scale,
                      static_cast<void*>(
                          reinterpret_cast<__half*>(b_attn_heads_) +
                          static_cast<std::size_t>(begin) * l.heads *
                              config_.kv_lora_rank),
                      m_s, l.heads, kv_width, config_.kv_lora_rank),
                  "batch tree mla prefill out_half");
              layer_heads_half = true;
            } else {
              CheckKernel(
                  (LayerUsesQ8Kv(il) ? hy4_mla_prefill_tree_q8kv
                                     : hy4_mla_prefill_tree_f16)(
                      b_q_abs_half_ +
                          static_cast<std::size_t>(begin) * l.heads * kv_width,
                      st_s.kv_cache[il], batch_tree_q_pos_dev_ + begin,
                      batch_tree_anc_dev_ + begin,
                      static_cast<std::int32_t>(sp), context_, 0, 0,
                      any_sparse_s
                          ? (b_mask_cells_ +
                             static_cast<std::size_t>(begin) * mask_cells)
                          : nullptr,
                      mask_cells, l.attn_sinks.as<float>(), mla_scale,
                      b_attn_heads_ + static_cast<std::size_t>(begin) *
                                          l.heads * config_.kv_lora_rank,
                      m_s, l.heads, kv_width, config_.kv_lora_rank),
                  "batch tree mla prefill");
            }
          }
          // Step 29 Track 3: ONE fused multi-session tree attention over the
          // whole pass. It reads the per-session KV pointers, row state ids
          // and tree windows from the device tables, so rank 0's row plan is
          // the same arithmetic the per-session launches ran.
          if (fused_tree) {
            const std::uint32_t max_keys_hint =
                any_sparse_batch
                    ? mask_cells
                    : std::min<std::uint32_t>(mask_cells,
                                              max_pos_batch + 1u);
            if (decode_heads_half_eligible) {
              CheckKernel(
                  hy4_mla_prefill_tree_multi_f16_out_half(
                      b_q_abs_half_,
                      const_cast<const void* const*>(
                          batch_kv_dev->kv_by_layer[il]),
                      batch_kv_dev->tok_state, batch_tree_q_pos_dev_,
                      batch_tree_anc_dev_, batch_kv_dev->tree_base_by_state,
                      batch_kv_dev->tree_end_by_state, context_, 0, 0,
                      any_sparse_batch ? b_mask_cells_ : nullptr, mask_cells,
                      l.attn_sinks.as<float>(), mla_scale,
                      static_cast<void*>(b_attn_heads_), T, l.heads, kv_width,
                      config_.kv_lora_rank, max_keys_hint),
                  "batch tree mla prefill multi out_half");
              layer_heads_half = true;
            } else {
              CheckKernel(
                  hy4_mla_prefill_tree_multi_f16(
                      b_q_abs_half_,
                      const_cast<const void* const*>(
                          batch_kv_dev->kv_by_layer[il]),
                      batch_kv_dev->tok_state, batch_tree_q_pos_dev_,
                      batch_tree_anc_dev_, batch_kv_dev->tree_base_by_state,
                      batch_kv_dev->tree_end_by_state, context_, 0, 0,
                      any_sparse_batch ? b_mask_cells_ : nullptr, mask_cells,
                      l.attn_sinks.as<float>(), mla_scale, b_attn_heads_, T,
                      l.heads, kv_width, config_.kv_lora_rank, max_keys_hint),
                  "batch tree mla prefill multi");
            }
          }
        } else if (batch_mode) {
          // Per-run indexer state and attention. The dense/MoE work above is
          // shared by the whole batch; only the session-local pool, selection
          // and KV read stay per state. A run of consecutive rows of one state
          // (a prompt slice in a mixed pass) runs those the way a plain prefill
          // chunk runs them: one store, one pool launch, one selection and one
          // fused attention over the run instead of one of each per row. Short
          // runs (a batched decode, a verify block) keep the per-token code, so
          // their arithmetic is untouched.
          const float mla_scale =
              1.0F / std::sqrt(static_cast<float>(config_.key_length_mla));
          const std::uint32_t ring_rows = IndexerRingRows();
          // A run takes the fused path at or above this many rows. The default
          // (8) was chosen for prompt slices; a verify block of a block-6
          // drafter has 6 rows and fell to the per-token code. HY4_LONG_RUN_ROWS
          // and /tmp/hy4-long-run-rows adjust it for measurement.
          if (long_run_rows_ == 0) {
            long_run_rows_ = 8;
            if (const char* v = std::getenv("HY4_LONG_RUN_ROWS")) {
              const int parsed = std::atoi(v);
              if (parsed >= 1 && parsed <= 64)
                long_run_rows_ = static_cast<std::uint32_t>(parsed);
            }
          }
          std::uint32_t long_run_rows = long_run_rows_;
          if (std::FILE* f = std::fopen("/tmp/hy4-long-run-rows", "r")) {
            unsigned value = 0;
            if (std::fscanf(f, "%u", &value) == 1 && value >= 1 && value <= 64)
              long_run_rows = value;
            std::fclose(f);
          }
          const auto long_run = [&](const std::array<std::uint32_t, 3>& run) {
            return use_fused_attn && run[1] - run[0] >= long_run_rows;
          };
          std::vector<std::uint32_t> batch_pool_counts;
          std::vector<std::uint32_t> batch_cell_counts;
          std::vector<std::uint32_t> tap_rows(batch_states_.size(), 0);
          bool can_multi_idx =
              use_idx_multi && state_runs.size() >= 2 &&
              state_runs.size() <= kBatchMetaMaxStates &&
              T <= kBatchMetaMaxTokens &&
              batch_states_.size() <= kBatchMetaMaxStates;
          if (can_multi_idx) {
            std::uint64_t seen_states = 0;
            for (const auto& run : state_runs) {
              const std::uint32_t sidx = run[2];
              const std::uint32_t begin = run[0];
              const std::uint32_t rows = run[1] - begin;
              if (sidx >= kBatchMetaMaxStates ||
                  ((seen_states >> sidx) & 1ull) != 0 || rows == 0 ||
                  rows > ring_rows || tok_pos[begin] < mask_cells ||
                  batch_states_[sidx]->indexers[il].pool_count == 0) {
                can_multi_idx = false;
                break;
              }
              seen_states |= (1ull << sidx);
            }
          }
          if (can_multi_idx) {
            EnsureBatchMeta();
            const std::size_t meta_idx =
                static_cast<std::size_t>(batch_meta_slot_) * run_layers_ + il;
            BatchLayerMeta& hmeta = batch_meta_host_[meta_idx];
            BatchLayerMeta* dmeta = &batch_meta_dev_[meta_idx];
            bool any_vision = false;
            bool all_have_f16pool = step5b_idx_f16pool_ && width == 128u;
            for (const auto& run : state_runs) {
              const State& s = *batch_states_[run[2]];
              if (s.HasVisionRope()) any_vision = true;
              const IndexerState& st = s.indexers[il];
              if (st.pool_f16 == nullptr || st.pool_norm == nullptr) {
                all_have_f16pool = false;
              }
            }
            const bool use_f16pool = all_have_f16pool;
            const bool batch_prep = step5b_idx_prep_opt_ && !any_vision;
            std::uint32_t max_pool_count = 0;
            std::uint32_t max_rows = 0;
            std::uint32_t max_new_pools = 0;
            for (std::uint32_t r = 0; r < state_runs.size(); ++r) {
              const std::uint32_t begin = state_runs[r][0];
              const std::uint32_t end = state_runs[r][1];
              const std::uint32_t sidx = state_runs[r][2];
              const std::uint32_t rows = end - begin;
              const std::uint32_t pos0 = tok_pos[begin];
              State& s = *batch_states_[sidx];
              IndexerState& st = s.indexers[il];
              const std::uint32_t old_pool_count = st.pool_count;
              const std::uint32_t first_end =
                  pos0 + (kpool - 1 - pos0 % kpool) % kpool;
              const std::uint32_t pools =
                  first_end < pos0 + rows
                      ? (pos0 + rows - 1 - first_end) / kpool + 1
                      : 0;
              if (use_f16pool) {
                SyncIndexerPoolF16(st, old_pool_count, width);
              }
              if (batch_prep) {
                hmeta.prep.dst_iv[r] = st.iv;
                hmeta.prep.dst_ig[r] = st.ig;
                hmeta.prep.pool_out[r] =
                    st.pool + static_cast<std::size_t>(old_pool_count) * width;
                hmeta.prep.pool_f16_out[r] =
                    use_f16pool
                        ? static_cast<void*>(
                              st.pool_f16 +
                              static_cast<std::size_t>(old_pool_count) * width)
                        : nullptr;
                hmeta.prep.pool_norm_out[r] =
                    use_f16pool ? (st.pool_norm + old_pool_count) : nullptr;
                hmeta.prep.run_begin[r] = begin;
                hmeta.prep.run_rows[r] = rows;
                hmeta.prep.run_pos0[r] = pos0;
                hmeta.prep.run_first_group[r] = first_end + 1 - kpool;
                hmeta.prep.run_pools[r] = pools;
                st.pool_count += pools;
                if (use_f16pool) st.pool_f16_synced = st.pool_count;
                max_rows = std::max(max_rows, rows);
                max_new_pools = std::max(max_new_pools, pools);
              } else {
                CheckKernel(hy4_indexer_store_chunk(
                                b_idx_iv_ +
                                    static_cast<std::size_t>(begin) * width,
                                b_idx_ig_ +
                                    static_cast<std::size_t>(begin) * width,
                                st.iv, st.ig, rows, width, pos0, ring_rows),
                            "batch indexer store");
                if (pools > 0) {
                  if (s.HasVisionRope()) {
                    CheckKernel(hy4_indexer_pool_batch_mrope(
                                    st.iv, st.ig,
                                    l.indexer_kpool_ape.as<float>(),
                                    l.indexer_kpool_norm.as<float>(),
                                    st.pool +
                                        static_cast<std::size_t>(st.pool_count) *
                                            width,
                                    first_end + 1 - kpool, pools, kpool, width,
                                    rot, s.DeviceRope(), theta, config_.rms_eps,
                                    ring_rows),
                                "batch indexer pool");
                  } else {
                    CheckKernel(hy4_indexer_pool_batch(
                                    st.iv, st.ig,
                                    l.indexer_kpool_ape.as<float>(),
                                    l.indexer_kpool_norm.as<float>(),
                                    st.pool +
                                        static_cast<std::size_t>(st.pool_count) *
                                            width,
                                    first_end + 1 - kpool, pools, kpool, width,
                                    rot, theta, config_.rms_eps, ring_rows),
                                "batch indexer pool");
                  }
                  st.pool_count += pools;
                }
                if (use_f16pool) {
                  SyncIndexerPoolF16(st, st.pool_count, width);
                }
                RopeTailTokens(s,
                               b_idx_iq_ + static_cast<std::size_t>(begin) *
                                               indexer_heads * width,
                               rows, indexer_heads, width, rot, pos0, theta,
                               "batch indexer q rope");
              }
              hmeta.idx.run_pools[r] = st.pool;
              hmeta.idx.run_pools_f16[r] = use_f16pool ? st.pool_f16 : nullptr;
              hmeta.idx.run_pool_norms[r] =
                  use_f16pool ? st.pool_norm : nullptr;
              hmeta.idx.run_begin[r] = begin;
              hmeta.idx.run_end[r] = end;
              hmeta.idx.run_pool_count[r] = st.pool_count;
              max_pool_count = std::max(max_pool_count, st.pool_count);
              hmeta.kv_by_state[sidx] = s.kv_cache[il];
              for (std::uint32_t t = begin; t < end; ++t) {
                const std::uint32_t pos = tok_pos[t];
                hmeta.idx.tok_run[t] = r;
                hmeta.idx.tok_pos[t] = pos;
                hmeta.idx.tok_n_pool[t] = std::min<std::uint32_t>(
                    st.pool_count, (pos + 1) / kpool);
                hmeta.tok_state[t] = sidx;
                hmeta.q_pos[t] = static_cast<std::int32_t>(pos);
              }
            }
            const std::uint32_t pool_stride = (max_pool_count + 7u) & ~7u;
            idx_alloc_ms += EnsureIndexerScores(
                static_cast<std::size_t>(T) * pool_stride * sizeof(float));
            Check(hipMemcpyAsync(dmeta, &hmeta, sizeof(BatchLayerMeta),
                                 hipMemcpyHostToDevice, nullptr),
                  "batch meta upload");
            if (batch_prep) {
              CheckKernel(
                  hy4_indexer_prep_batch_multi(
                      b_idx_iv_, b_idx_ig_, b_idx_iq_,
                      l.indexer_kpool_ape.as<float>(),
                      l.indexer_kpool_norm.as<float>(), &dmeta->prep,
                      static_cast<std::uint32_t>(state_runs.size()), max_rows,
                      max_new_pools, indexer_heads, kpool, width, rot, theta,
                      config_.rms_eps, ring_rows),
                  "batch multi indexer prep");
            }
            if (prefill_timing) {
              Check(hipEventRecord(idx_ev[1]), "indexer timing event 1");
            }
            CheckKernel(
                (use_f16pool ? hy4_indexer_select_batch_multi_f16pool
                             : hy4_indexer_select_batch_multi)(
                    b_idx_iq_, b_idx_weights_, &dmeta->idx,
                    static_cast<std::uint32_t>(state_runs.size()), T,
                    max_pool_count, pool_stride, indexer_heads, width,
                    1.0F /
                        std::sqrt(static_cast<float>(width * indexer_heads)),
                    max_pools, config_.indexer_top_k, kpool, mask_cells,
                    b_idx_scores_batch_, b_idx_selected_batch_, b_mask_cells_),
                "batch multi indexer selection");
            if (!batch_states_.empty() && batch_states_[0] != nullptr &&
                il < batch_states_[0]->indexers.size() &&
                batch_states_[0]->indexers[il].pool_count > 0u) {
              capture_in_pass_taps(il, argmax_first > 0u ? argmax_first : T, 0u,
                                   b_mask_cells_, mask_cells, true, 0u);
            }
            for (const auto& run : state_runs) {
              const std::uint32_t begin = run[0];
              const std::uint32_t end = run[1];
              const std::uint32_t rows = end - begin;
              State& s = *batch_states_[run[2]];
              if (s.dfly_tap_rows == 1u && rows > 1u) {
                const std::uint32_t last_t = end - 1u;
                const std::uint32_t last_pos = tok_pos[last_t];
                const std::int32_t* last_sel =
                    last_pos >= mask_cells
                        ? b_mask_cells_ +
                              static_cast<std::size_t>(last_t) * mask_cells
                        : nullptr;
                CaptureDflySelection(s, il, last_sel, last_sel != nullptr);
                tap_rows[run[2]] = 1u;
              } else {
                CaptureDflySelectionRun(
                    s, il,
                    b_mask_cells_ + static_cast<std::size_t>(begin) * mask_cells,
                    mask_cells, tap_rows[run[2]], rows);
                tap_rows[run[2]] += rows;
              }
            }
            if (prefill_timing) {
              Check(hipEventRecord(idx_ev[2]), "indexer timing event 2");
              idx_ev_split = true;
            }
            if (use_mla_multi) {
              if (layer_heads_half || decode_heads_half_eligible) {
                CheckKernel(
                    (LayerUsesQ8Kv(il)
                         ? hy4_mla_prefill_q8kv_multi_out_half
                         : hy4_mla_prefill_f16_multi_out_half)(
                        b_q_abs_half_, dmeta->kv_by_state, dmeta->tok_state,
                        dmeta->q_pos, context_, 0, 0, b_mask_cells_, mask_cells,
                        l.attn_sinks.as<float>(), mla_scale, b_attn_heads_, T,
                        l.heads, kv_width, config_.kv_lora_rank, mask_cells),
                    "batch fused mla prefill multi out_half");
                layer_heads_half = true;
              } else {
                CheckKernel(
                    (LayerUsesQ8Kv(il) ? hy4_mla_prefill_q8kv_multi
                                       : hy4_mla_prefill_f16_multi)(
                        b_q_abs_half_, dmeta->kv_by_state, dmeta->tok_state,
                        dmeta->q_pos, context_, 0, 0, b_mask_cells_, mask_cells,
                        l.attn_sinks.as<float>(), mla_scale, b_attn_heads_, T,
                        l.heads, kv_width, config_.kv_lora_rank, mask_cells),
                    "batch fused mla prefill multi");
              }
            } else {
              // Per run, so a half layer writes each run's rows as FP16 at the
              // run's own FP16 element offset.
              for (const auto& run : state_runs) {
                const std::uint32_t begin = run[0];
                const std::uint32_t rows = run[1] - begin;
                State& s = *batch_states_[run[2]];
                if (layer_heads_half) {
                  CheckKernel(
                      (LayerUsesQ8Kv(il) ? hy4_mla_prefill_q8kv_out_half
                                         : hy4_mla_prefill_f16_out_half)(
                          b_q_abs_half_ +
                              static_cast<std::size_t>(begin) * l.heads *
                                  kv_width,
                          s.kv_cache[il], context_, 0,
                          static_cast<std::int32_t>(tok_pos[begin]), 0,
                          b_mask_cells_ +
                              static_cast<std::size_t>(begin) * mask_cells,
                          mask_cells, l.attn_sinks.as<float>(), mla_scale,
                          static_cast<void*>(
                              reinterpret_cast<__half*>(b_attn_heads_) +
                              static_cast<std::size_t>(begin) * l.heads *
                                  config_.kv_lora_rank),
                          rows, l.heads, kv_width, config_.kv_lora_rank),
                      "batch fused mla prefill out_half");
                } else {
                  CheckKernel(
                      (LayerUsesQ8Kv(il) ? hy4_mla_prefill_q8kv
                                         : hy4_mla_prefill_f16)(
                          b_q_abs_half_ +
                              static_cast<std::size_t>(begin) * l.heads *
                                  kv_width,
                          s.kv_cache[il], context_, 0,
                          static_cast<std::int32_t>(tok_pos[begin]), 0,
                          b_mask_cells_ +
                              static_cast<std::size_t>(begin) * mask_cells,
                          mask_cells, l.attn_sinks.as<float>(), mla_scale,
                          b_attn_heads_ +
                              static_cast<std::size_t>(begin) * l.heads *
                                  config_.kv_lora_rank,
                          rows, l.heads, kv_width, config_.kv_lora_rank),
                      "batch fused mla prefill");
                }
              }
            }
          } else {
          const bool defer_mla_multi =
              use_mla_multi && state_runs.size() >= 2 &&
              T <= kBatchMetaMaxTokens &&
              batch_states_.size() <= kBatchMetaMaxStates;
          for (const auto& run : state_runs) {
            const std::uint32_t begin = run[0];
            const std::uint32_t end = run[1];
            const std::uint32_t rows = end - begin;
            State& s = *batch_states_[run[2]];
            IndexerState& st = s.indexers[il];
            if (!long_run(run)) {
              // A few rows at one state's frontier, one launch each.
              const bool bulk_store = rows <= ring_rows;
              if (bulk_store) {
                CheckKernel(hy4_indexer_store_chunk(
                                b_idx_iv_ + static_cast<std::size_t>(begin) *
                                                width,
                                b_idx_ig_ + static_cast<std::size_t>(begin) *
                                                width,
                                st.iv, st.ig, rows, width, tok_pos[begin],
                                ring_rows),
                            "batch indexer store");
              }
              for (std::uint32_t t = begin; t < end; ++t) {
                const std::uint32_t pos = tok_pos[t];
                const std::uint32_t group_start = pos - (pos % kpool);
                if (!bulk_store) {
                  CheckKernel(hy4_indexer_store_chunk(
                                  b_idx_iv_ + static_cast<std::size_t>(t) * width,
                                  b_idx_ig_ + static_cast<std::size_t>(t) * width,
                                  st.iv, st.ig, 1, width, pos, ring_rows),
                              "batch indexer store");
                }
                if ((pos % kpool) == kpool - 1) {
                  const std::uint32_t pool_row = st.pool_count;
                  IndexerPoolOne(
                      s, st.iv + RingRow(group_start) * width,
                      st.ig + RingRow(group_start) * width,
                      l.indexer_kpool_ape.as<float>(),
                      l.indexer_kpool_norm.as<float>(),
                      st.pool + static_cast<std::size_t>(pool_row) * width,
                      group_start, kpool, width, rot, theta, config_.rms_eps,
                      "batch indexer pool");
                  ++st.pool_count;
                }
                if (pos >= mask_cells) {
                  RopeTailTokens(
                      s,
                      b_idx_iq_ +
                          static_cast<std::size_t>(t) * indexer_heads * width,
                      1, indexer_heads, width, rot, pos, theta,
                      "batch indexer q rope");
                  const std::uint32_t n_pool = std::min<std::uint32_t>(
                      st.pool_count, (pos + 1) / kpool);
                  const std::uint32_t n_top = std::min(n_pool, max_pools);
                  if (n_pool > 0) {
                    CheckKernel(hy4_indexer_scores(
                                    b_idx_iq_ + static_cast<std::size_t>(t) *
                                                    indexer_heads * width,
                                    b_idx_weights_ +
                                        static_cast<std::size_t>(t) *
                                            indexer_heads,
                                    st.pool, n_pool, indexer_heads, width,
                                    1.0F / std::sqrt(static_cast<float>(
                                               width * indexer_heads)),
                                    idx_scores_),
                                "batch indexer scores");
                    CheckKernel(hy4_indexer_topk(idx_scores_, idx_used_,
                                                 idx_selected_, n_pool, n_top),
                                "batch indexer topk");
                  }
                  const std::uint32_t group_cells = pos - group_start + 1;
                  const std::uint32_t n_cells = std::min<std::uint32_t>(
                      n_top * kpool + group_cells, config_.indexer_top_k);
                  CheckKernel(hy4_indexer_cells_strided(
                                  idx_selected_, n_top, kpool, group_start, pos,
                                  b_mask_cells_ +
                                      static_cast<std::size_t>(t) * mask_cells,
                                  n_cells, mask_cells),
                              "batch indexer cells");
                }
              }
              if (begin == 0u && st.pool_count > 0u) {
                std::uint32_t cap_fast = 0u;
                while (cap_fast < rows &&
                       tok_pos[begin + cap_fast] < mask_cells) {
                  ++cap_fast;
                }
                capture_in_pass_taps(il, end, begin + cap_fast, b_mask_cells_,
                                     mask_cells, true, 0u);
              }
              continue;
            }
            // A long run: the plain chunk's shape, at the run's own positions.
            const std::uint32_t pos0 = tok_pos[begin];
            if (rows <= ring_rows) {
              CheckKernel(hy4_indexer_store_chunk(
                              b_idx_iv_ + static_cast<std::size_t>(begin) * width,
                              b_idx_ig_ + static_cast<std::size_t>(begin) * width,
                              st.iv, st.ig, rows, width, pos0, ring_rows),
                          "batch indexer store");
            } else {
              for (std::uint32_t t = begin; t < end; ++t) {
                CheckKernel(hy4_indexer_store_chunk(
                                b_idx_iv_ + static_cast<std::size_t>(t) * width,
                                b_idx_ig_ + static_cast<std::size_t>(t) * width,
                                st.iv, st.ig, 1, width, tok_pos[t], ring_rows),
                            "batch indexer store");
              }
            }
            // The pools this run completes, in one launch.
            const std::uint32_t first_end =
                pos0 + (kpool - 1 - pos0 % kpool) % kpool;
            const std::uint32_t pools =
                first_end < pos0 + rows ? (pos0 + rows - 1 - first_end) / kpool + 1
                                        : 0;
            if (pools > 0) {
              if (s.HasVisionRope()) {
                CheckKernel(hy4_indexer_pool_batch_mrope(
                                st.iv, st.ig, l.indexer_kpool_ape.as<float>(),
                                l.indexer_kpool_norm.as<float>(),
                                st.pool + static_cast<std::size_t>(st.pool_count) *
                                              width,
                                first_end + 1 - kpool, pools, kpool, width, rot,
                                s.DeviceRope(), theta, config_.rms_eps,
                                ring_rows),
                            "batch indexer pool");
              } else {
                CheckKernel(hy4_indexer_pool_batch(
                                st.iv, st.ig, l.indexer_kpool_ape.as<float>(),
                                l.indexer_kpool_norm.as<float>(),
                                st.pool + static_cast<std::size_t>(st.pool_count) *
                                              width,
                                first_end + 1 - kpool, pools, kpool, width, rot,
                                theta, config_.rms_eps, ring_rows),
                            "batch indexer pool");
              }
              st.pool_count += pools;
            }
            // Rows below the selection window attend the whole prefix: no
            // cells for them, one dense call for that prefix of the run.
            std::uint32_t fast = 0;
            while (fast < rows && pos0 + fast < mask_cells) ++fast;
            if (fast > 0 && !defer_mla_multi) {
              if (layer_heads_half) {
                CheckKernel((LayerUsesQ8Kv(il) ? hy4_mla_prefill_q8kv_out_half
                                               : hy4_mla_prefill_f16_out_half)(
                                b_q_abs_half_ +
                                    static_cast<std::size_t>(begin) * l.heads *
                                        kv_width,
                                s.kv_cache[il], context_, 0,
                                static_cast<std::int32_t>(pos0), 0, nullptr, 0,
                                l.attn_sinks.as<float>(), mla_scale,
                                static_cast<void*>(
                                    reinterpret_cast<__half*>(b_attn_heads_) +
                                    static_cast<std::size_t>(begin) * l.heads *
                                        config_.kv_lora_rank),
                                fast, l.heads, kv_width, config_.kv_lora_rank),
                            "batch fused mla prefill out_half");
              } else {
                CheckKernel((LayerUsesQ8Kv(il) ? hy4_mla_prefill_q8kv
                                               : hy4_mla_prefill_f16)(
                                b_q_abs_half_ +
                                    static_cast<std::size_t>(begin) * l.heads *
                                        kv_width,
                                s.kv_cache[il], context_, 0,
                                static_cast<std::int32_t>(pos0), 0, nullptr, 0,
                                l.attn_sinks.as<float>(), mla_scale,
                                b_attn_heads_ +
                                    static_cast<std::size_t>(begin) * l.heads *
                                        config_.kv_lora_rank,
                                fast, l.heads, kv_width, config_.kv_lora_rank),
                            "batch fused mla prefill");
              }
            }
            if (fast < rows) {
              const std::uint32_t sparse = rows - fast;
              const std::uint32_t first = begin + fast;
              if (!NoStep7() && !Hy4FileExists("/tmp/hy4-no-step7-idx")) {
                CheckKernel(hy4_indexer_fill_pool_counts(
                                b_idx_pool_counts_, pos0 + fast, sparse,
                                st.pool_count, kpool),
                            "indexer pool counts");
              } else {
                batch_pool_counts.resize(sparse);
                batch_cell_counts.resize(sparse);
                for (std::uint32_t i = 0; i < sparse; ++i) {
                  const std::uint32_t pos = pos0 + fast + i;
                  const std::uint32_t n_pool =
                      std::min<std::uint32_t>(st.pool_count, (pos + 1) / kpool);
                  const std::uint32_t n_top = std::min(n_pool, max_pools);
                  const std::uint32_t group_start = pos - (pos % kpool);
                  const std::uint32_t group_cells = pos - group_start + 1;
                  batch_pool_counts[i] = n_pool;
                  batch_cell_counts[i] = std::min(
                      n_top * kpool + group_cells, config_.indexer_top_k);
                }
                Check(hipMemcpy(b_idx_pool_counts_, batch_pool_counts.data(),
                                static_cast<std::size_t>(sparse) *
                                    sizeof(std::uint32_t),
                                hipMemcpyHostToDevice),
                      "indexer pool counts upload");
              }
              idx_alloc_ms += EnsureIndexerScores(
                  static_cast<std::size_t>(sparse) * st.pool_count *
                  sizeof(float));
              RopeTailTokens(
                  s,
                  b_idx_iq_ + static_cast<std::size_t>(first) *
                                  indexer_heads * width,
                  sparse, indexer_heads, width, rot, pos0 + fast, theta,
                  "batch indexer q rope");
              const bool use_f16pool = step5b_idx_f16pool_ && width == 128u &&
                                       st.pool_f16 != nullptr &&
                                       st.pool_norm != nullptr;
              const float idx_wscale =
                  1.0F / std::sqrt(static_cast<float>(width * indexer_heads));
              if (use_f16pool) {
                SyncIndexerPoolF16(st, st.pool_count, width);
                CheckKernel(
                    hy4_indexer_select_batch_f16pool(
                        b_idx_iq_ + static_cast<std::size_t>(first) *
                                        indexer_heads * width,
                        b_idx_weights_ + static_cast<std::size_t>(first) *
                                             indexer_heads,
                        st.pool, st.pool_f16, st.pool_norm, b_idx_pool_counts_,
                        sparse, st.pool_count, indexer_heads, width, idx_wscale,
                        max_pools, config_.indexer_top_k, kpool, pos0 + fast,
                        mask_cells, b_idx_scores_batch_, b_idx_selected_batch_,
                        b_mask_cells_ + static_cast<std::size_t>(first) *
                                            mask_cells),
                    "batch indexer selection");
              } else {
                CheckKernel(
                    hy4_indexer_select_batch(
                        b_idx_iq_ + static_cast<std::size_t>(first) *
                                        indexer_heads * width,
                        b_idx_weights_ + static_cast<std::size_t>(first) *
                                             indexer_heads,
                        st.pool, b_idx_pool_counts_, sparse, st.pool_count,
                        indexer_heads, width, idx_wscale, max_pools,
                        config_.indexer_top_k, kpool, pos0 + fast, mask_cells,
                        b_idx_scores_batch_, b_idx_selected_batch_,
                        b_mask_cells_ + static_cast<std::size_t>(first) *
                                            mask_cells),
                    "batch indexer selection");
              }
              if (!defer_mla_multi) {
                if (layer_heads_half) {
                  CheckKernel(
                      (LayerUsesQ8Kv(il) ? hy4_mla_prefill_q8kv_out_half
                                         : hy4_mla_prefill_f16_out_half)(
                          b_q_abs_half_ +
                              static_cast<std::size_t>(first) * l.heads *
                                  kv_width,
                          s.kv_cache[il], context_, 0,
                          static_cast<std::int32_t>(pos0 + fast), 0,
                          b_mask_cells_ +
                              static_cast<std::size_t>(first) * mask_cells,
                          mask_cells, l.attn_sinks.as<float>(), mla_scale,
                          static_cast<void*>(
                              reinterpret_cast<__half*>(b_attn_heads_) +
                              static_cast<std::size_t>(first) * l.heads *
                                  config_.kv_lora_rank),
                          sparse, l.heads, kv_width, config_.kv_lora_rank),
                      "batch fused mla prefill out_half");
                } else {
                  CheckKernel(
                      (LayerUsesQ8Kv(il) ? hy4_mla_prefill_q8kv
                                         : hy4_mla_prefill_f16)(
                          b_q_abs_half_ +
                              static_cast<std::size_t>(first) * l.heads *
                                  kv_width,
                          s.kv_cache[il], context_, 0,
                          static_cast<std::int32_t>(pos0 + fast), 0,
                          b_mask_cells_ +
                              static_cast<std::size_t>(first) * mask_cells,
                          mask_cells, l.attn_sinks.as<float>(), mla_scale,
                          b_attn_heads_ +
                              static_cast<std::size_t>(first) * l.heads *
                                  config_.kv_lora_rank,
                          sparse, l.heads, kv_width, config_.kv_lora_rank),
                      "batch fused mla prefill");
                }
              }
            }
            if (begin == 0u && st.pool_count > 0u) {
              capture_in_pass_taps(il, end, begin + fast, b_mask_cells_,
                                   mask_cells, true, 0u);
            }
            // The drafter taps one row per state, in row order. A multi-row
            // prefill slice (`dfly_tap_rows == 1`) only needs its final row.
            if (s.dfly_tap_rows == 1u && rows > 1u) {
              const std::uint32_t last_t = end - 1u;
              const std::uint32_t last_pos = tok_pos[last_t];
              const std::int32_t* last_sel =
                  last_pos >= mask_cells
                      ? b_mask_cells_ +
                            static_cast<std::size_t>(last_t) * mask_cells
                      : nullptr;
              CaptureDflySelection(s, il, last_sel, last_sel != nullptr);
              tap_rows[run[2]] = 1u;
            } else {
              for (std::uint32_t t = begin; t < end; ++t) {
                const std::uint32_t pos = tok_pos[t];
                const std::int32_t* sel =
                    pos >= mask_cells
                        ? b_mask_cells_ + static_cast<std::size_t>(t) * mask_cells
                        : nullptr;
                CaptureDflySelectionRow(s, il, sel, sel != nullptr,
                                        tap_rows[run[2]]++);
              }
            }
          }
          if (defer_mla_multi) {
            for (const auto& run : state_runs) {
              if (long_run(run)) continue;
              const std::uint32_t begin = run[0];
              const std::uint32_t end = run[1];
              const std::uint32_t rows = end - begin;
              State& s = *batch_states_[run[2]];
              if (s.dfly_tap_rows == 1u && rows > 1u) {
                const std::uint32_t last_t = end - 1u;
                const std::uint32_t last_pos = tok_pos[last_t];
                const std::int32_t* last_sel =
                    last_pos >= mask_cells
                        ? b_mask_cells_ +
                              static_cast<std::size_t>(last_t) * mask_cells
                        : nullptr;
                CaptureDflySelection(s, il, last_sel, last_sel != nullptr);
                tap_rows[run[2]] = 1u;
              } else {
                for (std::uint32_t t = begin; t < end; ++t) {
                  const std::uint32_t pos = tok_pos[t];
                  const std::int32_t* sel =
                      pos >= mask_cells
                          ? b_mask_cells_ +
                                static_cast<std::size_t>(t) * mask_cells
                          : nullptr;
                  CaptureDflySelectionRow(s, il, sel, sel != nullptr,
                                          tap_rows[run[2]]++);
                }
              }
            }
            const void* const* mla_kv_ptrs = nullptr;
            const std::uint32_t* mla_tok_state = nullptr;
            const std::int32_t* mla_q_pos = nullptr;
            std::uint32_t max_pos = 0;
            if (batch_kv_dev != nullptr) {
              mla_kv_ptrs =
                  const_cast<const void* const*>(batch_kv_dev->kv_by_layer[il]);
              mla_tok_state = batch_kv_dev->tok_state;
              mla_q_pos = batch_kv_dev->q_pos;
              max_pos = batch_kv_max_pos;
            } else {
              BatchLayerMeta* dmeta =
                  UploadMlaBatchMeta(il, tok_state, tok_pos, &max_pos);
              mla_kv_ptrs = dmeta->kv_by_state;
              mla_tok_state = dmeta->tok_state;
              mla_q_pos = dmeta->q_pos;
            }
            const std::uint32_t keys_hint =
                max_pos >= mask_cells
                    ? mask_cells
                    : std::min<std::uint32_t>(mask_cells, max_pos + 1);
            if (layer_heads_half || decode_heads_half_eligible) {
              CheckKernel(
                  (LayerUsesQ8Kv(il)
                       ? hy4_mla_prefill_q8kv_multi_out_half
                       : hy4_mla_prefill_f16_multi_out_half)(
                      b_q_abs_half_, mla_kv_ptrs, mla_tok_state, mla_q_pos,
                      context_, 0, 0,
                      max_pos >= mask_cells ? b_mask_cells_ : nullptr,
                      mask_cells, l.attn_sinks.as<float>(), mla_scale,
                      b_attn_heads_, T, l.heads, kv_width,
                      config_.kv_lora_rank, keys_hint),
                  "batch fused mla prefill multi out_half");
              layer_heads_half = true;
            } else {
              CheckKernel(
                  (LayerUsesQ8Kv(il) ? hy4_mla_prefill_q8kv_multi
                                     : hy4_mla_prefill_f16_multi)(
                      b_q_abs_half_, mla_kv_ptrs, mla_tok_state, mla_q_pos,
                      context_, 0, 0,
                      max_pos >= mask_cells ? b_mask_cells_ : nullptr,
                      mask_cells, l.attn_sinks.as<float>(), mla_scale,
                      b_attn_heads_, T, l.heads, kv_width,
                      config_.kv_lora_rank, keys_hint),
                  "batch fused mla prefill multi");
            }
          } else {
            // Attention for the short runs, exactly as before.
            const std::uint32_t full_keys = max_pools * kpool;
            bool all_short = true;
            for (std::uint32_t t = 0; t < T; ++t) {
              if (tok_pos[t] + 1 > full_keys) all_short = false;
            }
            for (const auto& run : state_runs) {
              if (long_run(run)) continue;  // its attention ran with its rows
              const std::uint32_t begin = run[0];
              const std::uint32_t end = run[1];
              const std::uint32_t rows = end - begin;
              State& s = *batch_states_[run[2]];
              if (all_short && use_fused_attn) {
                if (layer_heads_half) {
                  CheckKernel(
                      (LayerUsesQ8Kv(il) ? hy4_mla_prefill_q8kv_out_half
                                         : hy4_mla_prefill_f16_out_half)(
                          b_q_abs_half_ +
                              static_cast<std::size_t>(begin) * l.heads *
                                  kv_width,
                          s.kv_cache[il], context_, 0,
                          static_cast<std::int32_t>(tok_pos[begin]), 0, nullptr,
                          0, l.attn_sinks.as<float>(), mla_scale,
                          static_cast<void*>(
                              reinterpret_cast<__half*>(b_attn_heads_) +
                              static_cast<std::size_t>(begin) * l.heads *
                                  config_.kv_lora_rank),
                          rows, l.heads, kv_width, config_.kv_lora_rank),
                      "batch fused mla prefill out_half");
                } else {
                  CheckKernel((LayerUsesQ8Kv(il) ? hy4_mla_prefill_q8kv
                                                 : hy4_mla_prefill_f16)(
                                  b_q_abs_half_ +
                                      static_cast<std::size_t>(begin) *
                                          l.heads * kv_width,
                                  s.kv_cache[il], context_, 0,
                                  static_cast<std::int32_t>(tok_pos[begin]), 0,
                                  nullptr, 0, l.attn_sinks.as<float>(),
                                  mla_scale,
                                  b_attn_heads_ +
                                      static_cast<std::size_t>(begin) *
                                          l.heads * config_.kv_lora_rank,
                                  rows, l.heads, kv_width,
                                  config_.kv_lora_rank),
                              "batch fused mla prefill");
                }
                if (s.dfly_tap_rows == 1u && rows > 1u) {
                  const std::uint32_t last_t = end - 1u;
                  const std::uint32_t last_pos = tok_pos[last_t];
                  const std::int32_t* last_sel =
                      last_pos >= mask_cells
                          ? b_mask_cells_ +
                                static_cast<std::size_t>(last_t) * mask_cells
                          : nullptr;
                  CaptureDflySelection(s, il, last_sel, last_sel != nullptr);
                  tap_rows[run[2]] = 1u;
                } else {
                  for (std::uint32_t t = begin; t < end; ++t) {
                    const std::uint32_t pos = tok_pos[t];
                    const std::int32_t* sel =
                        pos >= mask_cells
                            ? b_mask_cells_ +
                                  static_cast<std::size_t>(t) * mask_cells
                            : nullptr;
                    CaptureDflySelectionRow(s, il, sel, sel != nullptr,
                                            tap_rows[run[2]]++);
                  }
                }
                continue;
              }
              const bool tap_last_only = (s.dfly_tap_rows == 1u && rows > 1u);
              for (std::uint32_t t = begin; t < end; ++t) {
                const std::uint32_t pos = tok_pos[t];
                const std::int32_t* sel =
                    pos >= mask_cells
                        ? b_mask_cells_ +
                              static_cast<std::size_t>(t) * mask_cells
                        : nullptr;
                if (!tap_last_only) {
                  CaptureDflySelectionRow(s, il, sel, sel != nullptr,
                                          tap_rows[run[2]]++);
                } else if (t + 1u == end) {
                  CaptureDflySelection(s, il, sel, sel != nullptr);
                  tap_rows[run[2]] = 1u;
                }
                if (layer_heads_half) {
                  CheckKernel(
                      (LayerUsesQ8Kv(il) ? hy4_mla_prefill_q8kv_out_half
                                         : hy4_mla_prefill_f16_out_half)(
                          b_q_abs_half_ +
                              static_cast<std::size_t>(t) * l.heads * kv_width,
                          s.kv_cache[il], context_, 0,
                          static_cast<std::int32_t>(pos), 0, sel, mask_cells,
                          l.attn_sinks.as<float>(), mla_scale,
                          static_cast<void*>(
                              reinterpret_cast<__half*>(b_attn_heads_) +
                              static_cast<std::size_t>(t) * l.heads *
                                  config_.kv_lora_rank),
                          1, l.heads, kv_width, config_.kv_lora_rank),
                      "batch fused mla prefill out_half");
                } else {
                  CheckKernel((LayerUsesQ8Kv(il) ? hy4_mla_prefill_q8kv
                                                 : hy4_mla_prefill_f16)(
                                  b_q_abs_half_ +
                                      static_cast<std::size_t>(t) * l.heads *
                                          kv_width,
                                  s.kv_cache[il], context_, 0,
                                  static_cast<std::int32_t>(pos), 0, sel,
                                  mask_cells, l.attn_sinks.as<float>(),
                                  mla_scale,
                                  b_attn_heads_ +
                                      static_cast<std::size_t>(t) * l.heads *
                                          config_.kv_lora_rank,
                                  1, l.heads, kv_width,
                                  config_.kv_lora_rank),
                              "batch fused mla prefill");
                }
              }
            }
          }
          }
        } else {
          // While every pool is still inside the top-k window the cell set is
          // the whole prefix, so a batched dense causal pass is equivalent (and
          // avoids one launch per token).
          const std::uint32_t full_keys = max_pools * kpool;
          std::uint32_t fast = 0;
          if (start_pos < full_keys) {
            fast = std::min<std::uint32_t>(T, full_keys - start_pos);
          }
        const bool sparse_batch =
            std::getenv("HY4_NO_SPARSE_BATCH") == nullptr &&
            !Hy4FileExists("/tmp/hy4-no-sparse");
        std::uint32_t masked_limit = kMaskedKeyLimit;
        if (const char* v = std::getenv("HY4_MASKED_LIMIT")) {
          masked_limit = static_cast<std::uint32_t>(std::atoi(v));
        }
        // Step 26 Track 1B: the masked-key kernel reads FP16 rows, so a Q8_0
        // MLA layer never takes it; its tail rows keep the sparse cell list
        // (fused prefill / `_cells_batch_q8kv`) or the per-token Q8 cells.
        const bool masked_tail =
            !LayerUsesQ8Kv(il) && fast < T &&
            (static_cast<std::uint64_t>(start_pos) + T) <=
                static_cast<std::uint64_t>(masked_limit);
        const std::uint32_t first_end =
            start_pos + (kpool - 1 - start_pos % kpool) % kpool;
        const std::uint32_t pools =
            first_end < start_pos + T
                ? (start_pos + T - 1 - first_end) / kpool + 1
                : 0;
        std::vector<std::uint32_t> batch_pool_counts;
        std::vector<std::uint32_t> batch_cell_counts;
        const bool single_fused_idx =
            !NoStep6() && use_fused_attn && sparse_batch && fast == 0u &&
            T <= kBatchMetaMaxTokens && T <= IndexerRingRows() &&
            !current_->HasVisionRope() && step5b_idx_prep_opt_ &&
            step5b_idx_f16pool_ && width == 128u && st.pool_f16 != nullptr &&
            st.pool_norm != nullptr && (st.pool_count + pools) > 0u &&
            std::getenv("HY4_DUMP_CELLS") == nullptr &&
            !Hy4FileExists("/tmp/hy4-dump-idx-inputs");
        if (single_fused_idx) {
          EnsureBatchMeta();
          const std::size_t meta_idx =
              static_cast<std::size_t>(batch_meta_slot_) * run_layers_ + il;
          BatchLayerMeta& hmeta = batch_meta_host_[meta_idx];
          BatchLayerMeta* dmeta = &batch_meta_dev_[meta_idx];
          const std::uint32_t old_pool_count = st.pool_count;
          SyncIndexerPoolF16(st, old_pool_count, width);
          hmeta.prep.dst_iv[0] = st.iv;
          hmeta.prep.dst_ig[0] = st.ig;
          hmeta.prep.pool_out[0] =
              st.pool + static_cast<std::size_t>(old_pool_count) * width;
          hmeta.prep.pool_f16_out[0] =
              st.pool_f16 + static_cast<std::size_t>(old_pool_count) * width;
          hmeta.prep.pool_norm_out[0] = st.pool_norm + old_pool_count;
          hmeta.prep.run_begin[0] = 0u;
          hmeta.prep.run_rows[0] = T;
          hmeta.prep.run_pos0[0] = start_pos;
          hmeta.prep.run_first_group[0] = first_end + 1u - kpool;
          hmeta.prep.run_pools[0] = pools;
          st.pool_count += pools;
          st.pool_f16_synced = st.pool_count;

          hmeta.idx.run_pools[0] = st.pool;
          hmeta.idx.run_pools_f16[0] = st.pool_f16;
          hmeta.idx.run_pool_norms[0] = st.pool_norm;
          hmeta.idx.run_begin[0] = 0u;
          hmeta.idx.run_end[0] = T;
          hmeta.idx.run_pool_count[0] = st.pool_count;
          for (std::uint32_t t = 0; t < T; ++t) {
            const std::uint32_t pos = start_pos + t;
            hmeta.idx.tok_run[t] = 0u;
            hmeta.idx.tok_pos[t] = pos;
            hmeta.idx.tok_n_pool[t] =
                std::min<std::uint32_t>(st.pool_count, (pos + 1u) / kpool);
          }
          const std::uint32_t pool_stride = (st.pool_count + 7u) & ~7u;
          idx_alloc_ms += EnsureIndexerScores(
              static_cast<std::size_t>(T) * pool_stride * sizeof(float));
          Check(hipMemcpyAsync(dmeta, &hmeta,
                               offsetof(BatchLayerMeta, kv_by_state),
                               hipMemcpyHostToDevice, nullptr),
                "single idx meta upload");
          CheckKernel(
              hy4_indexer_prep_batch_multi(
                  b_idx_iv_, b_idx_ig_, b_idx_iq_,
                  l.indexer_kpool_ape.as<float>(),
                  l.indexer_kpool_norm.as<float>(), &dmeta->prep, 1u, T, pools,
                  indexer_heads, kpool, width, rot, theta, config_.rms_eps,
                  IndexerRingRows()),
              "single fused indexer prep");
          if (prefill_timing) {
            Check(hipEventRecord(idx_ev[1]), "indexer timing event 1");
          }
          CheckKernel(
              hy4_indexer_select_batch_multi_f16pool(
                  b_idx_iq_, b_idx_weights_, &dmeta->idx, 1u, T, st.pool_count,
                  pool_stride, indexer_heads, width,
                  1.0F / std::sqrt(static_cast<float>(width * indexer_heads)),
                  max_pools, config_.indexer_top_k, kpool, mask_cells,
                  b_idx_scores_batch_, b_idx_selected_batch_, b_mask_cells_),
              "single fused indexer selection");
          if (layer_probes_) {
            Check(hipMemcpyAsync(
                      row_cells_ + static_cast<std::size_t>(il) * archive_cells_,
                      b_mask_cells_ + static_cast<std::size_t>(T - 1) * mask_cells,
                      mask_cells * sizeof(std::int32_t),
                      hipMemcpyDeviceToDevice, nullptr),
                  "row cells archive");
          }
        } else {
        // The rows this chunk adds stay in the ring until pooled: the ring
        // holds a whole chunk and the rows of one open group.
        CheckKernel(hy4_indexer_store_chunk(b_idx_iv_, b_idx_ig_, st.iv, st.ig,
                                            T, width, start_pos,
                                            IndexerRingRows()),
                    "batch indexer store");
        // The pools this chunk completes, in one launch. A pool ends at
        // every kpool-th position, at kpool - 1: the first such position
        // from start_pos on, then every kpool-th after it.
        if (pools > 0) {
          if (current_->HasVisionRope()) {
            CheckKernel(hy4_indexer_pool_batch_mrope(
                            st.iv, st.ig, l.indexer_kpool_ape.as<float>(),
                            l.indexer_kpool_norm.as<float>(),
                            st.pool + static_cast<std::size_t>(st.pool_count) *
                                          width,
                            first_end + 1 - kpool, pools, kpool, width, rot,
                            current_->DeviceRope(), theta, config_.rms_eps,
                            IndexerRingRows()),
                        "batch indexer pool");
          } else {
            CheckKernel(hy4_indexer_pool_batch(
                            st.iv, st.ig, l.indexer_kpool_ape.as<float>(),
                            l.indexer_kpool_norm.as<float>(),
                            st.pool + static_cast<std::size_t>(st.pool_count) *
                                          width,
                            first_end + 1 - kpool, pools, kpool, width, rot,
                            theta, config_.rms_eps, IndexerRingRows()),
                        "batch indexer pool");
          }
          st.pool_count += pools;
        }
        if (prefill_timing) {
          Check(hipEventRecord(idx_ev[1]), "indexer timing event 1");
        }
        if (sparse_batch) {
          // Every indexer stage runs once for the whole token chunk.
          if (fast < T && st.pool_count > 0) {
            const std::uint32_t sparse = T - fast;
            const bool gpu_idx_counts =
                use_fused_attn && !NoStep7() &&
                !Hy4FileExists("/tmp/hy4-no-step7-idx") &&
                std::getenv("HY4_DUMP_CELLS") == nullptr;
            if (gpu_idx_counts) {
              CheckKernel(hy4_indexer_fill_pool_counts(
                              b_idx_pool_counts_, start_pos + fast, sparse,
                              st.pool_count, kpool),
                          "indexer pool counts");
            } else {
              batch_pool_counts.resize(sparse);
              batch_cell_counts.resize(sparse);
              for (std::uint32_t i = 0; i < sparse; ++i) {
                const std::uint32_t pos = start_pos + fast + i;
                const std::uint32_t n_pool =
                    std::min<std::uint32_t>(st.pool_count, (pos + 1) / kpool);
                const std::uint32_t n_top = std::min(n_pool, max_pools);
                const std::uint32_t group_start = pos - (pos % kpool);
                const std::uint32_t group_cells = pos - group_start + 1;
                batch_pool_counts[i] = n_pool;
                batch_cell_counts[i] =
                    std::min(n_top * kpool + group_cells,
                             config_.indexer_top_k);
              }
              Check(hipMemcpy(b_idx_pool_counts_, batch_pool_counts.data(),
                              static_cast<std::size_t>(sparse) *
                                  sizeof(std::uint32_t),
                              hipMemcpyHostToDevice),
                    "indexer pool counts upload");
            }
            idx_alloc_ms += EnsureIndexerScores(
                static_cast<std::size_t>(sparse) * st.pool_count *
                sizeof(float));
            RopeTailTokens(
                *current_,
                b_idx_iq_ +
                    static_cast<std::size_t>(fast) * indexer_heads * width,
                sparse, indexer_heads, width, rot, start_pos + fast, theta,
                "batch indexer q rope");
            // A file /tmp/hy4-dump-idx-inputs holding <layer>:<chunk> makes
            // this chunk's selection on that layer write its inputs (the
            // queries, their weights and the pool rows) under
            // ~/gufo-ops/hy4/dump: for a study of how the scores lie over the
            // pools. The file is removed once read; a failure is a log line.
            if (std::FILE* f = std::fopen("/tmp/hy4-dump-idx-inputs", "r")) {
              unsigned dump_layer = 0, dump_chunk = 0;
              const bool read =
                  std::fscanf(f, "%u:%u", &dump_layer, &dump_chunk) == 2;
              std::fclose(f);
              if (read && dump_layer == il && dump_chunk != 0 &&
                  start_pos == dump_chunk * T) {
                std::remove("/tmp/hy4-dump-idx-inputs");
                try {
                  const std::string dir =
                      std::string(std::getenv("HOME") ? std::getenv("HOME")
                                                      : ".") +
                      "/gufo-ops/hy4/dump";
                  DumpBuffer(dir + "/idx-iq.bin",
                             b_idx_iq_ + static_cast<std::size_t>(fast) *
                                              indexer_heads * width,
                             static_cast<std::size_t>(sparse) * indexer_heads *
                                 width);
                  DumpBuffer(dir + "/idx-w.bin",
                             b_idx_weights_ + static_cast<std::size_t>(fast) *
                                                   indexer_heads,
                             static_cast<std::size_t>(sparse) * indexer_heads);
                  DumpBuffer(dir + "/idx-pool.bin", st.pool,
                             static_cast<std::size_t>(st.pool_count) * width);
                  if (std::FILE* m =
                          std::fopen((dir + "/idx-meta.txt").c_str(), "w")) {
                    std::fprintf(m,
                                 "layer %u\nstart_pos %u\nsparse %u\nheads "
                                 "%u\nwidth %u\npool_count %u\nkpool "
                                 "%u\nmax_pools %u\ntop_k %u\nweight_scale "
                                 "%.17g\n",
                                 il, start_pos + fast, sparse, indexer_heads,
                                 width, st.pool_count, kpool, max_pools,
                                 config_.indexer_top_k,
                                 1.0 / std::sqrt(static_cast<double>(
                                          width * indexer_heads)));
                    std::fclose(m);
                  }
                  std::fprintf(stderr,
                               "[idx-dump] layer %u, chunk %u: %u queries, %u "
                               "pool rows written\n",
                               il, dump_chunk, sparse, st.pool_count);
                } catch (const std::exception& error) {
                  std::fprintf(stderr, "idx dump failed: %s\n", error.what());
                }
              }
            }
            const bool use_f16pool = step5b_idx_f16pool_ && width == 128u &&
                                     st.pool_f16 != nullptr &&
                                     st.pool_norm != nullptr;
            const float idx_wscale =
                1.0F / std::sqrt(static_cast<float>(width * indexer_heads));
            if (use_f16pool) {
              SyncIndexerPoolF16(st, st.pool_count, width);
              CheckKernel(
                  hy4_indexer_select_batch_f16pool(
                      b_idx_iq_ + static_cast<std::size_t>(fast) *
                                      indexer_heads * width,
                      b_idx_weights_ +
                          static_cast<std::size_t>(fast) * indexer_heads,
                      st.pool, st.pool_f16, st.pool_norm, b_idx_pool_counts_,
                      sparse, st.pool_count, indexer_heads, width, idx_wscale,
                      max_pools, config_.indexer_top_k, kpool, start_pos + fast,
                      mask_cells, b_idx_scores_batch_, b_idx_selected_batch_,
                      b_mask_cells_ +
                          static_cast<std::size_t>(fast) * mask_cells),
                  "batch indexer selection");
            } else {
              CheckKernel(
                  hy4_indexer_select_batch(
                      b_idx_iq_ + static_cast<std::size_t>(fast) *
                                      indexer_heads * width,
                      b_idx_weights_ +
                          static_cast<std::size_t>(fast) * indexer_heads,
                      st.pool, b_idx_pool_counts_, sparse, st.pool_count,
                      indexer_heads, width, idx_wscale, max_pools,
                      config_.indexer_top_k, kpool, start_pos + fast,
                      mask_cells, b_idx_scores_batch_, b_idx_selected_batch_,
                      b_mask_cells_ +
                          static_cast<std::size_t>(fast) * mask_cells),
                  "batch indexer selection");
            }
            // HY4_DUMP_CELLS=<layer> writes the cells every sparse token of
            // the chunk's first pass selected, to measure how much
            // neighbouring tokens share. A failure here is only a log line:
            // nothing may throw into the pair's exchange sequence.
            if (const char* dump_cells = std::getenv("HY4_DUMP_CELLS")) {
              try {
                if (static_cast<std::uint32_t>(std::atoi(dump_cells)) == il &&
                    start_pos == 0 && sparse_batch && fast < T &&
                    batch_cell_counts.size() == T - fast) {
                  const std::uint32_t rows = T - fast;
                  std::vector<std::int32_t> cells(
                      static_cast<std::size_t>(rows) * mask_cells);
                  Check(hipMemcpy(cells.data(),
                                  b_mask_cells_ + static_cast<std::size_t>(fast) * mask_cells,
                                  cells.size() * sizeof(std::int32_t),
                                  hipMemcpyDeviceToHost),
                        "cells dump copy");
                  char path[160];
                  std::snprintf(path, sizeof(path),
                                "%s/gufo-ops/hy4/cells-L%u.bin",
                                std::getenv("HOME") ? std::getenv("HOME") : ".",
                                il);
                  if (std::FILE* fd = std::fopen(path, "wb")) {
                    const std::uint32_t header[3] = {rows, mask_cells,
                                                     kpool};
                    std::fwrite(header, sizeof(header), 1, fd);
                    std::fwrite(batch_cell_counts.data(),
                                sizeof(std::uint32_t), rows, fd);
                    std::fwrite(cells.data(), sizeof(std::int32_t),
                                cells.size(), fd);
                    std::fclose(fd);
                    std::fprintf(stderr, "[cells] layer %u: %u rows, %u cells each, first position %u\n", il, rows, mask_cells, start_pos + fast);
                  }
                }
              } catch (const std::exception& error) {
                std::fprintf(stderr, "[cells] dump failed: %s\n", error.what());
              } catch (...) {
                std::fprintf(stderr, "[cells] dump failed\n");
              }
            }
            if (layer_probes_) {
              Check(hipMemcpyAsync(
                        row_cells_ + static_cast<std::size_t>(il) * archive_cells_,
                        b_mask_cells_ + static_cast<std::size_t>(T - 1) * mask_cells,
                        mask_cells * sizeof(std::int32_t),
                        hipMemcpyDeviceToDevice, nullptr),
                    "row cells archive");
            }
          }
        } else {
          for (std::uint32_t t = 0; t < T; ++t) {
            const std::uint32_t pos = start_pos + t;
            const std::uint32_t group_start = pos - (pos % kpool);
            if (t < fast) continue;
            RopeTailTokens(*current_,
                           b_idx_iq_ + static_cast<std::size_t>(t) *
                                           indexer_heads * width,
                           1, indexer_heads, width, rot, pos, theta,
                           "batch indexer q rope");
            const std::uint32_t n_pool =
                std::min<std::uint32_t>(st.pool_count, (pos + 1) / kpool);
            std::uint32_t n_top = 0;
            if (n_pool > 0) {
              n_top = std::min(n_pool, max_pools);
              CheckKernel(
                  hy4_indexer_scores(
                      b_idx_iq_ + static_cast<std::size_t>(t) *
                                      indexer_heads * width,
                      b_idx_weights_ + static_cast<std::size_t>(t) *
                                           indexer_heads,
                      st.pool, n_pool, indexer_heads, width,
                      1.0F / std::sqrt(static_cast<float>(width *
                                                        indexer_heads)),
                      idx_scores_),
                  "batch indexer scores");
              CheckKernel(hy4_indexer_topk(idx_scores_, idx_used_,
                                           idx_selected_, n_pool, n_top),
                          "batch indexer topk");
            }
            const std::uint32_t group_cells = pos - group_start + 1;
            const std::uint32_t n_cells = std::min<std::uint32_t>(
                n_top * kpool + group_cells, config_.indexer_top_k);
            if (masked_tail) {
              CheckKernel(
                  hy4_indexer_cells_strided(
                      idx_selected_, n_top, kpool, group_start, pos,
                      b_mask_cells_ +
                          static_cast<std::size_t>(t - fast) * mask_cells,
                      n_cells, mask_cells),
                  "batch indexer cells");
            } else {
              CheckKernel(hy4_indexer_cells(idx_selected_, n_top, kpool,
                                            group_start, pos, idx_cells_,
                                            n_cells),
                          "batch indexer cells");
              CheckKernel(
                  (LayerUsesQ8Kv(il) ? hy4_mla_attention_cells_q8kv_buf
                                     : hy4_mla_attention_cells_f16_buf)(
                      b_q_abs_ + static_cast<std::size_t>(t) * l.heads *
                                      kv_width,
                      current_->kv_cache[il], l.attn_sinks.as<float>(), 1,
                      n_cells, idx_cells_, l.heads, kv_width,
                      config_.kv_lora_rank,
                      1.0F / std::sqrt(static_cast<float>(
                                 config_.key_length_mla)),
                      b_attn_heads_ + static_cast<std::size_t>(t) * l.heads *
                                          config_.kv_lora_rank,
                      scores_),
                  "batch indexed mla attention");
            }
          }
        }
        }
        if (prefill_timing) {
          Check(hipEventRecord(idx_ev[2]), "indexer timing event 2");
          idx_ev_split = true;
        }
        if (fast < T && (sparse_batch || masked_tail)) {
          CaptureDflyBatchSelections(*current_, il, T, fast, b_mask_cells_,
                                     mask_cells, sparse_batch);
          capture_in_pass_taps(il, T, fast, b_mask_cells_, mask_cells,
                               sparse_batch, 0u);
        } else {
          // No selection exists: the drafter uses its full-prefix fallback.
          current_->dfly_tap_rows = 0;
        }
        const bool fused_attn =
            use_fused_attn && (sparse_batch || fast == T);
        const bool out_half_ok =
            !batch_mode && !nan_check && !Hy4DumpBatchLayers() &&
            !SlicedExchangeEligible(T, min_slice_out_rows) && up16_enabled_ &&
            T >= 128u && !NoStep7() && !NoStep7Proj() &&
            !Hy4FileExists("/tmp/hy4-no-wv-f16") &&
            !Hy4FileExists("/tmp/hy4-no-fused-attn-gate") &&
            l.wv_b.type == GgmlType::kQ8_0 &&
            l.attn_gate.type == GgmlType::kQ8_0 &&
            l.wo.type == GgmlType::kQ8_0 && layer_v_dim % 256u == 0u &&
            hidden % 256u == 0u;
        if (fused_attn) {
          // One fused kernel walks each token's own causal, windowed or
          // selected keys with FP32 online softmax; no score matrix is
          // materialised.  Tokens below the selection window ignore `sel`.
          if (out_half_ok || decode_heads_half_eligible) {
            CheckKernel((LayerUsesQ8Kv(il)
                             ? hy4_mla_prefill_q8kv_out_half
                             : hy4_mla_prefill_f16_out_half)(
                            b_q_abs_half_, current_->kv_cache[il], context_, 0,
                            static_cast<std::int32_t>(start_pos), 0,
                            fast < T ? b_mask_cells_ : nullptr, mask_cells,
                            l.attn_sinks.as<float>(),
                            1.0F / std::sqrt(static_cast<float>(
                                       config_.key_length_mla)),
                            b_attn_heads_, T, l.heads, kv_width,
                            config_.kv_lora_rank),
                        "fused mla prefill out_half");
            layer_heads_half = true;
          } else {
            CheckKernel((LayerUsesQ8Kv(il) ? hy4_mla_prefill_q8kv
                                           : hy4_mla_prefill_f16)(
                            b_q_abs_half_, current_->kv_cache[il], context_, 0,
                            static_cast<std::int32_t>(start_pos), 0,
                            fast < T ? b_mask_cells_ : nullptr, mask_cells,
                            l.attn_sinks.as<float>(),
                            1.0F / std::sqrt(static_cast<float>(
                                       config_.key_length_mla)),
                            b_attn_heads_, T, l.heads, kv_width,
                            config_.kv_lora_rank),
                        "fused mla prefill");
          }
        }
        if (!fused_attn && fast > 0) {
          batched_causal_attention(il, l, b_attn_heads_, fast, start_pos);
        }
        if (!fused_attn && sparse_batch && fast < T && !masked_tail) {
          const std::uint32_t sparse = T - fast;
          Check(hipMemcpy(b_cell_counts_, batch_cell_counts.data(),
                          static_cast<std::size_t>(sparse) *
                              sizeof(std::uint32_t),
                          hipMemcpyHostToDevice),
                "cell counts upload");
          // The sparse score scratch holds kScoreTokens rows; split the tail
          // so a large chunk never overruns it.
          const std::uint32_t score_cap =
              std::max<std::uint32_t>(config_.sliding_window, 2048);
          const std::uint64_t budget =
              static_cast<std::uint64_t>(kScoreTokens) * max_heads * score_cap;
          const float sparse_scale =
              1.0F / std::sqrt(static_cast<float>(config_.key_length_mla));
          std::uint32_t sdone = 0;
          while (sdone < sparse) {
            std::uint32_t len = sparse - sdone;
            while (len > 1) {
              const std::uint64_t need =
                  static_cast<std::uint64_t>(len) * l.heads * mask_cells;
              if (need <= budget) break;
              const std::uint32_t next = static_cast<std::uint32_t>(
                  budget / (static_cast<std::uint64_t>(l.heads) * mask_cells));
              len = (next >= 1 && next < len) ? next : 1;
            }
            const std::size_t off = static_cast<std::size_t>(fast + sdone);
            CheckKernel(
                (LayerUsesQ8Kv(il) ? hy4_mla_attention_cells_batch_q8kv_buf
                                   : hy4_mla_attention_cells_batch_f16_buf)(
                    b_q_abs_ + off * l.heads * kv_width,
                    current_->kv_cache[il], l.attn_sinks.as<float>(), len,
                    mask_cells, b_mask_cells_ + off * mask_cells,
                    b_cell_counts_ + sdone, l.heads, kv_width,
                    config_.kv_lora_rank, sparse_scale,
                    b_attn_heads_ + off * l.heads * config_.kv_lora_rank,
                    b_scores_),
                "batch sparse mla attention");
            sdone += len;
          }
        }
        if (!fused_attn && masked_tail) {
          const std::uint32_t tail = T - fast;
          const std::uint32_t n_raw = start_pos + T;
          const std::int32_t* tail_cells =
              sparse_batch
                  ? b_mask_cells_ + static_cast<std::size_t>(fast) * mask_cells
                  : b_mask_cells_;
          CheckKernel(hy4_indexer_build_mask(tail_cells, tail, mask_cells,
                                             n_raw, b_key_mask_),
                      "batch indexer mask");
          // The scores scratch holds B*max_heads*max(sw,2048) floats; split the
          // tail so a long context never exceeds it.
          const std::uint32_t score_cap =
              std::max<std::uint32_t>(config_.sliding_window, 2048);
          const std::uint64_t budget =
              static_cast<std::uint64_t>(kScoreTokens) * max_heads *
              score_cap;
          const float masked_scale =
              1.0F / std::sqrt(static_cast<float>(config_.key_length_mla));
          std::uint32_t mdone = 0;
          while (mdone < tail) {
            std::uint32_t len = tail - mdone;
            while (len > 1) {
              const std::uint64_t need =
                  static_cast<std::uint64_t>(len) * l.heads * n_raw;
              if (need <= budget) break;
              const std::uint32_t next = static_cast<std::uint32_t>(
                  budget / (static_cast<std::uint64_t>(l.heads) * n_raw));
              len = (next >= 1 && next < len) ? next : 1;
            }
            const std::size_t off = static_cast<std::size_t>(fast + mdone);
            CheckKernel(hy4_attn_prefill_masked(
                            b_q_abs_ + off * l.heads * kv_width,
                            current_->kv_cache[il], l.attn_sinks.as<float>(),
                            len, n_raw, start_pos + fast + mdone,
                            b_key_mask_ + static_cast<std::size_t>(mdone) * n_raw,
                            l.heads, kv_width, config_.kv_lora_rank,
                            masked_scale, b_scores_,
                            b_attn_heads_ + off * l.heads *
                                                config_.kv_lora_rank,
                            nullptr),
                        "batch masked mla attention");
            mdone += len;
          }
        }
        }
        if (prefill_timing) {
          Check(hipEventRecord(idx_ev[3]), "indexer timing event 3");
          if (idx_ev_split) {
            indexer_events.push_back(
                {idx_ev[0], idx_ev[1], idx_ev[2], idx_ev[3]});
          } else {
            // A batched pass selects per token: no split to keep.
            for (const hipEvent_t ev : idx_ev) {
              if (ev != nullptr) {
                Check(hipEventDestroy(ev), "indexer event free");
              }
            }
          }
        }
        if (expert_timing) {
          ex_sync("attention timing sync");
          p_idx_ms += std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - p_attn0)
                          .count();
        }
      } else if (l.is_swa) {
        // Sliding-window layers run in 128-token query blocks.  Each block
        // sees one window plus its own span; the score scratch stays small
        // and the first tokens of a chunk keep their full lookback instead
        // of being masked out by a bare 512-row ring.
        constexpr std::uint32_t kSwaQueryBlock = 128;
        const std::uint32_t window = config_.sliding_window;
        const float mla_scale =
            1.0F / std::sqrt(static_cast<float>(config_.key_length_mla));
        if (tree_mode) {
          if (decode_heads_half_eligible) {
            CheckKernel(
                hy4_mla_prefill_tree_f16_out_half(
                    b_q_abs_half_, current_->kv_cache[il], tree_q_pos_dev_,
                    tree_anc_dev_, static_cast<std::int32_t>(start_pos),
                    cache_rows, 0, window, nullptr, 0,
                    l.attn_sinks.as<float>(), mla_scale, b_attn_heads_, T,
                    l.heads, kv_width, config_.kv_lora_rank),
                "tree swa prefill out_half");
            layer_heads_half = true;
          } else {
            CheckKernel(
                hy4_mla_prefill_tree_f16(
                    b_q_abs_half_, current_->kv_cache[il], tree_q_pos_dev_,
                    tree_anc_dev_, static_cast<std::int32_t>(start_pos),
                    cache_rows, 0, window, nullptr, 0,
                    l.attn_sinks.as<float>(), mla_scale, b_attn_heads_, T,
                    l.heads, kv_width, config_.kv_lora_rank),
                "tree swa prefill");
          }
        } else if (batch_tree_mode) {
          // Step 29 Track 3: one fused multi-session launch instead of one per
          // session; the per-session loop stays for the old path.
          const bool fused_tree =
              batch_tree_fused_base && !LayerUsesQ8Kv(il);
          for (std::size_t s = 0; s < batch_states_.size(); ++s) {
            const std::uint32_t begin = batch_tree_runs_[s][0];
            const std::uint32_t m_s = batch_tree_runs_[s][1] - begin;
            const std::uint32_t sp = batch_tree_start_pos_[s];
            State& st_s = *batch_states_[s];
            // Step 29 Track 3: the fused path launches once after this loop.
            if (fused_tree) {
            } else if (decode_heads_half_eligible) {
              CheckKernel(
                  hy4_mla_prefill_tree_f16_out_half(
                      b_q_abs_half_ +
                          static_cast<std::size_t>(begin) * l.heads * kv_width,
                      st_s.kv_cache[il], batch_tree_q_pos_dev_ + begin,
                      batch_tree_anc_dev_ + begin,
                      static_cast<std::int32_t>(sp), cache_rows, 0, window,
                      nullptr, 0, l.attn_sinks.as<float>(), mla_scale,
                      static_cast<void*>(
                          reinterpret_cast<__half*>(b_attn_heads_) +
                          static_cast<std::size_t>(begin) * l.heads *
                              config_.kv_lora_rank),
                      m_s, l.heads, kv_width, config_.kv_lora_rank),
                  "batch tree swa prefill out_half");
              layer_heads_half = true;
            } else {
              CheckKernel(
                  hy4_mla_prefill_tree_f16(
                      b_q_abs_half_ +
                          static_cast<std::size_t>(begin) * l.heads * kv_width,
                      st_s.kv_cache[il], batch_tree_q_pos_dev_ + begin,
                      batch_tree_anc_dev_ + begin,
                      static_cast<std::int32_t>(sp), cache_rows, 0, window,
                      nullptr, 0, l.attn_sinks.as<float>(), mla_scale,
                      b_attn_heads_ + static_cast<std::size_t>(begin) *
                                          l.heads * config_.kv_lora_rank,
                      m_s, l.heads, kv_width, config_.kv_lora_rank),
                  "batch tree swa prefill");
            }
          }
          // Step 29 Track 3: ONE fused multi-session SLiding-window tree
          // attention over the whole pass; every session keeps its own ring
          // window, so the arithmetic is the per-session loop's.
          if (fused_tree) {
            const std::uint32_t max_keys_hint =
                std::min<std::uint32_t>(window, batch_kv_max_pos + 1u);
            if (decode_heads_half_eligible) {
              CheckKernel(
                  hy4_mla_prefill_tree_multi_f16_out_half(
                      b_q_abs_half_,
                      const_cast<const void* const*>(
                          batch_kv_dev->kv_by_layer[il]),
                      batch_kv_dev->tok_state, batch_tree_q_pos_dev_,
                      batch_tree_anc_dev_, batch_kv_dev->tree_base_by_state,
                      batch_kv_dev->tree_end_by_state, cache_rows, 0, window,
                      nullptr, 0, l.attn_sinks.as<float>(), mla_scale,
                      static_cast<void*>(b_attn_heads_), T, l.heads, kv_width,
                      config_.kv_lora_rank, max_keys_hint),
                  "batch tree swa prefill multi out_half");
              layer_heads_half = true;
            } else {
              CheckKernel(
                  hy4_mla_prefill_tree_multi_f16(
                      b_q_abs_half_,
                      const_cast<const void* const*>(
                          batch_kv_dev->kv_by_layer[il]),
                      batch_kv_dev->tok_state, batch_tree_q_pos_dev_,
                      batch_tree_anc_dev_, batch_kv_dev->tree_base_by_state,
                      batch_kv_dev->tree_end_by_state, cache_rows, 0, window,
                      nullptr, 0, l.attn_sinks.as<float>(), mla_scale,
                      b_attn_heads_, T, l.heads, kv_width,
                      config_.kv_lora_rank, max_keys_hint),
                  "batch tree swa prefill multi");
            }
          }
        } else if (batch_mode) {
          if (use_mla_multi && state_runs.size() >= 2 &&
              T <= kBatchMetaMaxTokens &&
              batch_states_.size() <= kBatchMetaMaxStates) {
            const void* const* swa_kv_ptrs = nullptr;
            const std::uint32_t* swa_tok_state = nullptr;
            const std::int32_t* swa_q_pos = nullptr;
            std::uint32_t max_pos = 0;
            if (batch_kv_dev != nullptr) {
              swa_kv_ptrs =
                  const_cast<const void* const*>(batch_kv_dev->kv_by_layer[il]);
              swa_tok_state = batch_kv_dev->tok_state;
              swa_q_pos = batch_kv_dev->q_pos;
              max_pos = batch_kv_max_pos;
            } else {
              BatchLayerMeta* dmeta =
                  UploadMlaBatchMeta(il, tok_state, tok_pos, &max_pos);
              swa_kv_ptrs = dmeta->kv_by_state;
              swa_tok_state = dmeta->tok_state;
              swa_q_pos = dmeta->q_pos;
            }
            const std::uint32_t max_keys_hint =
                std::min<std::uint32_t>(window, max_pos + 1);
            if (layer_heads_half || decode_heads_half_eligible) {
              CheckKernel(
                  hy4_mla_prefill_f16_multi_out_half(
                      b_q_abs_half_, swa_kv_ptrs, swa_tok_state, swa_q_pos,
                      cache_rows, 0, window, nullptr, 0,
                      l.attn_sinks.as<float>(), mla_scale, b_attn_heads_, T,
                      l.heads, kv_width, config_.kv_lora_rank, max_keys_hint),
                  "batch fused swa prefill multi out_half");
              layer_heads_half = true;
            } else {
              CheckKernel(
                  hy4_mla_prefill_f16_multi(
                      b_q_abs_half_, swa_kv_ptrs, swa_tok_state, swa_q_pos,
                      cache_rows, 0, window, nullptr, 0,
                      l.attn_sinks.as<float>(), mla_scale, b_attn_heads_, T,
                      l.heads, kv_width, config_.kv_lora_rank, max_keys_hint),
                  "batch fused swa prefill multi");
            }
          } else if (use_fused_attn) {
            for (const auto& run : state_runs) {
              const std::uint32_t begin = run[0];
              const std::uint32_t rows = run[1] - begin;
              State& s = *batch_states_[run[2]];
              if (layer_heads_half) {
                CheckKernel(
                    hy4_mla_prefill_f16_out_half(
                        b_q_abs_half_ +
                            static_cast<std::size_t>(begin) * l.heads *
                                kv_width,
                        s.kv_cache[il], cache_rows, 0,
                        static_cast<std::int32_t>(tok_pos[begin]), window,
                        nullptr, 0, l.attn_sinks.as<float>(), mla_scale,
                        static_cast<void*>(
                            reinterpret_cast<__half*>(b_attn_heads_) +
                            static_cast<std::size_t>(begin) * l.heads *
                                config_.kv_lora_rank),
                        rows, l.heads, kv_width, config_.kv_lora_rank),
                    "batch fused swa prefill out_half");
              } else {
                CheckKernel(hy4_mla_prefill_f16(
                                b_q_abs_half_ +
                                    static_cast<std::size_t>(begin) * l.heads *
                                        kv_width,
                                s.kv_cache[il], cache_rows, 0,
                                static_cast<std::int32_t>(tok_pos[begin]),
                                window, nullptr, 0,
                                l.attn_sinks.as<float>(), mla_scale,
                                b_attn_heads_ +
                                    static_cast<std::size_t>(begin) * l.heads *
                                        config_.kv_lora_rank,
                                rows, l.heads, kv_width, config_.kv_lora_rank),
                            "batch fused swa prefill");
              }
            }
          } else {
            for (std::uint32_t t = 0; t < T; ++t) {
              State& s = *batch_states_[tok_state[t]];
              if (layer_heads_half) {
                CheckKernel(
                    hy4_mla_prefill_f16_out_half(
                        b_q_abs_half_ +
                            static_cast<std::size_t>(t) * l.heads * kv_width,
                        s.kv_cache[il], cache_rows, 0,
                        static_cast<std::int32_t>(tok_pos[t]), window, nullptr,
                        0, l.attn_sinks.as<float>(), mla_scale,
                        static_cast<void*>(
                            reinterpret_cast<__half*>(b_attn_heads_) +
                            static_cast<std::size_t>(t) * l.heads *
                                config_.kv_lora_rank),
                        1, l.heads, kv_width, config_.kv_lora_rank),
                    "batch fused swa prefill out_half");
              } else {
                CheckKernel(hy4_mla_prefill_f16(
                                b_q_abs_half_ + static_cast<std::size_t>(t) *
                                                    l.heads * kv_width,
                                s.kv_cache[il], cache_rows, 0,
                                static_cast<std::int32_t>(tok_pos[t]), window,
                                nullptr, 0, l.attn_sinks.as<float>(), mla_scale,
                                b_attn_heads_ + static_cast<std::size_t>(t) *
                                                    l.heads *
                                                    config_.kv_lora_rank,
                                1, l.heads, kv_width, config_.kv_lora_rank),
                            "batch fused swa prefill");
              }
            }
          }
        } else if (use_fused_attn) {
          const bool swa_out_half =
              !batch_mode && !nan_check && !Hy4DumpBatchLayers() &&
              !SlicedExchangeEligible(T, min_slice_out_rows) && up16_enabled_ &&
              T >= 128u && !NoStep7() && !NoStep7Proj() &&
              !Hy4FileExists("/tmp/hy4-no-wv-f16") &&
              !Hy4FileExists("/tmp/hy4-no-fused-attn-gate") &&
              l.wv_b.type == GgmlType::kQ8_0 &&
              l.attn_gate.type == GgmlType::kQ8_0 &&
              l.wo.type == GgmlType::kQ8_0 && layer_v_dim % 256u == 0u &&
              hidden % 256u == 0u;
          if (swa_out_half || decode_heads_half_eligible) {
            CheckKernel(hy4_mla_prefill_f16_out_half(
                            b_q_abs_half_, current_->kv_cache[il], cache_rows,
                            0, static_cast<std::int32_t>(start_pos), window,
                            nullptr, 0, l.attn_sinks.as<float>(), mla_scale,
                            b_attn_heads_, T, l.heads, kv_width,
                            config_.kv_lora_rank),
                        "fused swa prefill out_half");
            layer_heads_half = true;
          } else {
            CheckKernel(hy4_mla_prefill_f16(
                            b_q_abs_half_, current_->kv_cache[il], cache_rows,
                            0, static_cast<std::int32_t>(start_pos), window,
                            nullptr, 0, l.attn_sinks.as<float>(), mla_scale,
                            b_attn_heads_, T, l.heads, kv_width,
                            config_.kv_lora_rank),
                        "fused swa prefill");
          }
        } else {
          for (std::uint32_t s0 = 0; s0 < T; s0 += kSwaQueryBlock) {
            const std::uint32_t qt = std::min(kSwaQueryBlock, T - s0);
            const std::uint32_t n_all =
                std::min<std::uint32_t>(start_pos + s0 + qt, cache_rows);
            const std::uint32_t cs_all = start_pos + s0 + qt - n_all;
            const std::uint32_t q_first = start_pos + s0;
            const std::uint32_t lower =
                window != 0 && q_first + 1 > window ? q_first + 1 - window : 0;
            const std::uint32_t skip = lower > cs_all ? lower - cs_all : 0;
            CheckKernel(hy4_mla_attention_ring_f16_buf(
                            b_q_abs_ + static_cast<std::size_t>(s0) * l.heads *
                                            kv_width,
                            current_->kv_cache[il], l.attn_sinks.as<float>(),
                            qt, n_all - skip, q_first, cs_all + skip, l.heads,
                            kv_width, config_.kv_lora_rank, window, cache_rows,
                            mla_scale,
                            b_attn_heads_ + static_cast<std::size_t>(s0) *
                                                l.heads * config_.kv_lora_rank,
                            b_scores_),
                        "batch swa attention");
          }
        }
      } else {
        if (tree_mode) {
          CheckKernel(
              (LayerUsesQ8Kv(il) ? hy4_mla_prefill_tree_q8kv
                                 : hy4_mla_prefill_tree_f16)(
                  b_q_abs_half_, current_->kv_cache[il], tree_q_pos_dev_,
                  tree_anc_dev_, static_cast<std::int32_t>(start_pos), context_,
                  0, 0, nullptr, 0, l.attn_sinks.as<float>(),
                  1.0F / std::sqrt(static_cast<float>(config_.key_length_mla)),
                  b_attn_heads_, T, l.heads, kv_width, config_.kv_lora_rank),
              "tree dense prefill");
        } else if (batch_tree_mode) {
          const float mla_scale =
              1.0F / std::sqrt(static_cast<float>(config_.key_length_mla));
          // Step 29 Track 3: one fused multi-session launch instead of one per
          // session; the per-session loop stays for the old path.
          const bool fused_tree =
              batch_tree_fused_base && !LayerUsesQ8Kv(il);
          for (std::size_t s = 0; s < batch_states_.size(); ++s) {
            const std::uint32_t begin = batch_tree_runs_[s][0];
            const std::uint32_t m_s = batch_tree_runs_[s][1] - begin;
            const std::uint32_t sp = batch_tree_start_pos_[s];
            State& st_s = *batch_states_[s];
            // Step 29 Track 3: the fused path launches once after this loop.
            if (fused_tree) {
            } else if (decode_heads_half_eligible) {
              CheckKernel(
                  (LayerUsesQ8Kv(il) ? hy4_mla_prefill_tree_q8kv_out_half
                                     : hy4_mla_prefill_tree_f16_out_half)(
                      b_q_abs_half_ +
                          static_cast<std::size_t>(begin) * l.heads * kv_width,
                      st_s.kv_cache[il], batch_tree_q_pos_dev_ + begin,
                      batch_tree_anc_dev_ + begin,
                      static_cast<std::int32_t>(sp), context_, 0, 0, nullptr, 0,
                      l.attn_sinks.as<float>(), mla_scale,
                      static_cast<void*>(
                          reinterpret_cast<__half*>(b_attn_heads_) +
                          static_cast<std::size_t>(begin) * l.heads *
                              config_.kv_lora_rank),
                      m_s, l.heads, kv_width, config_.kv_lora_rank),
                  "batch tree dense prefill out_half");
              layer_heads_half = true;
            } else {
              CheckKernel(
                  (LayerUsesQ8Kv(il) ? hy4_mla_prefill_tree_q8kv
                                     : hy4_mla_prefill_tree_f16)(
                      b_q_abs_half_ +
                          static_cast<std::size_t>(begin) * l.heads * kv_width,
                      st_s.kv_cache[il], batch_tree_q_pos_dev_ + begin,
                      batch_tree_anc_dev_ + begin,
                      static_cast<std::int32_t>(sp), context_, 0, 0, nullptr, 0,
                      l.attn_sinks.as<float>(), mla_scale,
                      b_attn_heads_ + static_cast<std::size_t>(begin) *
                                          l.heads * config_.kv_lora_rank,
                      m_s, l.heads, kv_width, config_.kv_lora_rank),
                  "batch tree dense prefill");
            }
          }
          // Step 29 Track 3: ONE fused multi-session dense tree attention
          // over the whole pass.
          if (fused_tree) {
            const std::uint32_t max_keys_hint = batch_kv_max_pos + 1u;
            if (decode_heads_half_eligible) {
              CheckKernel(
                  hy4_mla_prefill_tree_multi_f16_out_half(
                      b_q_abs_half_,
                      const_cast<const void* const*>(
                          batch_kv_dev->kv_by_layer[il]),
                      batch_kv_dev->tok_state, batch_tree_q_pos_dev_,
                      batch_tree_anc_dev_, batch_kv_dev->tree_base_by_state,
                      batch_kv_dev->tree_end_by_state, context_, 0, 0, nullptr,
                      0, l.attn_sinks.as<float>(), mla_scale,
                      static_cast<void*>(b_attn_heads_), T, l.heads, kv_width,
                      config_.kv_lora_rank, max_keys_hint),
                  "batch tree dense prefill multi out_half");
              layer_heads_half = true;
            } else {
              CheckKernel(
                  hy4_mla_prefill_tree_multi_f16(
                      b_q_abs_half_,
                      const_cast<const void* const*>(
                          batch_kv_dev->kv_by_layer[il]),
                      batch_kv_dev->tok_state, batch_tree_q_pos_dev_,
                      batch_tree_anc_dev_, batch_kv_dev->tree_base_by_state,
                      batch_kv_dev->tree_end_by_state, context_, 0, 0, nullptr,
                      0, l.attn_sinks.as<float>(), mla_scale, b_attn_heads_, T,
                      l.heads, kv_width, config_.kv_lora_rank, max_keys_hint),
                  "batch tree dense prefill multi");
            }
          }
        } else if (batch_mode) {
          const float mla_scale =
              1.0F / std::sqrt(static_cast<float>(config_.key_length_mla));
          if (use_fused_attn) {
            for (const auto& run : state_runs) {
              const std::uint32_t begin = run[0];
              const std::uint32_t rows = run[1] - begin;
              State& s = *batch_states_[run[2]];
              if (layer_heads_half) {
                CheckKernel(
                    (LayerUsesQ8Kv(il) ? hy4_mla_prefill_q8kv_out_half
                                       : hy4_mla_prefill_f16_out_half)(
                        b_q_abs_half_ +
                            static_cast<std::size_t>(begin) * l.heads *
                                kv_width,
                        s.kv_cache[il], cache_rows, 0,
                        static_cast<std::int32_t>(tok_pos[begin]), 0, nullptr,
                        0, l.attn_sinks.as<float>(), mla_scale,
                        static_cast<void*>(
                            reinterpret_cast<__half*>(b_attn_heads_) +
                            static_cast<std::size_t>(begin) * l.heads *
                                config_.kv_lora_rank),
                        rows, l.heads, kv_width, config_.kv_lora_rank),
                    "batch fused dense prefill out_half");
              } else {
                CheckKernel((LayerUsesQ8Kv(il) ? hy4_mla_prefill_q8kv
                                               : hy4_mla_prefill_f16)(
                                b_q_abs_half_ +
                                    static_cast<std::size_t>(begin) * l.heads *
                                        kv_width,
                                s.kv_cache[il], cache_rows, 0,
                                static_cast<std::int32_t>(tok_pos[begin]), 0,
                                nullptr, 0, l.attn_sinks.as<float>(), mla_scale,
                                b_attn_heads_ +
                                    static_cast<std::size_t>(begin) * l.heads *
                                        config_.kv_lora_rank,
                                rows, l.heads, kv_width, config_.kv_lora_rank),
                            "batch fused dense prefill");
              }
            }
          } else {
            for (std::uint32_t t = 0; t < T; ++t) {
              State& s = *batch_states_[tok_state[t]];
              if (layer_heads_half) {
                CheckKernel(
                    (LayerUsesQ8Kv(il) ? hy4_mla_prefill_q8kv_out_half
                                       : hy4_mla_prefill_f16_out_half)(
                        b_q_abs_half_ +
                            static_cast<std::size_t>(t) * l.heads * kv_width,
                        s.kv_cache[il], cache_rows, 0,
                        static_cast<std::int32_t>(tok_pos[t]), 0, nullptr, 0,
                        l.attn_sinks.as<float>(), mla_scale,
                        static_cast<void*>(
                            reinterpret_cast<__half*>(b_attn_heads_) +
                            static_cast<std::size_t>(t) * l.heads *
                                config_.kv_lora_rank),
                        1, l.heads, kv_width, config_.kv_lora_rank),
                    "batch fused dense prefill out_half");
              } else {
                CheckKernel((LayerUsesQ8Kv(il) ? hy4_mla_prefill_q8kv
                                               : hy4_mla_prefill_f16)(
                                b_q_abs_half_ + static_cast<std::size_t>(t) *
                                                    l.heads * kv_width,
                                s.kv_cache[il], cache_rows, 0,
                                static_cast<std::int32_t>(tok_pos[t]), 0,
                                nullptr, 0, l.attn_sinks.as<float>(), mla_scale,
                                b_attn_heads_ + static_cast<std::size_t>(t) *
                                                    l.heads *
                                                    config_.kv_lora_rank,
                                1, l.heads, kv_width, config_.kv_lora_rank),
                            "batch fused dense prefill");
              }
            }
          }
        } else if (use_fused_attn) {
          CheckKernel((LayerUsesQ8Kv(il) ? hy4_mla_prefill_q8kv
                                         : hy4_mla_prefill_f16)(
                          b_q_abs_half_, current_->kv_cache[il], cache_rows, 0,
                          static_cast<std::int32_t>(start_pos), 0, nullptr, 0,
                          l.attn_sinks.as<float>(),
                          1.0F / std::sqrt(static_cast<float>(
                                     config_.key_length_mla)),
                          b_attn_heads_, T, l.heads, kv_width,
                          config_.kv_lora_rank),
                      "fused dense prefill");
        } else {
          batched_causal_attention(il, l, b_attn_heads_, T, start_pos);
        }
      }
      if (expert_timing) {
        ex_sync("attention timing sync");
        const double span = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - p_attn0)
                                .count();
        if (l.is_swa) {
          p_swa_ms += span;
        } else if (!l.owns_indexer) {
          p_dense_ms += span;
        }
      }

      if (prefill_timing) {
        Check(hipEventRecord(pf_ev[3]), "prefill event 3");
      }
      if (Hy4DumpBatchLayers()) {
        Check(hipDeviceSynchronize(), "batch attn heads sync");
        char path[128];
        std::snprintf(path, sizeof(path), "/tmp/hy4-batch-heads%u.bin", il);
        FILE* fd = std::fopen(path, "wb");
        if (fd != nullptr) {
          std::fwrite(b_attn_heads_, sizeof(float),
                      static_cast<std::size_t>(T) * l.heads *
                          config_.kv_lora_rank, fd);
          std::fclose(fd);
        }
      }
      if (nan_check) {
        const std::uint32_t rows = NanProbeRows(T, il, 10);
        const std::size_t first = static_cast<std::size_t>(T - rows);
        const std::size_t width = static_cast<std::size_t>(l.heads) *
                                  config_.kv_lora_rank;
        NanProbe(il * kNanProbes + 10, b_attn_heads_ + first * width,
                 static_cast<std::uint32_t>(rows * width));
        Check(hipMemcpyAsync(
                  row_heads_ + static_cast<std::size_t>(il) * archive_heads_ *
                                    config_.kv_lora_rank,
                  b_attn_heads_ + static_cast<std::size_t>(T - 1) * width,
                  width * sizeof(float),
                  hipMemcpyDeviceToDevice, nullptr),
              "row heads archive");
      }
      // End Window W1 before starting this layer's kArAttnOut exchange.
      drain_eng_window();

      float* ffn_post_in = b_ffn_out_;
      auto pf_ffn0 = std::chrono::steady_clock::now();
      const std::uint32_t pipe_chunk_rows =
          ArChunkFloats() % hidden == 0 ? ArChunkFloats() / hidden : 0u;
      const bool use_half_pipe =
          step7_pipe && !l.dense_ffn && up16_enabled_ && norm_f16 != nullptr &&
          hc_reduce_norm_fused && hc_post_mix_fused && hc_fused &&
          pipe_chunk_rows >= 1024u && T >= 1024u &&
          T <= 2u * pipe_chunk_rows && hidden % 256u == 0u &&
          layer_v_dim % 256u == 0u && l.attn_gate.type == GgmlType::kQ8_0 &&
          l.wo.type == GgmlType::kQ8_0 && l.gate_exps.type == GgmlType::kQ4_K &&
          l.up_exps.type == GgmlType::kQ4_K &&
          (l.down_exps.type == GgmlType::kQ6_K ||
           l.down_exps.type == GgmlType::kQ4_K) &&
          use_wmma && use_f16_experts &&
          std::getenv("HY4_DUMP_BATCH_EXPERT") == nullptr &&
          std::getenv("HY4_DUMP_BATCH_MOE") == nullptr;

      if (use_half_pipe) {
        const std::uint32_t T0 = std::min<std::uint32_t>(
            pipe_chunk_rows, ((T + 1u) / 2u + 127u) & ~127u);
        const std::uint32_t T1 = T - T0;
        const bool half0 = UseArF16(
            kArAttnOut,
            static_cast<std::uint32_t>(std::min<std::size_t>(
                static_cast<std::size_t>(T0) * hidden, std::size_t(1) << 20)));
        const bool half1 = UseArF16(
            kArAttnOut,
            static_cast<std::uint32_t>(std::min<std::size_t>(
                static_cast<std::size_t>(T1) * hidden, std::size_t(1) << 20)));
        ArmArProfile();
        if (!ar_samples_.empty()) DrainArProfile();
        std::array<Communicator::QueuedPartial, 2> q_attn{};
        std::array<std::array<hipEvent_t, 4>, 2> prof_attn{};
        for (auto& p : prof_attn) p.fill(nullptr);

        // H0 attn.out -> StartSliced(H0) -> H1 attn.out -> FinishSliced(H0) ->
        // StartSliced(H1).
        ProjectAttnOutRows(l, T0, 0u, 0u, 0u, hidden, layer_v_dim, v_head,
                           b_norm_, nullptr, norm_f16, true, layer_heads_half);
        StartSliced(b_attn_out_, T0 * hidden, &q_attn[0], half0,
                    prof_attn[0].data());

        const std::size_t h1_off = static_cast<std::size_t>(T0) * hidden;
        const std::size_t v1_off = static_cast<std::size_t>(T0) * layer_v_dim;
        const std::size_t heads1_off =
            static_cast<std::size_t>(T0) * l.heads * config_.kv_lora_rank;
        const void* attn_norm_f16_h1 =
            static_cast<const void*>(static_cast<const __half*>(norm_f16) +
                                     h1_off);
        ProjectAttnOutRows(l, T1, h1_off, v1_off, heads1_off, hidden,
                           layer_v_dim, v_head, b_norm_, nullptr,
                           attn_norm_f16_h1, true, layer_heads_half);
        FinishSliced(q_attn[0], b_attn_out_, T0 * hidden, half0, kArAttnOut,
                     prof_attn[0].data());
        StartSliced(b_attn_out_ + h1_off, T1 * hidden, &q_attn[1], half1,
                    prof_attn[1].data());

        const std::uint32_t latent = config_.expert_latent;
        const std::uint32_t used = config_.experts_used;
        const std::uint32_t local_ff = plan_.experts.ff_count;
        const float clamp =
            il < config_.swiglu_clamp_exp.size()
                ? config_.swiglu_clamp_exp[il]
                : 0.0F;
        const DeviceTensor router_eff =
            MaybeMirrorF32AsQ8(RouterFor(l, T), config_.num_experts, T, hidden);

        const auto run_router_rdown_slice = [&](std::uint32_t row0,
                                                std::uint32_t rows) {
          const void* nf16 = static_cast<const void*>(
              static_cast<const __half*>(b_norm_f16_) +
              static_cast<std::size_t>(row0) * hidden);
          float* r_logits = b_router_logits_ +
                            static_cast<std::size_t>(row0) * config_.num_experts;
          float* r_in = b_routed_in_ + static_cast<std::size_t>(row0) * latent;
          DenseMatmulN(router_eff,
                       b_norm_ + static_cast<std::size_t>(row0) * hidden,
                       r_logits, config_.num_experts, rows, hidden, nullptr,
                       nf16);
          DenseMatmulN(l.routed_down,
                       b_norm_ + static_cast<std::size_t>(row0) * hidden,
                       r_in, latent, rows, hidden, nullptr, nf16);
          CheckKernel(
              hy4_router_topk(
                  r_logits,
                  l.router_bias.empty() ? nullptr : l.router_bias.as<float>(),
                  rows, config_.num_experts, used, config_.expert_weights_scale,
                  b_selected_ + static_cast<std::size_t>(row0) * used,
                  b_router_weights_ + static_cast<std::size_t>(row0) * used),
              "batch router slice");
          qrocm::NarrowActivations(
              r_in, moe_x_half_ + static_cast<std::size_t>(row0) * latent,
              false, static_cast<std::size_t>(rows) * latent, nullptr);
        };

        const auto run_shared_slice = [&](std::uint32_t row0,
                                          std::uint32_t rows) {
          const void* nf16 = static_cast<const void*>(
              static_cast<const __half*>(b_norm_f16_) +
              static_cast<std::size_t>(row0) * hidden);
          float* sh_mid =
              b_shared_mid_ + static_cast<std::size_t>(row0) * config_.expert_ff;
          float* sh_out =
              b_shared_out_ + static_cast<std::size_t>(row0) * hidden;
          if (rows >= 128u && l.down_shexp.type == GgmlType::kQ8_0 &&
              config_.expert_ff % 256 == 0 &&
              !Hy4FileExists("/tmp/hy4-no-dual-swiglu") &&
              gufo::hip::TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
                  l.gate_shexp.type, l.up_shexp.type, l.gate_shexp.data,
                  l.up_shexp.data, nf16, sh_mid, rows, config_.expert_ff,
                  hidden, nullptr)) {
            gufo::hip::LaunchBatchedQuantGEMMFp16(
                l.down_shexp.type, l.down_shexp.data, sh_mid, sh_out, rows,
                hidden, config_.expert_ff, nullptr);
          } else {
            float* sh_gate = b_shared_gate_ +
                             static_cast<std::size_t>(row0) * config_.expert_ff;
            float* sh_up = b_shared_up_ +
                           static_cast<std::size_t>(row0) * config_.expert_ff;
            DenseMatmulN(l.gate_shexp,
                         b_norm_ + static_cast<std::size_t>(row0) * hidden,
                         sh_gate, config_.expert_ff, rows, hidden, nullptr,
                         nf16);
            DenseMatmulN(l.up_shexp,
                         b_norm_ + static_cast<std::size_t>(row0) * hidden,
                         sh_up, config_.expert_ff, rows, hidden, nullptr, nf16);
            CheckKernel(hy4_swiglu_clamp(
                            sh_gate, sh_up, sh_mid, rows * config_.expert_ff,
                            std::numeric_limits<float>::infinity()),
                        "batch shared swiglu slice");
            DenseMatmulN(l.down_shexp, sh_mid, sh_out, hidden, rows,
                         config_.expert_ff);
          }
        };

        // Overlap H0 post-attn norms + H0 router/rdown + H0 shared_expert under
        // H1's kArAttnOut RDMA wire transfer!
        CheckKernel(hy4_rms_norm(b_attn_out_, l.attn_post_norm.as<float>(),
                                 b_attn_out_, T0, hidden, config_.rms_eps),
                    "batch attn post norm h0");
        CheckKernel(hy4_hc_post_norm_mix(
                        b_hc_state_, b_attn_out_, b_hc_post_,
                        l.hc_ffn_fn.as<float>(), b_hc_next_, b_hc_mixes_, hc,
                        hidden, T0, 2 * hc, config_.rms_eps),
                    "batch hc attn post mix h0");
        CheckKernel(hy4_hc_mix_batch(b_hc_mixes_, l.hc_ffn_scale.as<float>(),
                                     l.hc_ffn_base.as<float>(), hc, T0,
                                     config_.hc_magnitude, config_.hc_eps,
                                     b_hc_pre_, b_hc_post_),
                    "batch hc ffn mix h0");
        CheckKernel(hy4_hc_reduce_norm(b_hc_next_, b_hc_pre_,
                                       l.ffn_norm.as<float>(), b_norm_, hc,
                                       hidden, T0, config_.rms_eps),
                    "batch hc ffn reduce norm h0");
        gufo::hip::LaunchFloatToFp16(
            b_norm_, b_norm_f16_, static_cast<std::size_t>(T0) * hidden,
            nullptr);
        run_router_rdown_slice(0u, T0);
        run_shared_slice(0u, T0);

        FinishSliced(q_attn[1], b_attn_out_ + h1_off, T1 * hidden, half1,
                     kArAttnOut, prof_attn[1].data());
        if (prefill_timing) {
          Check(hipEventRecord(pf_ev[4]), "prefill event 4");
          pf_attn_ms += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - pf_attn0)
                            .count();
        }
        pf_ffn0 = std::chrono::steady_clock::now();

        // Window W2: stage up to 2 slices of the upcoming Engram layer to fly
        // across USB4 RDMA during H1 norms/router and full-T Routed MoE!
        advance_eng_window(2u);

        const std::size_t hc1_off = static_cast<std::size_t>(T0) * hc * hidden;
        CheckKernel(hy4_rms_norm(b_attn_out_ + h1_off,
                                 l.attn_post_norm.as<float>(),
                                 b_attn_out_ + h1_off, T1, hidden,
                                 config_.rms_eps),
                    "batch attn post norm h1");
        CheckKernel(hy4_hc_post_norm_mix(
                        b_hc_state_ + hc1_off, b_attn_out_ + h1_off,
                        b_hc_post_ + static_cast<std::size_t>(T0) * hc,
                        l.hc_ffn_fn.as<float>(), b_hc_next_ + hc1_off,
                        b_hc_mixes_ + static_cast<std::size_t>(T0) * 2 * hc, hc,
                        hidden, T1, 2 * hc, config_.rms_eps),
                    "batch hc attn post mix h1");
        std::swap(b_hc_state_, b_hc_next_);
        CheckKernel(hy4_hc_mix_batch(
                        b_hc_mixes_ + static_cast<std::size_t>(T0) * 2 * hc,
                        l.hc_ffn_scale.as<float>(), l.hc_ffn_base.as<float>(),
                        hc, T1, config_.hc_magnitude, config_.hc_eps,
                        b_hc_pre_ + static_cast<std::size_t>(T0) * hc,
                        b_hc_post_ + static_cast<std::size_t>(T0) * hc),
                    "batch hc ffn mix h1");
        CheckKernel(hy4_hc_reduce_norm(
                        b_hc_state_ + hc1_off,
                        b_hc_pre_ + static_cast<std::size_t>(T0) * hc,
                        l.ffn_norm.as<float>(), b_norm_ + h1_off, hc, hidden,
                        T1, config_.rms_eps),
                    "batch hc ffn reduce norm h1");
        gufo::hip::LaunchFloatToFp16(
            b_norm_ + h1_off, static_cast<__half*>(b_norm_f16_) + h1_off,
            static_cast<std::size_t>(T1) * hidden, nullptr);
        run_router_rdown_slice(T0, T1);
        if (prefill_timing) {
          Check(hipEventRecord(pf_ev[5]), "prefill event 5");
        }

        const std::size_t slots = static_cast<std::size_t>(T) * used;
        const bool coal_moe =
            !NoStep7Moe() && !Hy4FileExists("/tmp/hy4-host-moe-tiles");
        const std::uint32_t tile_slots = 128u;
        const std::uint32_t gpu_max_tiles = static_cast<std::uint32_t>(
            std::min<std::size_t>(slots,
                                  static_cast<std::size_t>(config_.num_experts) +
                                      slots / tile_slots));
        qrocm::ExpertCounts(b_selected_, moe_counts_, T, config_.num_experts,
                            used, nullptr);
        if (hy4_f16_routed_tiles_gpu_sized(moe_counts_, config_.num_experts,
                                           tile_slots, moe_tiles_,
                                           gpu_max_tiles, nullptr) != 0) {
          throw std::runtime_error("routed f16 gpu tiles failed");
        }
        qrocm::RoutedCompact(b_selected_, moe_counts_, moe_pad_bounds_,
                             moe_cursors_, moe_rows_token_, moe_rows_slot_, T,
                             used, config_.num_experts, nullptr);
        const std::uint64_t expert_bytes_gu =
            static_cast<std::uint64_t>(latent / 256) * 144 * local_ff;
        const std::uint64_t down_block_bytes =
            l.down_exps.type == GgmlType::kQ6_K ? 210u : 144u;
        const std::uint64_t expert_bytes_dn =
            static_cast<std::uint64_t>(local_ff / 256) * down_block_bytes *
            latent;
        if (coal_moe) {
          if (hy4_f16_routed_coalesced(
                  static_cast<int>(l.gate_exps.type), l.gate_exps.data,
                  l.up_exps.data, expert_bytes_gu, moe_x_half_, used,
                  moe_rows_slot_, moe_pad_bounds_, moe_tiles_, gpu_max_tiles,
                  nullptr, clamp > 1e-6F ? clamp : 0.0F, moe_up_half_, local_ff,
                  latent, /*out_half=*/1, nullptr) != 0) {
            throw std::runtime_error("routed f16 coalesced pair failed");
          }
          if (hy4_f16_routed_coalesced(
                  static_cast<int>(l.down_exps.type), l.down_exps.data, nullptr,
                  expert_bytes_dn, moe_up_half_, 1, moe_rows_slot_,
                  moe_pad_bounds_, moe_tiles_, gpu_max_tiles, nullptr, 0.0F,
                  b_expert_down_, latent, local_ff, /*out_half=*/1,
                  nullptr) != 0) {
            throw std::runtime_error("routed f16 coalesced down failed");
          }
          CheckKernel(hy4_moe_weighted_sum_f16(
                          b_expert_down_, b_router_weights_, b_moe_latent_, T,
                          used, latent),
                      "batch expert weighted sum f16");
        } else {
          if (hy4_f16_routed(
                  static_cast<int>(l.gate_exps.type), l.gate_exps.data,
                  l.up_exps.data, expert_bytes_gu, moe_x_half_, used,
                  moe_rows_slot_, moe_pad_bounds_, moe_tiles_, gpu_max_tiles,
                  nullptr, clamp > 1e-6F ? clamp : 0.0F, moe_up_half_, local_ff,
                  latent, nullptr) != 0 ||
              hy4_f16_routed(
                  static_cast<int>(l.down_exps.type), l.down_exps.data, nullptr,
                  expert_bytes_dn, moe_up_half_, 1, moe_rows_slot_,
                  moe_pad_bounds_, moe_tiles_, gpu_max_tiles, nullptr, 0.0F,
                  b_expert_down_, latent, local_ff, nullptr) != 0) {
            throw std::runtime_error("routed f16 pipe fallback failed");
          }
          CheckKernel(hy4_moe_weighted_sum(b_expert_down_, b_router_weights_,
                                           b_moe_latent_, T, used, latent),
                      "batch expert weighted sum");
        }

        // End Window W2 before starting kArLatent.
        drain_eng_window();

        std::vector<Communicator::QueuedPartial> latent_ar;
        std::vector<std::uint32_t> latent_offset, latent_count;
        std::vector<std::uint8_t> latent_half;
        std::vector<std::array<hipEvent_t, 4>> latent_profile;
        ArmArProfile();
        if (!ar_samples_.empty()) DrainArProfile();
        const std::uint32_t latent_floats = T * latent;
        const std::uint32_t chunk_floats =
            std::min(ArChunkFloats(), 24u << 20);
        for (std::uint32_t offset = 0; offset < latent_floats;
             offset += chunk_floats) {
          const std::uint32_t chunk =
              std::min(chunk_floats, latent_floats - offset);
          const bool half = UseArF16(kArLatent, chunk);
          latent_offset.push_back(offset);
          latent_count.push_back(chunk);
          latent_half.push_back(half ? 1 : 0);
          latent_ar.emplace_back();
          latent_profile.emplace_back();
          latent_profile.back().fill(nullptr);
          StartSliced(b_moe_latent_ + offset, chunk, &latent_ar.back(), half,
                      latent_profile.back().data());
        }

        // Overlap H1 shared_expert under kArLatent RDMA wire transfer!
        run_shared_slice(T0, T1);

        for (std::size_t k = 0; k < latent_ar.size(); ++k) {
          FinishSliced(latent_ar[k], b_moe_latent_ + latent_offset[k],
                       latent_count[k], latent_half[k] != 0, kArLatent,
                       latent_profile[k].data());
        }
        if (!NoStep7Proj() && latent % 256 == 0 &&
            (l.routed_up.type == GgmlType::kQ8_0 ||
             l.routed_up.type == GgmlType::kQ4_K ||
             l.routed_up.type == GgmlType::kQ6_K)) {
          const std::size_t lat_bytes =
              static_cast<std::size_t>(T) * latent * sizeof(__half);
          if (lat_bytes > dense_x_f16_cap_) {
            if (dense_x_f16_ != nullptr) {
              Check(hipFree(dense_x_f16_), "free dense f16");
            }
            Check(hipMalloc(&dense_x_f16_, lat_bytes), "alloc dense f16");
            dense_x_f16_cap_ = lat_bytes;
          }
          gufo::hip::LaunchFloatToFp16(
              b_moe_latent_, dense_x_f16_,
              static_cast<std::size_t>(T) * latent, nullptr);
          gufo::hip::LaunchBatchedQuantGEMMResidualFp16(
              l.routed_up.type, l.routed_up.data, dense_x_f16_, b_shared_out_,
              T, hidden, latent, nullptr);
          ffn_post_in = b_shared_out_;
        } else {
          DenseMatmulN(l.routed_up, b_moe_latent_, b_ffn_out_, hidden, T,
                       latent);
          CheckKernel(hy4_add_rows(b_ffn_out_, b_shared_out_, T * hidden),
                      "batch shared add");
        }
      } else {
      // Row by row when nothing wants the whole pass laid out at once: the
      // probes, the gate and the timings read the full buffers.
      const bool step9_attn_ffn = step9_hc_ok && hc_fused;
      const void* attn_peer = nullptr;
      int attn_peer_mode = 0;
      const bool slice_out = SlicedExchangeEligible(T, min_slice_out_rows);
      const bool single_heads_half =
          !batch_mode && !nan_check && !Hy4DumpBatchLayers() && !slice_out &&
          use_fused_attn && up16_enabled_ && T >= 128u && !NoStep7() &&
          !NoStep7Proj() && !Hy4FileExists("/tmp/hy4-no-wv-f16") &&
          !Hy4FileExists("/tmp/hy4-no-fused-attn-gate") &&
          l.wv_b.type == GgmlType::kQ8_0 &&
          l.attn_gate.type == GgmlType::kQ8_0 && l.wo.type == GgmlType::kQ8_0 &&
          layer_v_dim % 256u == 0u && hidden % 256u == 0u &&
          (l.is_swa ||
           (l.owns_indexer && std::getenv("HY4_NO_INDEXER") == nullptr &&
            ((std::getenv("HY4_NO_SPARSE_BATCH") == nullptr &&
              !Hy4FileExists("/tmp/hy4-no-sparse")) ||
             start_pos + T <=
                 std::max<std::uint32_t>(
                     1u, config_.indexer_top_k / config_.indexer_kpool -
                             (config_.indexer_select_tail ? 1u : 0u)) *
                     config_.indexer_kpool)));
      if (slice_out) {
        ProjectOutSliced(l, T, hidden, layer_v_dim, v_head, b_norm_, norm_f16);
      } else {
        if (!nan_check) {
          ProjectAttnOutRows(l, T, 0, 0, 0, hidden, layer_v_dim, v_head, b_norm_,
                             norm_q8, norm_f16, true,
                             layer_heads_half || single_heads_half);
        } else {
      CheckKernel(hy4_apply_wv(b_attn_heads_, l.wv_b.data, T, l.heads,
                               config_.kv_lora_rank, v_head, b_attn_proj_),
                  "batch apply wv");
      if (nan_check) {
        const std::uint32_t rows = NanProbeRows(T, il, 11);
        const std::size_t first = static_cast<std::size_t>(T - rows);
        NanProbe(il * kNanProbes + 11,
                 b_attn_proj_ + first * layer_v_dim, rows * layer_v_dim);
      }
      if (up16_enabled_ && T >= 128 && !nan_check && norm_f16 != nullptr &&
          layer_v_dim % 256 == 0 && hidden % 256 == 0 &&
          l.attn_gate.type == GgmlType::kQ8_0 &&
          l.wo.type == GgmlType::kQ8_0 &&
          !Hy4FileExists("/tmp/hy4-no-fused-attn-gate")) {
        gufo::hip::LaunchBatchedQuantGEMMAttnGateFp16(
            l.attn_gate.type, l.attn_gate.data, norm_f16, b_attn_proj_,
            b_attn_gate_, T, layer_v_dim, hidden, nullptr);
        gufo::hip::LaunchBatchedQuantGEMMFp16(
            l.wo.type, l.wo.data, b_attn_gate_, b_attn_out_, T, hidden,
            layer_v_dim, nullptr);
      } else {
        DenseMatmulN(l.attn_gate, b_norm_, b_attn_gate_, layer_v_dim, T, hidden,
                     norm_q8, norm_f16);
        CheckKernel(hy4_sigmoid_mul(b_attn_proj_, b_attn_gate_, T * layer_v_dim),
                    "batch attn gate");
        if (nan_check) {
          const std::uint32_t rows = NanProbeRows(T, il, 12);
          const std::size_t first = static_cast<std::size_t>(T - rows);
          NanProbe(il * kNanProbes + 12,
                   b_attn_proj_ + first * layer_v_dim, rows * layer_v_dim);
        }
        DenseMatmulN(l.wo, b_attn_proj_, b_attn_out_, hidden, T, layer_v_dim);
      }
      }
      if (nan_check) {
        const std::uint32_t rows = NanProbeRows(T, il, 7);
        NanProbe(il * kNanProbes + 7,
                 b_attn_out_ + static_cast<std::size_t>(T - rows) * hidden,
                 rows * hidden);
        Check(hipMemcpyAsync(row_out_ + static_cast<std::size_t>(il) * hidden,
                             b_attn_out_ + static_cast<std::size_t>(T - 1) * hidden,
                             hidden * sizeof(float),
                             hipMemcpyDeviceToDevice, nullptr),
              "row output archive");
      }
      if (tp_attn_) {
        if (step9_attn_ffn &&
            AllReduceDeferAdd(b_attn_out_, T * hidden, kArAttnOut, &attn_peer,
                              &attn_peer_mode)) {
        } else if (expert_timing) {
          const auto ar0 = std::chrono::steady_clock::now();
          AllReduce(b_attn_out_, T * hidden, kArAttnOut);
          ex_sync("ar timing sync");
          p_ar_attn_ms += std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - ar0)
                              .count();
        } else {
          AllReduce(b_attn_out_, T * hidden, kArAttnOut);
        }
      }
      }
      if (step9_attn_ffn) {
        void* out_f16 =
            (T >= 9u && up16_enabled_ && hidden % 256u == 0u)
                ? EnsureFp16Buf(&b_norm_f16_, &b_norm_f16_cap_,
                                static_cast<std::size_t>(T) * hidden)
                : nullptr;
        CheckKernel(
            hy4_hc_step_fused_f16(
                b_hc_state_, b_attn_out_, attn_peer, attn_peer_mode,
                l.attn_post_norm.as<float>(), b_hc_post_,
                l.hc_ffn_fn.as<float>(), l.hc_ffn_scale.as<float>(),
                l.hc_ffn_base.as<float>(), l.ffn_norm.as<float>(), b_hc_state_,
                b_hc_pre_, b_hc_post_, b_norm_, out_f16, hc, hidden, T,
                config_.rms_eps, config_.hc_magnitude, config_.hc_eps),
            "batch hc attn->ffn step9");
        norm_f16 = out_f16;
        pf_ffn0 = std::chrono::steady_clock::now();
        if (!eng_async.active && eng_async.job_cursor < eng_jobs.size() &&
            il == eng_jobs[eng_async.job_cursor].start_il &&
            eng_jobs[eng_async.job_cursor].start_w2) {
          begin_eng_async(eng_jobs[eng_async.job_cursor].target_il);
        }
        advance_eng_window(2u);
      } else {
        CheckKernel(hy4_rms_norm(b_attn_out_, l.attn_post_norm.as<float>(),
                                 b_attn_out_, T, hidden, config_.rms_eps),
                    "batch attn post norm");
        if (Hy4DumpBatchLayers()) {
          Check(hipDeviceSynchronize(), "batch attn out sync");
          char path[128];
          std::snprintf(path, sizeof(path), "/tmp/hy4-batch-attnout%u.bin", il);
          FILE* fd = std::fopen(path, "wb");
          if (fd != nullptr) {
            std::fwrite(b_attn_out_, sizeof(float),
                        static_cast<std::size_t>(T) * hidden, fd);
            std::fclose(fd);
          }
        }
        // The post update and the FFN block's mixes in one pass; the mixes
        // need the FFN block's mix vectors, so only with the fused path.
        const bool attn_post_mix = hc_post_mix_fused && hc_fused;
        if (attn_post_mix) {
          CheckKernel(hy4_hc_post_norm_mix(
                          b_hc_state_, b_attn_out_, b_hc_post_,
                          l.hc_ffn_fn.as<float>(), b_hc_next_, b_hc_mixes_, hc,
                          hidden, T, 2 * hc, config_.rms_eps),
                      "batch hc attn post mix");
        } else {
          CheckKernel(hy4_hc_post_batch(b_hc_state_, b_attn_out_, b_hc_post_,
                                        hc, hidden, T, b_hc_next_),
                      "batch hc attn post");
        }
        std::swap(b_hc_state_, b_hc_next_);
        if (ltrace) {
          LogLayerTrace("ltrace-attn", "chunk", trace_u_pos, T, il,
                        b_hc_state_ +
                            static_cast<std::size_t>(trace_row) * hc * hidden,
                        hc * hidden);
        }
        if (nan_check) {
          const std::size_t out_first =
              static_cast<std::size_t>(T - NanProbeRows(T, il, 0));
          NanProbe(il * kNanProbes, b_attn_out_ + out_first * hidden,
                   hidden * (T - out_first));
          const std::size_t state_first =
              static_cast<std::size_t>(T - NanProbeRows(T, il, 1));
          NanProbe(il * kNanProbes + 1, b_hc_state_ + state_first * hc * hidden,
                   hc * hidden * (T - state_first));
        }
        if (prefill_timing) {
          Check(hipDeviceSynchronize(), "prefill attn timing sync");
          Check(hipEventRecord(pf_ev[4]), "prefill event 4");
          pf_attn_ms += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - pf_attn0)
                            .count();
        }

        // FFN hyper-connection.
        pf_ffn0 = std::chrono::steady_clock::now();
        if (!eng_async.active && eng_async.job_cursor < eng_jobs.size() &&
            il == eng_jobs[eng_async.job_cursor].start_il &&
            eng_jobs[eng_async.job_cursor].start_w2) {
          begin_eng_async(eng_jobs[eng_async.job_cursor].target_il);
        }
        advance_eng_window(2u);
        if (!attn_post_mix) {
          if (hc_fused) {
            CheckKernel(hy4_hc_norm_mix(b_hc_state_, l.hc_ffn_fn.as<float>(),
                                        b_hc_mixes_, T, hc * hidden, 2 * hc,
                                        config_.rms_eps),
                        "batch hc ffn norm mix");
          } else {
            CheckKernel(hy4_rms_norm(b_hc_state_, nullptr, b_flat_, T,
                                     hc * hidden, config_.rms_eps),
                        "batch hc ffn norm");
            DenseMatmulN(l.hc_ffn_fn, b_flat_, b_hc_mixes_, 2 * hc, T,
                         hc * hidden);
          }
        }
        CheckKernel(hy4_hc_mix_batch(b_hc_mixes_, l.hc_ffn_scale.as<float>(),
                                     l.hc_ffn_base.as<float>(), hc, T,
                                     config_.hc_magnitude, config_.hc_eps,
                                     b_hc_pre_, b_hc_post_),
                    "batch hc ffn mix");
        if (fused_rn_f16) {
          norm_f16 = EnsureFp16Buf(&b_norm_f16_, &b_norm_f16_cap_,
                                   static_cast<std::size_t>(T) * hidden);
          CheckKernel(hy4_hc_reduce_norm_f16(b_hc_state_, b_hc_pre_,
                                             l.ffn_norm.as<float>(), b_norm_,
                                             b_norm_f16_, hc, hidden, T,
                                             config_.rms_eps),
                      "batch hc ffn reduce norm f16");
        } else {
          if (hc_reduce_norm_fused) {
            CheckKernel(hy4_hc_reduce_norm(b_hc_state_, b_hc_pre_,
                                           l.ffn_norm.as<float>(), b_norm_, hc,
                                           hidden, T, config_.rms_eps),
                        "batch hc ffn reduce norm");
          } else {
            CheckKernel(hy4_hc_reduce_batch(b_hc_state_, b_hc_pre_, hc, hidden, T,
                                            b_cur_),
                        "batch hc ffn reduce");
            CheckKernel(hy4_rms_norm(b_cur_, l.ffn_norm.as<float>(), b_norm_, T,
                                     hidden, config_.rms_eps),
                        "batch ffn norm");
          }
          // The router, the routed down projection and the shared expert all
          // read this until the post norm overwrites it.
          norm_f16 =
              ConvertFp16Once(b_norm_, &b_norm_f16_, &b_norm_f16_cap_, T, hidden);
        }
      }
      norm_q8 = up16_enabled_ ? nullptr
                              : QuantizeOnce(b_norm_, &b_norm_q8t_,
                                             &b_norm_q8t_cap_, T, hidden);
      if (nan_check) {
        const std::uint32_t rows = NanProbeRows(T, il, 8);
        const std::size_t first = static_cast<std::size_t>(T - rows);
        NanProbe(il * kNanProbes + 8, b_norm_ + first * hidden, rows * hidden);
      }

      if (prefill_timing) {
        Check(hipEventRecord(pf_ev[5]), "prefill event 5");
      }
      if (l.dense_ffn) {
        const bool dense_gemv =
            !NoStep9() && !NoStep9Swiglu() && T <= 8 &&
            std::getenv("HY4_NO_GEMV_DENSE") == nullptr &&
            !Hy4FileExists("/tmp/hy4-no-gemv-dense") &&
            l.dense_gate.type == GgmlType::kQ8_0 &&
            l.dense_up.type == GgmlType::kQ8_0 &&
            l.dense_down.type == GgmlType::kQ8_0 &&
            hy4_gemv_swiglu(static_cast<int>(l.dense_gate.type),
                            l.dense_gate.data, l.dense_up.data, b_norm_,
                            b_dense_mid_, config_.dense_ff, hidden, 0.0F, T,
                            gemv_scratch_, nullptr) == 0;
        if (dense_gemv) {
          if (hy4_gemv(static_cast<int>(l.dense_down.type), l.dense_down.data,
                       b_dense_mid_, b_ffn_out_, hidden, config_.dense_ff, T,
                       gemv_scratch_, nullptr) != 0) {
            throw std::runtime_error("dense ffn gemv down failed");
          }
        } else if (up16_enabled_ && T >= 128 && norm_f16 != nullptr &&
                   l.dense_down.type == GgmlType::kQ8_0 &&
                   config_.dense_ff % 256 == 0 &&
                   !Hy4FileExists("/tmp/hy4-no-dual-swiglu") &&
                   gufo::hip::TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
                       l.dense_gate.type, l.dense_up.type, l.dense_gate.data,
                       l.dense_up.data, norm_f16, b_dense_mid_, T,
                       config_.dense_ff, hidden, nullptr)) {
          gufo::hip::LaunchBatchedQuantGEMMFp16(
              l.dense_down.type, l.dense_down.data, b_dense_mid_, b_ffn_out_,
              T, hidden, config_.dense_ff, nullptr);
        } else if (!NoStep9() && !NoStep9Swiglu() && T >= 9 &&
                   T <= step31_swiglu_max_t && norm_f16 != nullptr &&
                   l.dense_gate.type == l.dense_up.type &&
                   (l.dense_down.type == GgmlType::kQ8_0 ||
                    l.dense_down.type == GgmlType::kQ4_K ||
                    l.dense_down.type == GgmlType::kQ6_K) &&
                   config_.dense_ff % 256u == 0u && hidden % 256u == 0u &&
                   std::getenv("HY4_NO_F16_DENSE") == nullptr &&
                   !Hy4FileExists("/tmp/hy4-no-f16-dense-mid") &&
                   hy4_f16_dense_swiglu(
                       static_cast<int>(l.dense_gate.type), l.dense_gate.data,
                       l.dense_up.data, norm_f16, b_dense_mid_,
                       config_.dense_ff, T, hidden, 3u, 0.0F, nullptr) == 0 &&
                   hy4_f16_dense(
                       static_cast<int>(l.dense_down.type), l.dense_down.data,
                       b_dense_mid_, b_ffn_out_, hidden, T, config_.dense_ff,
                       1u, 1u, nullptr) == 0) {
        } else {
          DenseMatmulN(l.dense_gate, b_norm_, b_dense_gate_, config_.dense_ff,
                       T, hidden, norm_q8, norm_f16);
          DenseMatmulN(l.dense_up, b_norm_, b_dense_up_, config_.dense_ff, T,
                       hidden, norm_q8, norm_f16);
          CheckKernel(hy4_swiglu_clamp(b_dense_gate_, b_dense_up_, b_dense_mid_,
                                       T * config_.dense_ff,
                                       std::numeric_limits<float>::infinity()),
                      "batch dense swiglu");
          DenseMatmulN(l.dense_down, b_dense_mid_, b_ffn_out_, hidden, T,
                       config_.dense_ff);
        }
        drain_eng_window();
      } else {
        const std::uint32_t latent = config_.expert_latent;
        const std::uint32_t used = config_.experts_used;
        if (std::getenv("HY4_TRACE_DOWN") != nullptr) {
          std::fprintf(stderr,
                       "[hy4] moe layer=%u gate=%d up=%d down=%d\n", il,
                       static_cast<int>(l.gate_exps.type),
                       static_cast<int>(l.up_exps.type),
                       static_cast<int>(l.down_exps.type));
        }
        const std::uint32_t local_ff = plan_.experts.ff_count;
        const float clamp =
            il < config_.swiglu_clamp_exp.size()
                ? config_.swiglu_clamp_exp[il]
                : 0.0F;
        const auto ex_router0 = std::chrono::steady_clock::now();
        const DeviceTensor& router_raw = RouterFor(l, T);
        const DeviceTensor router_w =
            (!NoStep7() && !NoStep7Proj() && T > 128u)
                ? MaybeMirrorF32AsQ8(router_raw, config_.num_experts, T, hidden)
                : router_raw;
        const bool gemv_dense_pair =
            T <= 8 && std::getenv("HY4_NO_GEMV_DENSE") == nullptr &&
            !Hy4FileExists("/tmp/hy4-no-gemv-dense") &&
            router_w.type == GgmlType::kQ8_0 &&
            l.routed_down.type == GgmlType::kQ8_0 &&
            hy4_gemv_pair(static_cast<int>(router_w.type), router_w.data,
                          b_router_logits_, config_.num_experts,
                          l.routed_down.data, b_routed_in_, latent, b_norm_,
                          hidden, T, gemv_scratch_, nullptr) == 0;
        const bool f16_dense_pair =
            !gemv_dense_pair && T >= 9 && T <= 128 &&
            norm_f16 != nullptr && router_w.type == l.routed_down.type &&
            (router_w.type == GgmlType::kQ8_0 ||
             router_w.type == GgmlType::kQ4_K ||
             router_w.type == GgmlType::kQ6_K) &&
            config_.num_experts % 16 == 0 && latent % 16 == 0 &&
            hidden % 256 == 0 &&
            std::getenv("HY4_NO_F16_DENSE") == nullptr &&
            !Hy4FileExists("/tmp/hy4-no-f16-dense-mid") &&
            hy4_f16_dense_pair(static_cast<int>(router_w.type), router_w.data,
                               b_router_logits_, config_.num_experts,
                               l.routed_down.data, b_routed_in_, latent,
                               norm_f16, T, hidden, 1u, nullptr) == 0;
        if (!gemv_dense_pair && !f16_dense_pair) {
          DenseMatmulN(router_w, b_norm_, b_router_logits_,
                       config_.num_experts, T, hidden, norm_q8, norm_f16);
          DenseMatmulN(l.routed_down, b_norm_, b_routed_in_, latent, T, hidden,
                       norm_q8, norm_f16);
        }
        if (expert_timing) {
          ex_sync("expert timing sync");
          ex_router_ms += std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - ex_router0)
                              .count();
        }
        CheckKernel(hy4_router_topk(
                        b_router_logits_,
                        l.router_bias.empty()
                            ? nullptr
                            : l.router_bias.as<float>(),
                        T, config_.num_experts, used,
                        config_.expert_weights_scale, b_selected_,
                        b_router_weights_),
                    "batch router");
        if (std::getenv("HY4_DUMP_BATCH_EXPERT") != nullptr) {
          DumpBuffer("/tmp/hy4-batch-norm.bin", b_norm_, T * hidden);
          DumpBuffer("/tmp/hy4-batch-routed-in.bin", b_routed_in_,
                     T * latent);
          DumpInt("/tmp/hy4-batch-selected.bin", b_selected_, T * used);
          DumpBuffer("/tmp/hy4-batch-router-w.bin", b_router_weights_,
                     T * used);
        }
        bool down_f16_out = false;
        if (l.gate_exps.type == GgmlType::kQ4_K &&
            l.up_exps.type == GgmlType::kQ4_K &&
            (l.down_exps.type == GgmlType::kQ6_K ||
             l.down_exps.type == GgmlType::kQ4_K)) {
          const std::size_t slots = static_cast<std::size_t>(T) * used;
          std::vector<std::uint32_t> counts;
          const bool step7_moe_coal =
              use_wmma && use_f16_experts && T >= 256u && !NoStep7() &&
              !NoStep7Moe() &&
              std::getenv("HY4_DUMP_BATCH_EXPERT") == nullptr &&
              !Hy4FileExists("/tmp/hy4-host-moe-tiles");
          const bool gpu_f16_tiles =
              use_wmma && use_f16_experts &&
              (T <= 64 || (!NoStep7() && !NoStep7Moe())) &&
              !Hy4FileExists("/tmp/hy4-host-moe-tiles");
          const char* routed_small_env = std::getenv("HY4_F16_ROUTED_SMALL");
          const bool routed_small =
              gpu_f16_tiles && T <= 8 &&
              ((routed_small_env != nullptr && routed_small_env[0] != '0') ||
               Hy4FileExists("/tmp/hy4-f16-routed-small"));
          const auto routed_fn =
              routed_small ? hy4_f16_routed_small : hy4_f16_routed;
          const bool step13_moe_wide = !NoStep13() && !NoStep13Moe();
          const bool step31_moe_wide = Step31MoeWideEnabled();
          const bool step33_moe_small96 = Step33MoeSmall96Enabled();
          const std::uint32_t step10_max_t =
              step31_moe_wide
                  ? 255u
                  : (step33_moe_small96 ? 96u
                                        : (step13_moe_wide ? 64u : 16u));
          const bool step10_moe =
              use_wmma && use_f16_experts && gpu_f16_tiles && T >= 2u &&
              T <= step10_max_t && !NoStep10() && !NoStep10Moe() &&
              std::getenv("HY4_DUMP_BATCH_EXPERT") == nullptr;
          const bool step31_moe_tile32 =
              step31_moe_wide && Hy4FileExists("/tmp/hy4-step31-moe-tile32");
          const bool use_tile32_65_96 =
              step31_moe_tile32 ||
              (step33_moe_small96 &&
               (Hy4FileExists("/tmp/hy4-step33-moe-tile32") ||
                EnvFlag("HY4_STEP33_MOE_TILE32")));
          const bool step10_use_16 =
              (T <= 16u) ||
              ((step31_moe_wide || step33_moe_small96 || step13_moe_wide) &&
               T <= 96u && !(T >= 65u && use_tile32_65_96));
          const std::uint32_t step10_tile_slots = step10_use_16 ? 16u : 32u;
          std::uint32_t gpu_max_tiles = 0;
          std::uint32_t pair_tile = 128u;
          std::vector<std::int32_t> tiles;
          bool gemv_experts_done = false;
          // At T=1 every selected expert has 1 slot; at T=2..8, routed_128
          // meets or beats 16-slot small tiles while hy4_gemv_experts wins at
          // T=1 (and stays opt-in for T<=16 via HY4_GEMV_EXPERTS).
          const char* gemv_experts_env = std::getenv("HY4_GEMV_EXPERTS");
          const bool gemv_t1 =
              T == 1 &&
              (gemv_experts_env == nullptr || gemv_experts_env[0] != '0') &&
              std::getenv("HY4_NO_GEMV_EXPERTS_T1") == nullptr &&
              !Hy4FileExists("/tmp/hy4-no-gemv-experts-t1");
          const bool small_batch_experts =
              T <= 16 &&
              (gemv_t1 ||
               (gemv_experts_env != nullptr && gemv_experts_env[0] != '0') ||
               Hy4FileExists("/tmp/hy4-gemv-experts"));
          if (small_batch_experts) {
            // With T <= 16 a token selects every expert at most once, so T is
            // a safe upper bound for the slots sharing an expert.  Avoid the
            // per-layer ExpertCounts + D2H sync: it was costing ~20 ms of the
            // 2-token verify.
            const std::uint32_t max_cols = std::min<std::uint32_t>(T, 16);
            if (slots <= 256) {
              EnsureExpertMid(slots * local_ff);
              const std::uint64_t expert_bytes_gate =
                  static_cast<std::uint64_t>(latent / 256) * 144 * local_ff;
              const std::uint64_t down_block_bytes =
                  l.down_exps.type == GgmlType::kQ6_K ? 210u : 144u;
              const std::uint64_t expert_bytes_down =
                  static_cast<std::uint64_t>(local_ff / 256) *
                  down_block_bytes * latent;
              const bool gemv_debug = Hy4FileExists("/tmp/hy4-gemv-debug");
              if (gemv_debug) {
                std::fprintf(stderr, "[gemv] T=%u slots=%zu max_cols=%u\n", T,
                             slots, max_cols);
                Check(hipStreamSynchronize(nullptr), "gemv debug pre sync");
              }
              if (expert_timing) ex_sync("expert timing sync");
              const auto ex_gu0 = std::chrono::steady_clock::now();
              const int gate_rc = hy4_gemv_experts(
                  static_cast<int>(l.gate_exps.type), l.gate_exps.data,
                  l.up_exps.data, expert_bytes_gate, b_routed_in_, used,
                  b_selected_, nullptr, clamp > 1e-6F ? clamp : 0.0F,
                  b_expert_mid_, local_ff, latent,
                  static_cast<std::uint32_t>(slots), max_cols, nullptr);
              if (expert_timing && gate_rc == 0) {
                ex_sync("expert timing sync");
                ex_gu_ms += std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - ex_gu0)
                                .count();
              }
              if (gemv_debug) {
                hipError_t err = hipStreamSynchronize(nullptr);
                std::fprintf(stderr, "[gemv] gate rc=%d err=%s\n", gate_rc,
                             hipGetErrorString(err));
              }
              int down_rc_gemv = gate_rc;
              if (gate_rc == 0) {
                if (gemv_debug) {
                  std::vector<std::int32_t> ids_host(slots);
                  Check(hipMemcpy(ids_host.data(), b_selected_,
                                  slots * sizeof(std::int32_t),
                                  hipMemcpyDeviceToHost),
                        "gemv ids");
                  std::fprintf(stderr,
                               "[gemv] down m=%u k=%u slots=%zu max_cols=%u "
                               "eb=%llu ids0=%d,%d,%d,%d\n",
                               latent, local_ff, slots, max_cols,
                               static_cast<unsigned long long>(
                                   expert_bytes_down),
                               ids_host[0], ids_host[1], ids_host[2],
                               ids_host[3]);
                }
                const auto ex_down0 = std::chrono::steady_clock::now();
                down_rc_gemv = hy4_gemv_experts(
                    static_cast<int>(l.down_exps.type), l.down_exps.data,
                    nullptr, expert_bytes_down, b_expert_mid_, 1, b_selected_,
                    nullptr, 0.0F, b_expert_down_, latent, local_ff,
                    static_cast<std::uint32_t>(slots), max_cols, nullptr);
                if (expert_timing && down_rc_gemv == 0) {
                  ex_sync("expert timing sync");
                  ex_down_ms += std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - ex_down0)
                                    .count();
                }
              }
              if (gemv_debug) {
                hipError_t err = hipStreamSynchronize(nullptr);
                std::fprintf(stderr, "[gemv] down rc=%d err=%s\n",
                             down_rc_gemv, hipGetErrorString(err));
              }
              if (gate_rc != 0 || down_rc_gemv != 0) {
                throw std::runtime_error("gemv expert verify failed");
              }
              gemv_experts_done = true;
            }
          }
          if (gemv_experts_done) {
            // The GEMV path already produced b_expert_down_.
          } else if (use_wmma) {
            if (expert_timing) ex_sync("expert timing sync");
            const auto ex_host0 = std::chrono::steady_clock::now();
            const bool step33_moe_prep128 = Step33MoePrep128Enabled();
            const std::uint32_t step10_prep_max_t =
                (step31_moe_wide || step33_moe_prep128) ? 128u : 64u;
            const bool step10_prep =
                gpu_f16_tiles && !NoStep10() && !NoStep10Prep() && T >= 2u &&
                T <= step10_prep_max_t && config_.num_experts == 512u &&
                slots <= 2048u &&
                ((static_cast<std::size_t>(T) * latent) % 8u == 0u) &&
                !expert_timing && std::getenv("HY4_DUMP_BATCH_EXPERT") == nullptr;
            bool step10_prep_done = false;
            if (gpu_f16_tiles) {
              const std::uint32_t tile_slots =
                  step10_moe ? step10_tile_slots : (routed_small ? 16u : 128u);
              gpu_max_tiles = static_cast<std::uint32_t>(std::min<std::size_t>(
                  slots, static_cast<std::size_t>(config_.num_experts) +
                             slots / tile_slots));
              if (step10_prep) {
                if (hy4_moe_prep_and_narrow_f16(
                        b_selected_, static_cast<std::uint32_t>(slots),
                        config_.num_experts, tile_slots, moe_pad_bounds_,
                        moe_rows_slot_, moe_tiles_, gpu_max_tiles, b_routed_in_,
                        moe_x_half_, T * latent, nullptr) != 0) {
                  throw std::runtime_error("step10 moe prep and narrow failed");
                }
                step10_prep_done = true;
              } else {
                qrocm::ExpertCounts(b_selected_, moe_counts_, T,
                                    config_.num_experts, used, nullptr);
                if (hy4_f16_routed_tiles_gpu_sized(
                        moe_counts_, config_.num_experts, tile_slots,
                        moe_tiles_, gpu_max_tiles, nullptr) != 0) {
                  throw std::runtime_error("routed f16 gpu tiles failed");
                }
              }
              ex_host_ms += std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - ex_host0)
                                .count();
            } else {
              qrocm::ExpertCounts(b_selected_, moe_counts_, T,
                                  config_.num_experts, used, nullptr);
              counts.resize(config_.num_experts);
              Check(hipMemcpy(counts.data(), moe_counts_,
                              counts.size() * sizeof(std::uint32_t),
                              hipMemcpyDeviceToHost),
                    "expert counts host");
              // A 512-token chunk spreads 16 selected experts per token over
              // 512 experts, so the average bucket is ~16 rows. A 128-row
              // paired expert tile then computes eight times the necessary
              // matrix product. Smaller tiles cost a little more weight
              // traffic but cut that padding substantially.
              pair_tile =
                  use_f16_experts ? 128u
                                  : (T <= 768 ? 32u : (T <= 1536 ? 64u : 128u));
              if (const char* v = std::getenv("HY4_MOE_PAIR_TILE")) {
                const int n = std::atoi(v);
                if (n == 32 || n == 64 || n == 128) {
                  pair_tile = static_cast<std::uint32_t>(n);
                }
              }
              if (std::FILE* f = std::fopen("/tmp/hy4-moe-pair-tile", "r")) {
                int n = 0;
                if (std::fscanf(f, "%d", &n) == 1 &&
                    (n == 32 || n == 64 || n == 128)) {
                  pair_tile = static_cast<std::uint32_t>(n);
                }
                std::fclose(f);
              }
              tiles.reserve(slots / pair_tile + config_.num_experts + 1);
              for (std::uint32_t e = 0; e < config_.num_experts; ++e) {
                const std::uint32_t n_tiles =
                    (counts[e] + pair_tile - 1) / pair_tile;
                for (std::uint32_t j = 0; j < n_tiles; ++j) {
                  tiles.push_back(static_cast<std::int32_t>(e | (j << 16)));
                }
              }
              Check(hipMemcpy(moe_tiles_, tiles.data(),
                              tiles.size() * sizeof(std::int32_t),
                              hipMemcpyHostToDevice),
                    "routed tile map upload");
              ex_host_ms += std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - ex_host0)
                                .count();
            }
            if (!step10_prep_done) {
              qrocm::RoutedCompact(b_selected_, moe_counts_, moe_pad_bounds_,
                                   moe_cursors_, moe_rows_token_,
                                   moe_rows_slot_, T, used, config_.num_experts,
                                   nullptr);
              qrocm::NarrowActivations(
                  b_routed_in_, moe_x_half_, false,
                  static_cast<std::size_t>(T) * latent, nullptr);
            }
            const auto ex_gu0 = std::chrono::steady_clock::now();
            if (use_f16_experts) {
              // One tile map serves the fused gate/up pair and the down
              // projection.  The pair kernel writes the route-weighted SwiGLU
              // output as FP16, which is the down kernel's input.
              const std::uint64_t expert_bytes =
                  static_cast<std::uint64_t>(latent / 256) * 144 * local_ff;
              const std::uint32_t pair_n_tiles =
                  gpu_f16_tiles ? gpu_max_tiles
                                : static_cast<std::uint32_t>(tiles.size());
              if (step10_moe) {
                const auto step10_fn = step10_use_16
                                           ? hy4_f16_routed_coalesced_16
                                           : hy4_f16_routed_coalesced_32;
                if (step10_fn(
                        static_cast<int>(l.gate_exps.type), l.gate_exps.data,
                        l.up_exps.data, expert_bytes, moe_x_half_, used,
                        moe_rows_slot_, moe_pad_bounds_, moe_tiles_,
                        pair_n_tiles, nullptr, clamp > 1e-6F ? clamp : 0.0F,
                        moe_up_half_, local_ff, latent, /*out_half=*/1,
                        nullptr) != 0) {
                  throw std::runtime_error("routed f16 step10 pair failed");
                }
              } else if (step7_moe_coal) {
                if (hy4_f16_routed_coalesced(
                        static_cast<int>(l.gate_exps.type), l.gate_exps.data,
                        l.up_exps.data, expert_bytes, moe_x_half_, used,
                        moe_rows_slot_, moe_pad_bounds_, moe_tiles_,
                        pair_n_tiles, nullptr, clamp > 1e-6F ? clamp : 0.0F,
                        moe_up_half_, local_ff, latent, /*out_half=*/1,
                        nullptr) != 0) {
                  throw std::runtime_error("routed f16 coalesced pair failed");
                }
              } else if (routed_fn(
                      static_cast<int>(l.gate_exps.type), l.gate_exps.data,
                      l.up_exps.data, expert_bytes, moe_x_half_, used,
                      moe_rows_slot_, moe_pad_bounds_, moe_tiles_,
                      pair_n_tiles, nullptr,
                      clamp > 1e-6F ? clamp : 0.0F, moe_up_half_, local_ff,
                      latent, nullptr) != 0) {
                throw std::runtime_error("routed f16 pair failed");
              }
            } else if (!qrocm::RoutedGatedF16GemmTiled(
                           l.gate_exps.data, l.up_exps.data,
                           qrocm::WeightType::kQ4_K, moe_x_half_, moe_tiles_,
                           static_cast<std::uint32_t>(tiles.size()),
                           moe_pad_bounds_, moe_rows_token_, moe_rows_slot_,
                           moe_up_half_, static_cast<std::size_t>(local_ff),
                           static_cast<std::size_t>(latent), pair_tile,
                           nullptr)) {
              throw std::runtime_error("routed F16 gate/up failed");
            }
            if (!use_f16_experts) {
              const bool down_f16_wmma =
                  (l.down_exps.type == GgmlType::kQ6_K &&
                   std::getenv("HY4_Q6K_WMMA") != nullptr) ||
                  (l.down_exps.type == GgmlType::kQ4_K &&
                   std::getenv("HY4_Q4K_DOWN_WMMA") != nullptr);
              if (!down_f16_wmma) {
                EnsureExpertMid(slots * local_ff);
                if (!hy4_half_to_float(moe_up_half_, b_expert_mid_,
                                       slots * local_ff)) {
                  throw std::runtime_error("routed F16 up -> float failed");
                }
              }
            }
            if (expert_timing) {
              ex_sync("expert timing sync");
              ex_gu_ms += std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - ex_gu0)
                              .count();
            }
          } else if (moe_gated) {
            // Fused grouped path: one launch, SwiGLU applied in-kernel.
            EnsureExpertMid(slots * local_ff);
            const int gated_rc = qfn_mmq_moe_gated_vec(
                    static_cast<int>(l.gate_exps.type), l.gate_exps.data,
                    l.up_exps.data, b_routed_in_, b_selected_, b_expert_mid_,
                    static_cast<int>(local_ff), static_cast<int>(latent),
                    static_cast<int>(T), static_cast<int>(config_.num_experts),
                    static_cast<int>(used), nullptr);
            if (std::getenv("HY4_MOE_DEBUG") != nullptr ||
                Hy4FileExists("/tmp/hy4-moe-debug")) {
              std::fprintf(stderr,
                           "[moe] gated rc=%d T=%u used=%u ff=%u slots=%u "
                           "type=%d\n",
                           gated_rc, T, used, local_ff, slots,
                           static_cast<int>(l.gate_exps.type));
              std::fflush(stderr);
            }
            if (gated_rc != 0) {
              throw std::runtime_error("batch expert gate/up (gated) failed");
            }
          } else if (moe_grouped) {
            EnsureExpertGateUp(slots * local_ff);
            EnsureExpertMid(slots * local_ff);
            const std::size_t xq_bytes =
                qfn_mmq_q8_1_bytes(static_cast<int>(T * used),
                                   static_cast<int>(latent));
            if (xq_bytes > moe_xq_cap_) {
              if (moe_xq_ != nullptr) Check(hipFree(moe_xq_), "free moe xq");
              Check(hipMalloc(&moe_xq_, xq_bytes), "alloc moe xq");
              moe_xq_cap_ = xq_bytes;
            }
            const int grouped_gate_rc = hy4_moe_grouped_ffn(
                    l.gate_exps.data, 1, b_routed_in_, moe_xq_, b_selected_,
                    moe_gidx_, moe_gcnt_, b_expert_gate_,
                    static_cast<int>(local_ff), static_cast<int>(latent),
                    static_cast<int>(T * used),
                    static_cast<int>(config_.num_experts),
                    static_cast<int>(used), static_cast<int>(T),
                    static_cast<int>(used), nullptr);
            const int grouped_up_rc = hy4_moe_grouped_ffn(
                    l.up_exps.data, 1, b_routed_in_, moe_xq_, b_selected_,
                    moe_gidx_, moe_gcnt_, b_expert_up_,
                    static_cast<int>(local_ff), static_cast<int>(latent),
                    static_cast<int>(T * used),
                    static_cast<int>(config_.num_experts),
                    static_cast<int>(used), static_cast<int>(T),
                    static_cast<int>(used), nullptr);
            if (std::getenv("HY4_MOE_DEBUG") != nullptr ||
                Hy4FileExists("/tmp/hy4-moe-debug")) {
              std::fprintf(stderr,
                           "[moe] grouped gate_rc=%d up_rc=%d T=%u used=%u "
                           "ff=%u slots=%u type=%d\n",
                           grouped_gate_rc, grouped_up_rc, T, used, local_ff,
                           slots, static_cast<int>(l.gate_exps.type));
              std::fflush(stderr);
            }
            if (!grouped_gate_rc || !grouped_up_rc) {
              throw std::runtime_error("batch expert gate/up (grouped) failed");
            }
            CheckKernel(hy4_swiglu_clamp(
                            b_expert_gate_, b_expert_up_, b_expert_mid_,
                            T * used * local_ff,
                            clamp > 1e-6F
                                ? clamp
                                : std::numeric_limits<float>::infinity()),
                        "batch expert swiglu");
          } else {
            EnsureExpertGateUp(slots * local_ff);
            EnsureExpertMid(slots * local_ff);
            if (qfn_mmq_q4_K_moe_raw(
                    l.gate_exps.data, b_routed_in_, b_selected_,
                    b_expert_gate_, static_cast<int>(local_ff),
                    static_cast<int>(latent), static_cast<int>(T),
                    static_cast<int>(config_.num_experts),
                    static_cast<int>(used), nullptr) != 0 ||
                qfn_mmq_q4_K_moe_raw(
                    l.up_exps.data, b_routed_in_, b_selected_, b_expert_up_,
                    static_cast<int>(local_ff), static_cast<int>(latent),
                    static_cast<int>(T), static_cast<int>(config_.num_experts),
                    static_cast<int>(used), nullptr) != 0) {
              throw std::runtime_error("batch expert gate/up failed");
            }
            CheckKernel(hy4_swiglu_clamp(
                            b_expert_gate_, b_expert_up_, b_expert_mid_,
                            T * used * local_ff,
                            clamp > 1e-6F
                                ? clamp
                                : std::numeric_limits<float>::infinity()),
                        "batch expert swiglu");
          }
          if (std::getenv("HY4_DUMP_BATCH_EXPERT") != nullptr) {
            if (b_expert_gate_ != nullptr) {
              DumpBuffer("/tmp/hy4-batch-gate.bin", b_expert_gate_,
                         T * used * local_ff);
            }
            if (b_expert_mid_ != nullptr) {
              DumpBuffer("/tmp/hy4-batch-mid.bin", b_expert_mid_,
                         T * used * local_ff);
            }
          }
          if (!gemv_experts_done) {
          const auto ex_down0 = std::chrono::steady_clock::now();
          int down_rc = 0;
          // The Q6_K down runs on WMMA by default (16x128 tile: one tile per
          // routed bucket, weights decoded once). HY4_NO_Q6K_WMMA returns to
          // the scalar MMQ path.
          const bool down_q6_wmma =
              use_wmma && l.down_exps.type == GgmlType::kQ6_K &&
              std::getenv("HY4_NO_Q6K_WMMA") == nullptr;
          if (std::getenv("HY4_TRACE_DOWN") != nullptr) {
            std::fprintf(stderr, "[hy4] down type=%d use_wmma=%d q6=%d\n",
                         static_cast<int>(l.down_exps.type), int(use_wmma),
                         int(down_q6_wmma));
          }
          if (use_f16_experts) {
            // Register-resident FP16 routed down over the same 128-slot map.
            std::uint32_t down_n_tiles = gpu_max_tiles;
            if (!gpu_f16_tiles) {
              constexpr std::uint32_t kDownTile = 128;
              if (pair_tile == kDownTile) {
                down_n_tiles = static_cast<std::uint32_t>(tiles.size());
              } else {
                std::vector<std::int32_t> down_tiles;
                down_tiles.reserve(slots / kDownTile + config_.num_experts + 1);
                for (std::uint32_t e = 0; e < config_.num_experts; ++e) {
                  const std::uint32_t n_tiles =
                      (counts[e] + kDownTile - 1) / kDownTile;
                  for (std::uint32_t j = 0; j < n_tiles; ++j) {
                    down_tiles.push_back(
                        static_cast<std::int32_t>(e | (j << 16)));
                  }
                }
                Check(hipMemcpy(moe_tiles_, down_tiles.data(),
                                down_tiles.size() * sizeof(std::int32_t),
                                hipMemcpyHostToDevice),
                      "routed down tile map upload");
                down_n_tiles = static_cast<std::uint32_t>(down_tiles.size());
              }
            }
            const std::uint64_t block_bytes =
                l.down_exps.type == GgmlType::kQ6_K ? 210u : 144u;
            const std::uint64_t expert_bytes =
                static_cast<std::uint64_t>(local_ff / 256) * block_bytes *
                latent;
            if (step10_moe) {
              const auto step10_fn = step10_use_16
                                         ? hy4_f16_routed_coalesced_16
                                         : hy4_f16_routed_coalesced_32;
              const bool want_f16 = !NoStep10MoeF16();
              if (step10_fn(static_cast<int>(l.down_exps.type), l.down_exps.data,
                            nullptr, expert_bytes, moe_up_half_, 1,
                            moe_rows_slot_, moe_pad_bounds_, moe_tiles_,
                            down_n_tiles, nullptr, 0.0F, b_expert_down_, latent,
                            local_ff, want_f16 ? 1 : 0, nullptr) != 0) {
                throw std::runtime_error("routed f16 step10 down failed");
              }
              down_f16_out = want_f16;
            } else if (step7_moe_coal) {
              if (hy4_f16_routed_coalesced(
                      static_cast<int>(l.down_exps.type), l.down_exps.data,
                      nullptr, expert_bytes, moe_up_half_, 1, moe_rows_slot_,
                      moe_pad_bounds_, moe_tiles_, down_n_tiles, nullptr, 0.0F,
                      b_expert_down_, latent, local_ff, /*out_half=*/1,
                      nullptr) != 0) {
                throw std::runtime_error("routed f16 coalesced down failed");
              }
              down_f16_out = true;
            } else if (routed_fn(
                    static_cast<int>(l.down_exps.type), l.down_exps.data,
                    nullptr, expert_bytes, moe_up_half_, 1, moe_rows_slot_,
                    moe_pad_bounds_, moe_tiles_, down_n_tiles, nullptr,
                    0.0F, b_expert_down_, latent, local_ff, nullptr) != 0) {
              throw std::runtime_error("routed f16 down failed");
            }
            down_rc = 0;
          } else if (down_q6_wmma) {
            // The fused gate/up wrote the SwiGLU result as F16, which is the
            // down projection's natural input. Keep it in F16 and run the
            // Q6_K expert weights through WMMA instead of the scalar MMQ
            // route. Build 16-row tiles for this projection even when the
            // paired gate/up pass used a wider tile.
            constexpr std::uint32_t kDownTile = 128;
            std::vector<std::int32_t> down_tiles;
            down_tiles.reserve(slots / kDownTile +
                               config_.num_experts + 1);
            for (std::uint32_t e = 0; e < config_.num_experts; ++e) {
              const std::uint32_t n_tiles =
                  (counts[e] + kDownTile - 1) / kDownTile;
              for (std::uint32_t j = 0; j < n_tiles; ++j) {
                down_tiles.push_back(
                    static_cast<std::int32_t>(e | (j << 16)));
              }
            }
            Check(hipMemcpy(moe_tiles_, down_tiles.data(),
                            down_tiles.size() * sizeof(std::int32_t),
                            hipMemcpyHostToDevice),
                  "routed down tile map upload");
            if (!qrocm::RoutedDownQ6KWmma(
                    l.down_exps.data, moe_up_half_, moe_tiles_,
                    static_cast<std::uint32_t>(down_tiles.size()),
                    moe_pad_bounds_, moe_rows_slot_, moe_rows_slot_,
                    b_expert_down_, static_cast<std::size_t>(latent),
                    static_cast<std::size_t>(local_ff), nullptr)) {
              throw std::runtime_error("routed Q6_K down WMMA failed");
            }
            down_rc = 0;
          } else if (use_wmma && l.down_exps.type == GgmlType::kQ4_K &&
                     std::getenv("HY4_Q4K_DOWN_WMMA") != nullptr) {
            std::uint32_t kDownTile = 16;
            if (const char* v = std::getenv("HY4_Q4K_DOWN_TILE")) {
              const int n = std::atoi(v);
              if (n == 16 || n == 48 || n == 128) {
                kDownTile = static_cast<std::uint32_t>(n);
              }
            }
            std::vector<std::int32_t> down_tiles;
            down_tiles.reserve(slots / kDownTile +
                               config_.num_experts + 1);
            for (std::uint32_t e = 0; e < config_.num_experts; ++e) {
              const std::uint32_t n_tiles =
                  (counts[e] + kDownTile - 1) / kDownTile;
              for (std::uint32_t j = 0; j < n_tiles; ++j) {
                down_tiles.push_back(
                    static_cast<std::int32_t>(e | (j << 16)));
              }
            }
            Check(hipMemcpy(moe_tiles_, down_tiles.data(),
                            down_tiles.size() * sizeof(std::int32_t),
                            hipMemcpyHostToDevice),
                  "routed Q4 down tile map upload");
            if (!qrocm::RoutedF16Gemm(
                    l.down_exps.data, qrocm::WeightType::kQ4_K,
                    moe_up_half_, moe_tiles_,
                    static_cast<std::uint32_t>(down_tiles.size()), kDownTile,
                    moe_pad_bounds_, moe_rows_slot_, moe_rows_slot_, nullptr,
                    b_expert_down_, nullptr, static_cast<std::size_t>(latent),
                    static_cast<std::size_t>(local_ff), nullptr)) {
              throw std::runtime_error("routed Q4_K down F16 failed");
            }
            down_rc = 0;
          } else if (moe_grouped) {
            down_rc = hy4_moe_grouped_ffn(
                          l.down_exps.data,
                          l.down_exps.type == GgmlType::kQ4_K ? 1 : 0,
                          b_expert_mid_, moe_xq_, b_selected_, moe_gidx_,
                          moe_gcnt_, b_expert_down_,
                          static_cast<int>(latent), static_cast<int>(local_ff),
                          static_cast<int>(T * used),
                          static_cast<int>(config_.num_experts), 1,
                          static_cast<int>(T * used), 1, nullptr)
                          ? 0
                          : 1;
          } else if (l.down_exps.type == GgmlType::kQ6_K) {
            down_rc = qfn_mmq_q6_K_moe_raw(
                l.down_exps.data, b_expert_mid_, b_selected_, b_expert_down_,
                static_cast<int>(latent), static_cast<int>(local_ff),
                static_cast<int>(T * used), static_cast<int>(config_.num_experts),
                1, nullptr);
          } else {
            down_rc = qfn_mmq_q4_K_moe_raw(
                l.down_exps.data, b_expert_mid_, b_selected_, b_expert_down_,
                static_cast<int>(latent), static_cast<int>(local_ff),
                static_cast<int>(T * used), static_cast<int>(config_.num_experts),
                1, nullptr);
          }
          if (down_rc != 0) {
            throw std::runtime_error("batch expert down failed");
          }
          if (expert_timing) {
            ex_sync("expert timing sync");
            ex_down_ms += std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - ex_down0)
                              .count();
          }
          }
          if (std::getenv("HY4_DUMP_BATCH_EXPERT") != nullptr) {
            DumpBuffer("/tmp/hy4-batch-down.bin", b_expert_down_,
                       T * used * latent);
          }
        } else if (MmqMoeRawSupported(l.gate_exps.type) &&
                   MmqMoeRawSupported(l.up_exps.type) &&
                   MmqMoeRawSupported(l.down_exps.type)) {
          const std::size_t slots = static_cast<std::size_t>(T) * used;
          EnsureExpertGateUp(slots * local_ff);
          EnsureExpertMid(slots * local_ff);
          if (MmqMoeRaw(l.gate_exps.type, l.gate_exps.data, b_routed_in_,
                        b_selected_, b_expert_gate_,
                        static_cast<int>(local_ff), static_cast<int>(latent),
                        static_cast<int>(T),
                        static_cast<int>(config_.num_experts),
                        static_cast<int>(used)) != 0 ||
              MmqMoeRaw(l.up_exps.type, l.up_exps.data, b_routed_in_,
                        b_selected_, b_expert_up_, static_cast<int>(local_ff),
                        static_cast<int>(latent), static_cast<int>(T),
                        static_cast<int>(config_.num_experts),
                        static_cast<int>(used)) != 0) {
            throw std::runtime_error("batch expert gate/up (mmq) failed");
          }
          CheckKernel(hy4_swiglu_clamp(
                          b_expert_gate_, b_expert_up_, b_expert_mid_,
                          static_cast<std::uint32_t>(slots * local_ff),
                          clamp > 1e-6F
                              ? clamp
                              : std::numeric_limits<float>::infinity()),
                      "batch expert swiglu");
          if (MmqMoeRaw(l.down_exps.type, l.down_exps.data, b_expert_mid_,
                        b_selected_, b_expert_down_, static_cast<int>(latent),
                        static_cast<int>(local_ff), static_cast<int>(slots),
                        static_cast<int>(config_.num_experts), 1) != 0) {
            throw std::runtime_error("batch expert down (mmq) failed");
          }
          if (std::getenv("HY4_DUMP_BATCH_EXPERT") != nullptr) {
            DumpBuffer("/tmp/hy4-batch-down.bin", b_expert_down_,
                       T * used * latent);
          }
        } else {
          throw std::runtime_error(
              "unsupported batch expert format: gate=" +
              std::string(gufo::core::ToString(l.gate_exps.type)) +
              " up=" + std::string(gufo::core::ToString(l.up_exps.type)) +
              " down=" + std::string(gufo::core::ToString(l.down_exps.type)));
        }
        const auto ex_wsum0 = std::chrono::steady_clock::now();
        if (down_f16_out) {
          CheckKernel(hy4_moe_weighted_sum_f16(
                          b_expert_down_, b_router_weights_, b_moe_latent_, T,
                          used, latent),
                      "batch expert weighted sum f16");
        } else {
          CheckKernel(hy4_moe_weighted_sum(b_expert_down_, b_router_weights_,
                                           b_moe_latent_, T, used, latent),
                      "batch expert weighted sum");
        }
        if (expert_timing) {
          ex_sync("expert timing sync");
          ex_wsum_ms += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - ex_wsum0)
                            .count();
        }
        if (std::getenv("HY4_DUMP_BATCH_MOE") != nullptr) {
          char path[128];
          std::snprintf(path, sizeof(path), "/tmp/hy4-batch-moe-pre-r%u.bin",
                        rank_);
          DumpBuffer(path, b_moe_latent_, T * latent);
        }
        drain_eng_window();
        // The routed experts' all-reduce overlaps the shared expert, which
        // needs only the block's normalized input: the latent is staged,
        // the shared expert runs, and only then does the stream wait for the
        // peer's latent. The exchange is AllReduce's, chunk for chunk and
        // in each chunk's precision, so the sum is the same bits. Every
        // chunk is added before the next layer's first exchange is staged,
        // the order ProjectOutSliced keeps.
        const bool overlap_latent =
            T > 0 && comm_ && comm_->world_size() > 1 &&
            std::getenv("HY4_NO_SLICED_AR") == nullptr;
        std::vector<Communicator::QueuedPartial> latent_ar;
        std::vector<std::uint32_t> latent_offset, latent_count;
        std::vector<std::uint8_t> latent_half;
        // The exchange profile's events of each chunk, when one is armed.
        std::vector<std::array<hipEvent_t, 4>> latent_profile;
        if (overlap_latent) {
          ArmArProfile();
          if (!ar_samples_.empty()) DrainArProfile();
          const std::uint32_t latent_floats = T * latent;
          const std::uint32_t chunk_floats =
              std::min(ArChunkFloats(), 24u << 20);
          for (std::uint32_t offset = 0; offset < latent_floats;
               offset += chunk_floats) {
            const std::uint32_t chunk =
                std::min(chunk_floats, latent_floats - offset);
            const bool half = UseArF16(kArLatent, chunk);
            latent_offset.push_back(offset);
            latent_count.push_back(chunk);
            latent_half.push_back(half ? 1 : 0);
            latent_ar.emplace_back();
            latent_profile.emplace_back();
            latent_profile.back().fill(nullptr);
            StartSliced(b_moe_latent_ + offset, chunk, &latent_ar.back(), half,
                        latent_profile.back().data());
          }
        } else if (expert_timing) {
          const auto ex_ar0 = std::chrono::steady_clock::now();
          AllReduce(b_moe_latent_, T * latent, kArLatent);
          ex_ar_ms += std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - ex_ar0)
                          .count();
        } else {
          AllReduce(b_moe_latent_, T * latent, kArLatent);
        }
        if (std::getenv("HY4_DUMP_BATCH_MOE") != nullptr) {
          char path[128];
          std::snprintf(path, sizeof(path), "/tmp/hy4-batch-moe-post-r%u.bin",
                       rank_);
          DumpBuffer(path, b_moe_latent_, T * latent);
        }
        const auto ex_shared0 = std::chrono::steady_clock::now();
        if (!overlap_latent) {
          const auto ex_rup0 = std::chrono::steady_clock::now();
          DenseMatmulN(l.routed_up, b_moe_latent_, b_ffn_out_, hidden, T, latent);
          if (expert_timing) {
            ex_sync("expert timing sync");
            ex_rup_ms += std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - ex_rup0)
                             .count();
          }
        }
        const bool shared_gemv =
            T <= 8 && std::getenv("HY4_NO_GEMV_DENSE") == nullptr &&
            !Hy4FileExists("/tmp/hy4-no-gemv-dense") &&
            l.gate_shexp.type == GgmlType::kQ8_0 &&
            l.up_shexp.type == GgmlType::kQ8_0 &&
            l.down_shexp.type == GgmlType::kQ8_0 &&
            hy4_gemv_swiglu(static_cast<int>(l.gate_shexp.type),
                            l.gate_shexp.data, l.up_shexp.data, b_norm_,
                            b_shared_mid_, config_.expert_ff, hidden, 0.0F, T,
                            gemv_scratch_, nullptr) == 0;
        if (shared_gemv) {
          if (hy4_gemv(static_cast<int>(l.down_shexp.type), l.down_shexp.data,
                       b_shared_mid_, b_shared_out_, hidden,
                       config_.expert_ff, T, gemv_scratch_, nullptr) != 0) {
            throw std::runtime_error("shared expert gemv down failed");
          }
        } else if (up16_enabled_ && T >= 128 && norm_f16 != nullptr &&
                   l.down_shexp.type == GgmlType::kQ8_0 &&
                   config_.expert_ff % 256 == 0 &&
                   !Hy4FileExists("/tmp/hy4-no-dual-swiglu") &&
                   gufo::hip::TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
                       l.gate_shexp.type, l.up_shexp.type, l.gate_shexp.data,
                       l.up_shexp.data, norm_f16, b_shared_mid_, T,
                       config_.expert_ff, hidden, nullptr)) {
          gufo::hip::LaunchBatchedQuantGEMMFp16(
              l.down_shexp.type, l.down_shexp.data, b_shared_mid_,
              b_shared_out_, T, hidden, config_.expert_ff, nullptr);
        } else if (!NoStep9() && !NoStep9Swiglu() && T >= 9 &&
                   T <= step31_swiglu_max_t && norm_f16 != nullptr &&
                   l.gate_shexp.type == l.up_shexp.type &&
                   (l.down_shexp.type == GgmlType::kQ8_0 ||
                    l.down_shexp.type == GgmlType::kQ4_K ||
                    l.down_shexp.type == GgmlType::kQ6_K) &&
                   config_.expert_ff % 256u == 0u && hidden % 256u == 0u &&
                   std::getenv("HY4_NO_F16_DENSE") == nullptr &&
                   !Hy4FileExists("/tmp/hy4-no-f16-dense-mid") &&
                   hy4_f16_dense_swiglu(
                       static_cast<int>(l.gate_shexp.type),
                       l.gate_shexp.data, l.up_shexp.data, norm_f16,
                       b_shared_mid_, config_.expert_ff, T, hidden, 3u, 0.0F,
                       nullptr) == 0 &&
                   hy4_f16_dense(
                       static_cast<int>(l.down_shexp.type),
                       l.down_shexp.data, b_shared_mid_, b_shared_out_, hidden,
                       T, config_.expert_ff, 1u, 1u, nullptr) == 0) {
        } else if (T >= 9 && T <= 128 && norm_f16 != nullptr &&
                   l.gate_shexp.type == l.up_shexp.type &&
                   (l.gate_shexp.type == GgmlType::kQ8_0 ||
                    l.gate_shexp.type == GgmlType::kQ4_K ||
                    l.gate_shexp.type == GgmlType::kQ6_K) &&
                   config_.expert_ff % 16 == 0 && hidden % 256 == 0 &&
                   std::getenv("HY4_NO_F16_DENSE") == nullptr &&
                   !Hy4FileExists("/tmp/hy4-no-f16-dense-mid") &&
                   hy4_f16_dense_pair(
                       static_cast<int>(l.gate_shexp.type), l.gate_shexp.data,
                       b_shared_gate_, config_.expert_ff, l.up_shexp.data,
                       b_shared_up_, config_.expert_ff, norm_f16, T, hidden,
                       1u, nullptr) == 0) {
          CheckKernel(hy4_swiglu_clamp(
                          b_shared_gate_, b_shared_up_, b_shared_mid_,
                          T * config_.expert_ff,
                          std::numeric_limits<float>::infinity()),
                      "batch shared swiglu");
          DenseMatmulN(l.down_shexp, b_shared_mid_, b_shared_out_, hidden, T,
                       config_.expert_ff);
        } else {
          DenseMatmulN(l.gate_shexp, b_norm_, b_shared_gate_,
                       config_.expert_ff, T, hidden, norm_q8, norm_f16);
          DenseMatmulN(l.up_shexp, b_norm_, b_shared_up_, config_.expert_ff, T,
                       hidden, norm_q8, norm_f16);
          CheckKernel(hy4_swiglu_clamp(
                          b_shared_gate_, b_shared_up_, b_shared_mid_,
                          T * config_.expert_ff,
                          std::numeric_limits<float>::infinity()),
                      "batch shared swiglu");
          DenseMatmulN(l.down_shexp, b_shared_mid_, b_shared_out_, hidden, T,
                       config_.expert_ff);
        }
        bool fused_rup_add = false;
        if (overlap_latent) {
          for (std::size_t k = 0; k < latent_ar.size(); ++k) {
            FinishSliced(latent_ar[k], b_moe_latent_ + latent_offset[k],
                         latent_count[k], latent_half[k] != 0, kArLatent,
                         latent_profile[k].data());
          }
          fused_rup_add =
              T <= 8 && !expert_timing && l.routed_up.type == GgmlType::kQ8_0 &&
              std::getenv("HY4_NO_GEMV_DENSE") == nullptr &&
              !Hy4FileExists("/tmp/hy4-no-gemv-dense") &&
              hy4_gemv_add(static_cast<int>(l.routed_up.type), l.routed_up.data,
                           b_moe_latent_, b_shared_out_, b_ffn_out_, hidden,
                           latent, T, gemv_scratch_, nullptr) == 0;
          if (!fused_rup_add && T >= 9 && T <= 128 &&
              (l.routed_up.type == GgmlType::kQ8_0 ||
               l.routed_up.type == GgmlType::kQ4_K ||
               l.routed_up.type == GgmlType::kQ6_K) &&
              hidden % 16 == 0 && latent % 256 == 0 &&
              std::getenv("HY4_NO_F16_DENSE") == nullptr &&
              !Hy4FileExists("/tmp/hy4-no-f16-dense-mid") &&
              !Hy4FileExists("/tmp/hy4-no-f16-add") &&
              hy4_f16_dense_add(static_cast<int>(l.routed_up.type),
                                l.routed_up.data, b_moe_latent_, b_ffn_out_,
                                hidden, T, latent, 1u, 0u, b_shared_out_,
                                nullptr) == 0) {
            fused_rup_add = true;
          }
          if (!fused_rup_add && T > 128 && up16_enabled_ && !NoStep7() &&
              !NoStep7Proj() && latent % 256 == 0 &&
              (l.routed_up.type == GgmlType::kQ8_0 ||
               l.routed_up.type == GgmlType::kQ4_K ||
               l.routed_up.type == GgmlType::kQ6_K)) {
            const std::size_t lat_bytes =
                static_cast<std::size_t>(T) * latent * sizeof(__half);
            if (lat_bytes > dense_x_f16_cap_) {
              if (dense_x_f16_ != nullptr) {
                Check(hipFree(dense_x_f16_), "free dense f16");
              }
              Check(hipMalloc(&dense_x_f16_, lat_bytes), "alloc dense f16");
              dense_x_f16_cap_ = lat_bytes;
            }
            gufo::hip::LaunchFloatToFp16(
                b_moe_latent_, dense_x_f16_,
                static_cast<std::size_t>(T) * latent, nullptr);
            gufo::hip::LaunchBatchedQuantGEMMResidualFp16(
                l.routed_up.type, l.routed_up.data, dense_x_f16_, b_shared_out_,
                T, hidden, latent, nullptr);
            ffn_post_in = b_shared_out_;
            fused_rup_add = true;
          }
          if (!fused_rup_add) {
            DenseMatmulN(l.routed_up, b_moe_latent_, b_ffn_out_, hidden, T,
                         latent);
          }
        }
        if (!fused_rup_add) {
          CheckKernel(hy4_add_rows(b_ffn_out_, b_shared_out_, T * hidden),
                      "batch shared add");
        }
        if (expert_timing) {
          ex_sync("expert timing sync");
          ex_shared_ms += std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - ex_shared0)
                              .count();
        }
      }
      }

      if (prefill_timing) {
        Check(hipEventRecord(pf_ev[6]), "prefill event 6");
      }
      if (step9_hc_ok) {
        attn_mixes_ready = false;
        const bool next_has_engram =
            (il + 1u < run_layers_) && layers_[il + 1u].engram_index >= 0 &&
            std::getenv("HY4_NO_ENGRAM") == nullptr;
        if (il + 1u < run_layers_ && !next_has_engram &&
            layers_[il + 1u].hc_attn_fn.type == GgmlType::kF32) {
          const DeviceLayer& nl = layers_[il + 1u];
          void* out_f16 =
              (T >= 9u && up16_enabled_ && hidden % 256u == 0u)
                  ? EnsureFp16Buf(&b_norm_f16_, &b_norm_f16_cap_,
                                  static_cast<std::size_t>(T) * hidden)
                  : nullptr;
          CheckKernel(
              hy4_hc_step_fused_f16(
                  b_hc_state_, ffn_post_in, nullptr, 0,
                  l.ffn_post_norm.as<float>(), b_hc_post_,
                  nl.hc_attn_fn.as<float>(), nl.hc_attn_scale.as<float>(),
                  nl.hc_attn_base.as<float>(), nl.attn_norm.as<float>(),
                  b_hc_state_, b_hc_pre_, b_hc_post_, b_norm_, out_f16, hc,
                  hidden, T, config_.rms_eps, config_.hc_magnitude,
                  config_.hc_eps),
              "batch hc ffn->next attn step9");
          step9_norm_ready = true;
        } else {
          CheckKernel(
              hy4_hc_step_fused_f16(
                  b_hc_state_, ffn_post_in, nullptr, 0,
                  l.ffn_post_norm.as<float>(), b_hc_post_, nullptr, nullptr,
                  nullptr, nullptr, b_hc_state_, nullptr, nullptr, nullptr,
                  nullptr, hc, hidden, T, config_.rms_eps, config_.hc_magnitude,
                  config_.hc_eps),
              "batch hc ffn post step9");
        }
      } else {
        CheckKernel(hy4_rms_norm(ffn_post_in, l.ffn_post_norm.as<float>(),
                                 b_norm_, T, hidden, config_.rms_eps),
                    "batch ffn post norm");
        // The post update and the next layer's attention mixes in one pass,
        // unless this is the last layer or an Engram layer comes next and
        // changes the streams first.
        attn_mixes_ready = false;
        if (hc_post_mix_fused && il + 1 < run_layers_ &&
            layers_[il + 1].engram_index < 0 && HcFused() &&
            layers_[il + 1].hc_attn_fn.type == GgmlType::kF32) {
          CheckKernel(hy4_hc_post_norm_mix(
                          b_hc_state_, b_norm_, b_hc_post_,
                          layers_[il + 1].hc_attn_fn.as<float>(), b_hc_next_,
                          b_hc_mixes_, hc, hidden, T, 2 * hc, config_.rms_eps),
                      "batch hc ffn post mix");
          attn_mixes_ready = true;
        } else {
          CheckKernel(hy4_hc_post_batch(b_hc_state_, b_norm_, b_hc_post_, hc,
                                        hidden, T, b_hc_next_),
                      "batch hc ffn post");
        }
        std::swap(b_hc_state_, b_hc_next_);
      }
      if (ltrace) {
        LogLayerTrace("ltrace", "chunk", trace_u_pos, T, il,
                      b_hc_state_ +
                          static_cast<std::size_t>(trace_row) * hc * hidden,
                      hc * hidden);
      }
      if (nan_check) {
        const std::size_t norm_first =
            static_cast<std::size_t>(T - NanProbeRows(T, il, 2));
        NanProbe(il * kNanProbes + 2, b_norm_ + norm_first * hidden,
                 hidden * (T - norm_first));
        const std::size_t state_first =
            static_cast<std::size_t>(T - NanProbeRows(T, il, 3));
        NanProbe(il * kNanProbes + 3, b_hc_state_ + state_first * hc * hidden,
                 hc * hidden * (T - state_first));
      }
      if (prefill_timing) {
        Check(hipDeviceSynchronize(), "prefill ffn timing sync");
        pf_ffn_ms += std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - pf_ffn0)
                         .count();
        Check(hipEventRecord(pf_ev[7]), "prefill event 7");
        Check(hipDeviceSynchronize(), "prefill event timing sync");
        float ms[7] = {};
        for (int e = 0; e < 7; ++e) {
          Check(hipEventElapsedTime(&ms[e], pf_ev[e], pf_ev[e + 1]),
                "prefill event elapsed");
        }
        pf_proj_ms += ms[1];
        pf_core_ms += ms[2];
        pf_out_ms += ms[3];
        pf_experts_ms += ms[5];
        for (auto& ev : pf_ev) Check(hipEventDestroy(ev), "prefill event free");
      }
      if (Hy4DumpBatchLayers()) {
        char path[128];
        std::snprintf(path, sizeof(path), "/tmp/hy4-batch-layer%u.bin", il);
        Check(hipDeviceSynchronize(), "batch layer dump sync");
        FILE* f = std::fopen(path, "wb");
        if (f != nullptr) {
          std::fwrite(b_hc_state_, sizeof(float), T * hc * hidden, f);
          std::fclose(f);
        }
      }
    }
    }

    if (prefill_timing) {
      Check(hipDeviceSynchronize(), "prefill total timing sync");
      for (const IndexerEvents& events : indexer_events) {
        float span[3] = {};
        for (int e = 0; e < 3; ++e) {
          Check(hipEventElapsedTime(&span[e], events.at[e], events.at[e + 1]),
                "indexer event elapsed");
        }
        idx_prep_ms += span[0];
        idx_select_ms += span[1];
        idx_sparse_ms += span[2];
        for (const hipEvent_t ev : events.at) {
          Check(hipEventDestroy(ev), "indexer event free");
        }
      }
      indexer_events.clear();
      std::fprintf(stderr,
                   "[idx] T=%u prep=%.1f select=%.1f attn=%.1f alloc=%.1f ms\n",
                   T, idx_prep_ms, idx_select_ms, idx_sparse_ms,
                   idx_alloc_ms);
      const double total = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - pf_all0)
                               .count();
      std::fprintf(stderr,
                   "[prefill] T=%u total=%.1fms engram=%.1f attn=%.1f "
                   "(proj=%.1f core=%.1f out=%.1f) ffn=%.1f "
                   "(experts=%.1f) arenq=%.1f/%llu other=%.1f\n",
                   T, total, pf_engram_ms, pf_attn_ms, pf_proj_ms, pf_core_ms,
                   pf_out_ms, pf_ffn_ms, pf_experts_ms, dbg_ar_ms_,
                   static_cast<unsigned long long>(dbg_ar_calls_),
                   total - pf_engram_ms - pf_attn_ms - pf_ffn_ms);
      if (expert_timing) {
        std::fprintf(stderr,
                     "[expert] host=%.1f gateup=%.1f down=%.1f wsum=%.1f "
                     "router=%.1f rdown=%.1f rup=%.1f shared=%.1f ar=%.1f "
                     "ms\n",
                     ex_host_ms, ex_gu_ms, ex_down_ms, ex_wsum_ms,
                     ex_router_ms, ex_rdown_ms, ex_rup_ms, ex_shared_ms,
                     ex_ar_ms);
        std::fprintf(stderr,
                     "[proj] qpath=%.1f (wqa=%.1f wqb=%.1f absorb=%.1f) "
                     "wkv=%.1f idx_attn=%.1f swa_attn=%.1f dense_attn=%.1f "
                     "ar_attn=%.1f ar_engram=%.1f ms\n",
                     p_q_ms, p_wqa_ms, p_wqb_ms, p_abs_ms, p_kv_ms, p_idx_ms,
                     p_swa_ms, p_dense_ms, p_ar_attn_ms, ar_engram_ms_);
      }
    }
    // Every chunk, so a fault is attributed to the chunk it started in.
    if (layer_probes_) {
      constexpr std::uint32_t kProbes = kNanProbes;
      std::vector<std::uint32_t> flags(static_cast<std::size_t>(run_layers_) *
                                       kProbes);
      Check(hipMemcpy(flags.data(), nan_flags_,
                      flags.size() * sizeof(std::uint32_t),
                      hipMemcpyDeviceToHost),
            "nan flags copy");
      for (std::uint32_t i = 0; i < run_layers_; ++i) {
        const bool bad =
            std::any_of(flags.begin() + i * kProbes,
                        flags.begin() + (i + 1) * kProbes,
                        [](std::uint32_t flag) { return flag != 0; });
        if (bad) {
          // 0 attention output after its reduce, 1 the residual after
          // attention, 2 the block output after the FFN, 3 the residual
          // after the FFN, 4 the Engram rows, 5 the Engram KV, 7 the
          // attention output before its reduce: every probe of the first
          // bad layer, so a reduce fault tells from a local one.
          std::fprintf(stderr, "[nan] chunk T=%u first bad layer=%u probes",
                       T, i);
          for (std::uint32_t k = 0; k < kProbes; ++k) {
            if (flags[i * kProbes + k] != 0) {
              std::fprintf(stderr, " %u", k);
            }
          }
          std::fprintf(stderr, "\n");
          const int focused =
              i < focus_index_.size() ? focus_index_[i] : -1;
          if (focus_ != nullptr && focused >= 0) {
            // Which element of the focused layer went first, per probe.
            std::vector<std::uint32_t> words(static_cast<std::size_t>(kNanProbes) * 3);
            Check(hipMemcpy(words.data(),
                            focus_ + static_cast<std::size_t>(focused) * kNanProbes * 3,
                            words.size() * sizeof(words[0]), hipMemcpyDeviceToHost),
                  "nan focus copy");
            std::fprintf(stderr,
                         "[nan] focus widths hidden=%u hc=%u kv_lora=%u"
                         " kv_row_width=%u value_length_mla=%u"
                         " engram_columns=%u engram_head_dim=%u\n",
                         hidden, hc, config_.kv_lora_rank, config_.kv_row_width,
                         config_.value_length_mla, config_.engram_columns,
                         config_.engram_head_dim);
            std::fprintf(stderr, "[nan] focus layer %u rows", i);
              for (std::uint32_t k = 0; k < kNanProbes; ++k) {
                if (words[k * 3] != 0) {
                  std::fprintf(stderr, " probe %u: %u values, first at elt %u", k,
                               words[k * 3 + 1], words[k * 3 + 2]);
                }
              }
            std::fprintf(stderr, "\n");
          }
          // A dump must never take the request, or the pair, down with it:
          // an exception here left the ranks' exchanges out of step once.
          try {
            if (!batch_mode) DumpBadLayer(i, T);
          } catch (const std::exception& error) {
            std::fprintf(stderr, "[nan] dump failed: %s\n", error.what());
          }
          break;
        }
      }
      Check(hipMemset(nan_flags_, 0,
                      static_cast<std::size_t>(run_layers_) * kProbes *
                          sizeof(std::uint32_t)),
            "nan flags clear");
      try {
        if (!batch_mode) EngramDumpWrite(T);
      } catch (const std::exception& error) {
        std::fprintf(stderr, "[engram] dump failed: %s\n", error.what());
      }
      if (focus_ != nullptr) ArmFocus();
    }
    if (ar_diag_ != nullptr || ar_gate_on_ || ar_recheck_) {
      char where[64];
      std::snprintf(where, sizeof(where), "prefill T=%u", T);
      ReportArProbes(where);
      ReportGate(where);
      ReportRecheck(where);
    }
    if (batch_mode) {
      for (State* s : batch_states_) {
        if (s != nullptr) s->restored_logits.clear();
      }
      // Step 26 boundary fix: a PrefillBesideDecode pass carries the prompt
      // rows first, all of them one state's (`argmax_first`), then one row per
      // decoder. Those prompt rows are committed history and never reach the
      // single-stream branch below, so stage them here: flush the state's
      // earlier batched commits first, mask its vision spans, and hand the run
      // to the corpus as one continuation. Draft/verify passes are excluded.
      if (rank_ == 0u && !spec_verify_pass_ && Step26CorpusEnabled() &&
          argmax_first > 0u && argmax_first <= T &&
          batch_states_[0] != nullptr) {
        bool rows_share_state = true;
        for (std::uint32_t t = 0; t < argmax_first; ++t) {
          if (batch_states_[tok_state[t]] != batch_states_[0]) {
            rows_share_state = false;
            break;
          }
        }
        if (rows_share_state) {
          State& prefill = *batch_states_[0];
          FlushCorpusBuffer(prefill);
          std::vector<std::int32_t> masked_scratch;
          const auto masked = MaskEngramSlice(
              prefill, tokens.subspan(0, argmax_first),
              static_cast<std::uint32_t>(prefill.tokens.size()),
              &masked_scratch);
          {
            std::lock_guard<std::mutex> corpus_lock(shared_corpus_mu_);
            shared_corpus_.IngestContinuation(&prefill, prefill.tokens.size(),
                                              masked);
          }
        }
      }
      // Step 27: a pure multi-slice prefill pass carries one contiguous run
      // per state and no argmax rows. Each run is committed history, so feed
      // it as that state's own continuation: the stream stays contiguous with
      // the state's earlier chunks (a 4096-token prompt split over several
      // batched passes) without interleaving the other slices into it.
      if (rank_ == 0u && !spec_verify_pass_ && Step26CorpusEnabled() &&
          chunk_argmax == nullptr && argmax_first == 0u) {
        for (const auto& run : state_runs) {
          const std::uint32_t begin = run[0];
          const std::uint32_t end = run[1];
          if (run[2] >= batch_states_.size() || end <= begin ||
              batch_states_[run[2]] == nullptr) {
            continue;
          }
          State& slice = *batch_states_[run[2]];
          FlushCorpusBuffer(slice);
          std::vector<std::int32_t> run_scratch;
          const auto masked = MaskEngramSlice(
              slice, tokens.subspan(begin, end - begin), tok_pos[begin],
              &run_scratch);
          {
            std::lock_guard<std::mutex> corpus_lock(shared_corpus_mu_);
            shared_corpus_.IngestContinuation(&slice, tok_pos[begin], masked);
          }
        }
      }
      if (!batch_tree_mode) {
        for (std::uint32_t t = 0; t < T; ++t) {
          batch_states_[tok_state[t]]->tokens.push_back(tokens[t]);
        }
      }
    } else if (!tree_mode) {
      current_->restored_logits.clear();
      // Step 26 Track 2: a genuine prompt chunk feeds the rank-0 cross-session
      // corpus (vision token spans are masked to -1 so no image placeholder
      // forms a bogus n-gram). Draft/verify rows are skipped: they are not
      // committed history. Chunks of one prompt continue one seamless run, so a
      // 4096-token prompt split into chunks yields long matches. Any tokens the
      // state staged from a batched cycle are flushed first so that run stays
      // contiguous.
      if (rank_ == 0u && !spec_verify_pass_ && Step26CorpusEnabled()) {
        FlushCorpusBuffer(*current_);
        std::vector<std::int32_t> masked_scratch;
        const std::size_t prompt_start = current_->tokens.size();
        const auto masked = MaskEngramSlice(
            *current_, tokens, static_cast<std::uint32_t>(prompt_start),
            &masked_scratch);
        {
          std::lock_guard<std::mutex> corpus_lock(shared_corpus_mu_);
          shared_corpus_.IngestContinuation(current_, prompt_start, masked);
        }
      }
      current_->tokens.insert(current_->tokens.end(), tokens.begin(),
                              tokens.end());
    } else if (current_ != nullptr) {
      current_->restored_logits.clear();
    }
    // Step 32: capture each in-pass boundary's PrivateState (logits, optional
    // spec_h and DFly taps), using the exact byte layout of CopyPrivateOut.
    // The live state's spec_h/spec_valid are not mutated; the final-row head
    // below still runs when want_logits asked for it.
    if (has_in_pass) {
      if (batch_mode && !batch_states_.empty() && batch_states_[0] != nullptr) {
        current_ = batch_states_[0];
      }
      State& capture_state = *current_;
      capture_state.in_pass_positions.assign(capture_boundaries.begin(),
                                             capture_boundaries.end());
      capture_state.in_pass_privates.clear();
      capture_state.in_pass_privates.reserve(in_pass_rows.size());
      const std::size_t logits_bytes = LogitsBytes();
      const std::size_t spec_bytes =
          static_cast<std::size_t>(config_.hidden_size) * sizeof(float);
      const std::uint32_t tap_stride = IndexerCellCapacity();
      const std::size_t tap_bytes =
          static_cast<std::size_t>(tap_stride) * sizeof(std::int32_t);
      const std::size_t total_bytes = PrivateStateBytes();
      const std::uint32_t spec_valid =
          (capture_state.spec_h != nullptr && SpeculationEnabled()) ? 1u : 0u;
      const std::uint32_t dfly_slots = DflyLayerCount();
      const bool batch_in_pass_head = in_pass_rows.size() >= 2u;
      if (batch_in_pass_head) {
        EnsureVerifyScratch();
        OutputHeadBatch(in_pass_rows, verify_logits_, verify_rows_);
      }
      for (std::size_t i = 0; i < in_pass_rows.size(); ++i) {
        if (!batch_in_pass_head) {
          OutputHead(b_hc_state_ +
                     static_cast<std::size_t>(in_pass_rows[i]) * hc * hidden);
        }
        const float* logits_src =
            batch_in_pass_head
                ? verify_logits_ +
                      i * static_cast<std::size_t>(config_.vocab_size)
                : logits_;
        const float* spec_src =
            batch_in_pass_head
                ? verify_rows_ +
                      i * static_cast<std::size_t>(config_.hidden_size)
                : final_norm_;
        std::vector<std::byte> packed(total_bytes);
        std::byte* dst = packed.data();
        Check(hipMemcpy(dst, logits_src, logits_bytes, hipMemcpyDeviceToHost),
              "in-pass private logits capture");
        dst += logits_bytes;
        std::memcpy(dst, &spec_valid, sizeof(spec_valid));
        dst += sizeof(spec_valid);
        if (spec_valid != 0) {
          Check(hipMemcpy(dst, spec_src, spec_bytes,
                          hipMemcpyDeviceToHost),
                "in-pass private spec_h capture");
        } else {
          std::memset(dst, 0, spec_bytes);
        }
        dst += spec_bytes;
        std::uint32_t has_taps = 0u;
        if (in_pass_tap_capture) {
          for (std::uint32_t slot = 0; slot < dfly_slots; ++slot) {
            if (in_pass_tap_has_sel[i * in_pass_dfly_slots +
                                    static_cast<std::size_t>(slot)] != 0u) {
              has_taps = 1u;
              break;
            }
          }
        }
        std::memcpy(dst, &tap_stride, sizeof(tap_stride));
        dst += sizeof(tap_stride);
        std::memcpy(dst, &has_taps, sizeof(has_taps));
        dst += sizeof(has_taps);
        for (std::uint32_t slot = 0; slot < dfly_slots; ++slot) {
          std::uint32_t has_sel = 0u;
          if (has_taps != 0u &&
              in_pass_tap_has_sel[i * in_pass_dfly_slots +
                                  static_cast<std::size_t>(slot)] != 0u) {
            has_sel = 1u;
          }
          std::memcpy(dst, &has_sel, sizeof(has_sel));
          dst += sizeof(has_sel);
          if (has_sel != 0u) {
            std::memcpy(dst,
                        in_pass_tap_cells[i].data() +
                            static_cast<std::size_t>(slot) * tap_stride,
                        tap_bytes);
          } else {
            std::memset(dst, 0, tap_bytes);
          }
          dst += tap_bytes;
        }
        if (static_cast<std::size_t>(dst - packed.data()) != total_bytes) {
          throw std::logic_error("in-pass private state packing mismatch");
        }
        capture_state.in_pass_privates.push_back(std::move(packed));
      }
    }
    if (want_logits && !batch_mode) {
      if (const char* dump = std::getenv("HY4_DUMP_LAST")) {
        DumpBuffer(dump, b_hc_state_ +
                             static_cast<std::size_t>(T - 1) * hc * hidden,
                   hc * hidden);
      }
      OutputHead(b_hc_state_ + static_cast<std::size_t>(T - 1) * hc * hidden);
      RememberSpecH();
      if (want_logits) DumpLogits("prefill");
    }
    if (chunk_argmax != nullptr)
      ChunkArgmax(T, chunk_argmax, need_full_logits, argmax_first,
                  rank0_only_logits);
    // Step 27: a mixed pass that also finishes a prompt runs the head over the
    // prompt's last row after the decoder rows are done, so the prompt needs no
    // second pass of its own. `OutputHead` + `RememberSpecH` write
    // flat_norm_/hc_mixes_/hc_pre_/final_/final_norm_/logits_ and the state's
    // spec_h, never `verify_rows_` or `verify_argmax_`, so the decoder rows the
    // ChunkArgmax call above consumed stay intact.
    if (chunk_argmax != nullptr && batch_mode && want_prefill_logits &&
        argmax_first > 0u && argmax_first <= T &&
        batch_states_[0] != nullptr) {
      current_ = batch_states_[0];
      OutputHead(b_hc_state_ +
                 static_cast<std::size_t>(argmax_first - 1u) * hc * hidden);
      RememberSpecH();
    }
    // Step 34 Track 1: once every image token is committed history, release
    // the request-owned prompt/embeddings promptly while keeping the compact
    // M-RoPE geometry (rope / rope_images_dev / rope_prefix_len / rope_delta /
    // rope_images_count) so HasVisionRope()/HasVisionPrompt() stay true.
    if (!batch_mode && !spec_verify_pass_ && !tree_mode && !batch_tree_mode &&
        current_ != nullptr && current_->vision_prompt != nullptr &&
        current_->tokens.size() >= current_->rope_prefix_len) {
      bool all_injected = true;
      for (const auto& img : current_->vision_prompt->images) {
        if (static_cast<std::uint64_t>(img.grid.offset) +
                img.grid.TokenCount() >
            current_->tokens.size()) {
          all_injected = false;
          break;
        }
      }
      if (all_injected) {
        current_->vision_prompt.reset();
        current_->encoded_images.clear();
      }
    }
  }

void Hy4Engine::Impl::DenseFfn(const DeviceLayer& l, std::uint32_t il) {
    DenseMatvec(l.dense_gate, norm_, dense_gate_, config_.dense_ff,
                config_.hidden_size);
    DenseMatvec(l.dense_up, norm_, dense_up_, config_.dense_ff,
                config_.hidden_size);
    const float limit = std::numeric_limits<float>::infinity();
    CheckKernel(hy4_swiglu_clamp(dense_gate_, dense_up_, dense_mid_,
                                 config_.dense_ff, limit),
                "dense swiglu");
    DenseMatvec(l.dense_down, dense_mid_, ffn_out_, config_.hidden_size,
                config_.dense_ff);
    (void)il;
  }

void Hy4Engine::Impl::MoE(const DeviceLayer& l, std::uint32_t il) {
    const std::uint32_t hidden = config_.hidden_size;
    const std::uint32_t latent = config_.expert_latent;
    const std::uint32_t used = config_.experts_used;
    const std::uint32_t local_ff = plan_.experts.ff_count;
    const float clamp =
        il < config_.swiglu_clamp_exp.size() ? config_.swiglu_clamp_exp[il]
                                             : 0.0F;
    DenseMatvec(l.router, norm_, router_logits_, config_.num_experts, hidden);
    DenseMatvec(l.routed_down, norm_, routed_in_, latent, hidden);
    CheckKernel(hy4_router_topk(
                    router_logits_,
                    l.router_bias.empty() ? nullptr : l.router_bias.as<float>(),
                    1, config_.num_experts, used, config_.expert_weights_scale,
                    selected_, router_weights_),
                "router");
    if (std::getenv("HY4_DUMP_ROUTER") != nullptr) {
      DumpInt("/tmp/hy4-selected.bin", selected_, used);
      DumpBuffer("/tmp/hy4-weights.bin", router_weights_, used);
    }
    if (l.gate_exps.type != l.up_exps.type) {
      throw std::runtime_error("gate/up expert types differ");
    }
    if (qfn_mmq_moe_vec(static_cast<int>(l.gate_exps.type), l.gate_exps.data,
                        routed_in_, selected_, expert_gate_,
                        static_cast<int>(local_ff), static_cast<int>(latent),
                        1, static_cast<int>(config_.num_experts),
                        static_cast<int>(used), nullptr, l.up_exps.data,
                        expert_up_) != 0) {
      throw std::runtime_error("expert gate/up projection failed");
    }
    CheckKernel(hy4_swiglu_clamp(expert_gate_, expert_up_, expert_mid_,
                                 used * local_ff,
                                 clamp > 1e-6F
                                     ? clamp
                                     : std::numeric_limits<float>::infinity()),
                "expert swiglu");
    // Down projection. The MMQ 16-row tile beats llama.cpp's routed MMVQ
    // dispatch for this shape (1536 rows x 1536 K, 16 experts): 68.8 vs 67.1
    // tok/s on the 6-layer bench, so MMQ stays the default.
    int down_rc = -1;
    if (std::getenv("HY4_Q6K_MMVQ") != nullptr &&
        (l.down_exps.type == GgmlType::kQ6_K ||
         l.down_exps.type == GgmlType::kQ4_K)) {
      down_rc = qfn_mmq_moe_vec(
          static_cast<int>(l.down_exps.type), l.down_exps.data, expert_mid_,
          selected_, expert_down_, static_cast<int>(latent),
          static_cast<int>(local_ff), 1, static_cast<int>(config_.num_experts),
          static_cast<int>(used), nullptr, nullptr, nullptr);
    } else if (MmqMoeRawSupported(l.down_exps.type)) {
      down_rc = MmqMoeRaw(l.down_exps.type, l.down_exps.data, expert_mid_,
                          selected_, expert_down_, static_cast<int>(latent),
                          static_cast<int>(local_ff), static_cast<int>(used),
                          static_cast<int>(config_.num_experts), 1);
    }
    if (down_rc != 0) throw std::runtime_error("expert down projection failed");
    if (std::getenv("HY4_DUMP_EXPERTS") != nullptr) {
      DumpBuffer("/tmp/hy4-expert-down.bin", expert_down_, used * latent);
      DumpBuffer("/tmp/hy4-expert-mid.bin", expert_mid_, used * local_ff);
    }
    CheckKernel(hy4_moe_weighted_sum(expert_down_, router_weights_,
                                     moe_latent_, 1, used, latent),
                "expert weighted sum");
    Communicator::QueuedPartial queued;
    const auto ar_start = std::chrono::steady_clock::now();
    if (std::getenv("HY4_NO_AR_OVERLAP") != nullptr) {
      AllReduce(moe_latent_, latent, kArLatentRow);
    } else {
      StartOverlappedAllReduce(moe_latent_, latent, &queued);
    }
    const auto ar_queued = std::chrono::steady_clock::now();

    // The shared expert does not depend on the routed partial sum; run it
    // while the TP2 exchange is in flight.
    DenseMatvec(l.gate_shexp, norm_, shared_gate_, config_.expert_ff, hidden);
    DenseMatvec(l.up_shexp, norm_, shared_up_, config_.expert_ff, hidden);
    CheckKernel(hy4_swiglu_clamp(shared_gate_, shared_up_, shared_mid_,
                                 config_.expert_ff,
                                 std::numeric_limits<float>::infinity()),
                "shared swiglu");
    DenseMatvec(l.down_shexp, shared_mid_, shared_out_, hidden,
                config_.expert_ff);
    const auto ar_before_finish = std::chrono::steady_clock::now();
    FinishOverlappedAllReduce(moe_latent_, latent, queued);
    const auto ar_done = std::chrono::steady_clock::now();
    if (std::getenv("HY4_DETAIL_TIMING") != nullptr) {
      const auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
      };
      std::fprintf(stderr, "[hy4] moe ar queue %.1f finish %.1f ms\n",
                   ms(ar_start, ar_queued), ms(ar_before_finish, ar_done));
    }
    if (const char* p = std::getenv("HY4_DUMP_MOE_LATENT")) {
      DumpBuffer(p, moe_latent_, latent);
    }
    DenseMatvec(l.routed_up, moe_latent_, ffn_out_, hidden, latent);
    if (const char* p = std::getenv("HY4_DUMP_SHARED_OUT")) {
      DumpBuffer(p, shared_out_, hidden);
    }
    CheckKernel(hy4_add_rows(ffn_out_, shared_out_, hidden), "shared add");
    if (const char* p = std::getenv("HY4_DUMP_FFN_SUM")) {
      DumpBuffer(p, ffn_out_, hidden);
    }
  }

void Hy4Engine::Impl::MoeBf16(const DeviceLayer& l, std::uint32_t il) {
    const std::uint32_t hidden = config_.hidden_size;
    const std::uint32_t latent = config_.expert_latent;
    const std::uint32_t used = config_.experts_used;
    const std::uint32_t local_ff = plan_.experts.ff_count;
    const float clamp =
        il < config_.swiglu_clamp_exp.size() ? config_.swiglu_clamp_exp[il]
                                             : 0.0F;
    DenseMatvec(l.router, norm_, router_logits_, config_.num_experts, hidden);
    DenseMatvec(l.routed_down, norm_, routed_in_, latent, hidden);
    CheckKernel(hy4_router_topk(
                    router_logits_,
                    l.router_bias.empty() ? nullptr : l.router_bias.as<float>(),
                    1, config_.num_experts, used, config_.expert_weights_scale,
                    selected_, router_weights_),
                "mtp router");
    std::vector<std::int32_t> sel(used);
    Check(hipMemcpy(sel.data(), selected_, used * sizeof(std::int32_t),
                    hipMemcpyDeviceToHost),
          "mtp selected");
    const std::uint32_t type = TypeCode(l.gate_exps.type);
    const std::size_t elem = 2;  // bf16
    const std::size_t gate_stride =
        static_cast<std::size_t>(local_ff) * latent * elem;
    const std::size_t down_stride =
        static_cast<std::size_t>(latent) * local_ff * elem;
    const auto* gate_base = static_cast<const char*>(l.gate_exps.data);
    const auto* up_base = static_cast<const char*>(l.up_exps.data);
    const auto* down_base = static_cast<const char*>(l.down_exps.data);
    for (std::uint32_t u = 0; u < used; ++u) {
      const std::int32_t e = sel[u];
      if (hy4_dense_matvec_coalesced(
              gate_base + static_cast<std::size_t>(e) * gate_stride, type,
              routed_in_, expert_gate_ + static_cast<std::size_t>(u) * local_ff,
              local_ff, latent) == 0 ||
          hy4_dense_matvec_coalesced(
              up_base + static_cast<std::size_t>(e) * gate_stride, type,
              routed_in_, expert_up_ + static_cast<std::size_t>(u) * local_ff,
              local_ff, latent) == 0) {
        throw std::runtime_error("mtp expert gate/up failed");
      }
    }
    CheckKernel(hy4_swiglu_clamp(expert_gate_, expert_up_, expert_mid_,
                                 used * local_ff,
                                 clamp > 1e-6F
                                     ? clamp
                                     : std::numeric_limits<float>::infinity()),
                "mtp expert swiglu");
    for (std::uint32_t u = 0; u < used; ++u) {
      const std::int32_t e = sel[u];
      if (hy4_dense_matvec_coalesced(
              down_base + static_cast<std::size_t>(e) * down_stride, type,
              expert_mid_ + static_cast<std::size_t>(u) * local_ff,
              expert_down_ + static_cast<std::size_t>(u) * latent, latent,
              local_ff) == 0) {
        throw std::runtime_error("mtp expert down failed");
      }
    }
    CheckKernel(hy4_moe_weighted_sum(expert_down_, router_weights_,
                                     moe_latent_, 1, used, latent),
                "mtp expert weighted sum");
    AllReduce(moe_latent_, latent, kArLatentRow);
    DenseMatvec(l.gate_shexp, norm_, shared_gate_, config_.expert_ff, hidden);
    DenseMatvec(l.up_shexp, norm_, shared_up_, config_.expert_ff, hidden);
    CheckKernel(hy4_swiglu_clamp(shared_gate_, shared_up_, shared_mid_,
                                 config_.expert_ff,
                                 std::numeric_limits<float>::infinity()),
                "mtp shared swiglu");
    DenseMatvec(l.down_shexp, shared_mid_, shared_out_, hidden,
                config_.expert_ff);
    DenseMatvec(l.routed_up, moe_latent_, ffn_out_, hidden, latent);
    CheckKernel(hy4_add_rows(ffn_out_, shared_out_, hidden), "mtp shared add");
  }

void* Hy4Engine::Impl::EnsureSp2Buf(void** buffer, std::size_t* capacity, std::size_t bytes) {
    if (bytes > *capacity) {
      if (*buffer != nullptr) {
        Check(hipFree(*buffer), "free sp2 scratch");
      }
      Check(hipMalloc(buffer, bytes), "alloc sp2 scratch");
      Check(hipMemset(*buffer, 0, bytes), "zero sp2 scratch");
      *capacity = bytes;
    }
    return *buffer;
  }

bool Hy4Engine::Impl::DemandMapped() {
    if (!demand_mapped_decided_) {
      demand_mapped_ = std::getenv("HY4_NO_DEMAND_STATE") == nullptr &&
                       gufo::mem::DemandMapped();
      demand_mapped_decided_ = true;
    }
    return demand_mapped_;
  }

void Hy4Engine::Impl::ArmFocus() {
    std::vector<std::uint32_t> words(static_cast<std::size_t>(kFocusLayers) *
                                     kNanProbes * 3);
    for (std::size_t slot = 0; slot < words.size(); slot += 3) {
      // A probe's words: flag, how many values were non-finite, the first.
      words[slot + 1] = 0u;
      words[slot + 2] = 0xffffffffu;
    }
    Check(hipMemcpy(focus_, words.data(), words.size() * sizeof(words[0]),
                    hipMemcpyHostToDevice),
          "nan focus arm");
  }

bool Hy4Engine::Impl::NoStep6() {
    if (const char* v = std::getenv("HY4_NO_STEP6")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step6");
  }

bool Hy4Engine::Impl::NoStep6Policy() {
    if (const char* v = std::getenv("HY4_NO_STEP6_POLICY")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step6-policy");
  }

bool Hy4Engine::Impl::NoStep7() {
    if (const char* v = std::getenv("HY4_NO_STEP7")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step7");
  }

bool Hy4Engine::Impl::NoStep7Pipe() {
    if (const char* v = std::getenv("HY4_NO_STEP7_PIPE")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step7-pipe");
  }

bool Hy4Engine::Impl::NoStep7Moe() {
    if (const char* v = std::getenv("HY4_NO_STEP7_MOE")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step7-moe");
  }

bool Hy4Engine::Impl::NoStep7Proj() {
    if (const char* v = std::getenv("HY4_NO_STEP7_PROJ")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step7-proj");
  }

bool Hy4Engine::Impl::NoStep9() {
    if (const char* v = std::getenv("HY4_NO_STEP9")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step9");
  }

bool Hy4Engine::Impl::NoStep9Hc() {
    if (const char* v = std::getenv("HY4_NO_STEP9_HC")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step9-hc");
  }

bool Hy4Engine::Impl::NoStep9Swiglu() {
    if (const char* v = std::getenv("HY4_NO_STEP9_SWIGLU")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step9-swiglu");
  }

bool Hy4Engine::Impl::NoStep9Idx() {
    if (const char* v = std::getenv("HY4_NO_STEP9_IDX")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step9-idx");
  }

bool Hy4Engine::Impl::NoStep9Dfly() {
    if (const char* v = std::getenv("HY4_NO_STEP9_DFLY")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step9-dfly");
  }

bool Hy4Engine::Impl::NoStep10() {
    if (const char* v = std::getenv("HY4_NO_STEP10")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step10");
  }

bool Hy4Engine::Impl::NoStep10Prep() {
    return Hy4FileExists("/tmp/hy4-no-step10-prep");
  }

bool Hy4Engine::Impl::NoStep10Moe() {
    return Hy4FileExists("/tmp/hy4-no-step10-moe");
  }

bool Hy4Engine::Impl::NoStep10MoeF16() {
    return Hy4FileExists("/tmp/hy4-no-step10-moe-f16");
  }

bool Hy4Engine::Impl::NoStep10Wvb() {
    return Hy4FileExists("/tmp/hy4-no-step10-wvb");
  }

bool Hy4Engine::Impl::NoStep12() {
    if (const char* v = std::getenv("HY4_NO_STEP12")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step12");
  }

bool Hy4Engine::Impl::NoStep13() {
    if (const char* v = std::getenv("HY4_NO_STEP13")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step13");
  }

bool Hy4Engine::Impl::NoStep13Moe() {
    if (const char* v = std::getenv("HY4_NO_STEP13_MOE")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step13-moe");
  }

bool Hy4Engine::Impl::NoStep13Dfly() {
    if (const char* v = std::getenv("HY4_NO_STEP13_DFLY")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step13-dfly");
  }

bool Hy4Engine::Impl::NoStep13Ar() {
    if (const char* v = std::getenv("HY4_NO_STEP13_AR")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step13-ar");
  }

bool Hy4Engine::Impl::NoStep14() {
    if (const char* v = std::getenv("HY4_NO_STEP14")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step14");
  }

bool Hy4Engine::Impl::NoStep14Head() {
    if (const char* v = std::getenv("HY4_NO_STEP14_HEAD")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step14-head");
  }

bool Hy4Engine::Impl::NoStep14Proj() {
    if (const char* v = std::getenv("HY4_NO_STEP14_PROJ")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step14-proj");
  }

bool Hy4Engine::Impl::NoStep14Eng() {
    if (const char* v = std::getenv("HY4_NO_STEP14_ENG")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step14-eng");
  }

bool Hy4Engine::Impl::NoStep15() {
    if (const char* v = std::getenv("HY4_NO_STEP15")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step15");
  }

bool Hy4Engine::Impl::NoStep15Dfly() {
    if (const char* v = std::getenv("HY4_NO_STEP15_DFLY")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step15-dfly");
  }

bool Hy4Engine::Impl::NoStep15Mixed() {
    if (const char* v = std::getenv("HY4_NO_STEP15_MIXED")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step15-mixed");
  }

bool Hy4Engine::Impl::NoStep15Pld() {
    if (const char* v = std::getenv("HY4_NO_STEP15_PLD")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step15-pld");
  }

bool Hy4Engine::Impl::NoStep16() {
    if (const char* v = std::getenv("HY4_NO_STEP16")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step16");
  }

bool Hy4Engine::Impl::NoStep16KvMulti() {
    if (const char* v = std::getenv("HY4_NO_STEP16_KVMULTI")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step16-kvmulti");
  }

bool Hy4Engine::Impl::NoStep16HeadsF16() {
    if (const char* v = std::getenv("HY4_NO_STEP16_HEADS_F16")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step16-heads-f16");
  }

bool Hy4Engine::Impl::NoStep18() {
    if (const char* v = std::getenv("HY4_NO_STEP18")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step18");
  }

bool Hy4Engine::Impl::Step18TreeEnabled() {
    if (NoStep18()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP18_TREE")) {
      if (std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step18-tree");
  }

bool Hy4Engine::Impl::NoStep20() {
    if (const char* v = std::getenv("HY4_NO_STEP20")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step20");
  }

bool Hy4Engine::Impl::Step20GrammarEnabled() {
    if (NoStep20()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP20_GRAMMAR")) {
      if (std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step20-grammar");
  }

bool Hy4Engine::Impl::NoStep21() {
    if (const char* v = std::getenv("HY4_NO_STEP21")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step21");
  }

bool Hy4Engine::Impl::Step21FastLoadEnabled() {
    if (NoStep21()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP21_FASTLOAD")) {
      if (std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step21-fastload");
  }

bool Hy4Engine::Impl::Step21VisionSp2Enabled() {
    if (NoStep21()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP21_VISSP2")) {
      if (std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step21-vissp2");
  }

bool Hy4Engine::Impl::Step21AdaptKEnabled() {
    if (NoStep21()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP21_ADAPTK")) {
      if (std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step21-adaptk");
  }

bool Hy4Engine::Impl::NoStep22() {
    if (const char* v = std::getenv("HY4_NO_STEP22")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step22");
  }

bool Hy4Engine::Impl::Step22Sp2MidEnabled() {
    if (NoStep22()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP22_SP2MID")) {
      if (std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step22-sp2mid");
  }

bool Hy4Engine::Impl::Step22FastLoadEnabled() {
    if (NoStep22()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP22_FASTLOAD")) {
      if (std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step22-fastload");
  }

std::optional<std::uint32_t> Hy4Engine::Impl::Step22Sp2MinTokensOverride() {
    if (!Step22Sp2MidEnabled()) return std::nullopt;
    std::optional<std::uint32_t> override_value;
    if (std::FILE* f = std::fopen("/tmp/hy4-sp2-min-t", "r")) {
      unsigned value = 0u;
      if (std::fscanf(f, "%u", &value) == 1 && value >= 64u) {
        override_value = value;
      }
      std::fclose(f);
    }
    if (const char* v = std::getenv("HY4_SP2_MIN_T")) {
      unsigned value = 0u;
      if (std::sscanf(v, "%u", &value) == 1 && value >= 64u) {
        override_value = value;
      }
    }
    return override_value;
  }

std::uint32_t Hy4Engine::Impl::Step22Sp2MinTokens() {
    if (!Step22Sp2MidEnabled()) return 1024u;
    std::uint32_t min_t = Step44ShortSp2Enabled() ? 160u : 256u;
    if (const auto override_value = Step22Sp2MinTokensOverride()) {
      min_t = *override_value;
    }
    return min_t;
  }

bool Hy4Engine::Impl::NoStep23() {
    if (const char* v = std::getenv("HY4_NO_STEP23")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step23");
  }

bool Hy4Engine::Impl::Step23PreadEnabled() {
    if (NoStep23()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP23_PREAD")) {
      if (std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step23-pread");
  }

bool Hy4Engine::Impl::NoStep24() {
    if (const char* v = std::getenv("HY4_NO_STEP24")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step24");
  }

bool Hy4Engine::Impl::Step24MultiImgDpEnabled() {
    if (NoStep24()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP24_IMGDP")) {
      if (std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step24-imgdp");
  }

bool Hy4Engine::Impl::NoStep25() {
    if (const char* v = std::getenv("HY4_NO_STEP25")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step25");
  }

bool Hy4Engine::Impl::Step25TpVitEnabled() {
    if (NoStep25()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP25_TPVIT")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step25-tpvit");
  }

bool Hy4Engine::Impl::NoStep26() {
    if (const char* v = std::getenv("HY4_NO_STEP26")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step26");
  }

bool Hy4Engine::Impl::Step26PldEnabled() {
    if (NoStep26()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP26_PLD")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step26-pld");
  }

bool Hy4Engine::Impl::Step26CorpusEnabled() {
    if (!Step26PldEnabled()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP26_CORPUS")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
    }
    if (Hy4FileExists("/tmp/hy4-no-step26-corpus")) return false;
    if (Step42CrossCorpusDefaultOff()) {
      return Hy4EnvTruthy("HY4_STEP26_CORPUS") ||
             Hy4FileExists("/tmp/hy4-step26-corpus");
    }
    return true;
  }

bool Hy4Engine::Impl::Step26WideTreeEnabled() {
    if (NoStep26()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP26_WIDETREE")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step26-widetree");
  }

bool Hy4Engine::Impl::Step26BatchPldEnabled() {
    if (!Step26PldEnabled()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP26_BATCH_PLD")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step26-batch-pld");
  }

bool Hy4Engine::Impl::NoStep27() {
    if (const char* v = std::getenv("HY4_NO_STEP27")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step27");
  }

bool Hy4Engine::Impl::Step27BatchHalfEnabled() {
    if (NoStep27()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP27_BATCH_HALF")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step27-batch-half");
  }

bool Hy4Engine::Impl::Step27Verify96Enabled() {
    if (NoStep27()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP27_VERIFY96")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step27-verify96");
  }

bool Hy4Engine::Impl::Step27MixedFinalEnabled() {
    if (NoStep27()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP27_MIXED_FINAL")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step27-mixed-final");
  }

bool Hy4Engine::Impl::Step27BatchPrefillEnabled() {
    if (NoStep27()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP27_BATCH_PREFILL")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step27-batch-prefill");
  }

bool Hy4Engine::Impl::NoStep28() {
    if (const char* v = std::getenv("HY4_NO_STEP28")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step28");
  }

bool Hy4Engine::Impl::Step28BatchSp2Enabled() {
    if (NoStep28()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP28_BATCH_SP2")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step28-batch-sp2");
  }

bool Hy4Engine::Impl::NoStep29() {
    if (const char* v = std::getenv("HY4_NO_STEP29")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step29");
  }

bool Hy4Engine::Impl::Step29SwaTrimEnabled() {
    if (NoStep29()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP29_SWA_TRIM")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step29-swa-trim");
  }

bool Hy4Engine::Impl::Step29FusedTreeEnabled() {
    if (NoStep29()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP29_FUSED_TREE")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step29-fused-tree");
  }

bool Hy4Engine::Impl::Step28ElasticChunkEnabled() {
    if (NoStep28()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP28_ELASTIC_CHUNK")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step28-elastic-chunk");
  }

bool Hy4Engine::Impl::NoStep30() {
    if (const char* v = std::getenv("HY4_NO_STEP30")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step30");
  }

bool Hy4Engine::Impl::Step30ArF16GapEnabled() {
    if (NoStep30()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP30_AR_F16")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step30-ar-f16");
  }

bool Hy4Engine::Impl::Step30DflyQ4KOptIn() {
    if (NoStep30()) return false;
    if (const char* v = std::getenv("HY4_DFLY_Q4K")) {
      return v[0] != '\0' && std::strcmp(v, "0") != 0;
    }
    return false;
  }

bool Hy4Engine::Impl::Step30DflyQ4KEnabled() {
    if (!Step30DflyQ4KOptIn()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP30_DFLY_Q4K")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step30-dfly-q4k");
  }

bool Hy4Engine::Impl::Step30SampledTreeEnabled() {
    if (NoStep30()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP30_SAMPLED_TREE")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step30-sampled-tree");
  }

bool Hy4Engine::Impl::NoStep31() {
    if (const char* v = std::getenv("HY4_NO_STEP31")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step31");
  }

bool Hy4Engine::Impl::Step31OptIn(const char* env_name, const char* path) {
    if (NoStep31()) return false;
    if (const char* v = std::getenv(env_name)) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists(path);
  }

bool Hy4Engine::Impl::Step31MoeWideEnabled() {
    return Step31OptIn("HY4_STEP31_MOE", "/tmp/hy4-step31-moe");
  }

bool Hy4Engine::Impl::Step31HeadsF16MidEnabled() {
    if (NoStep31()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP31_HEADS_F16")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step31-heads-f16");
  }

bool Hy4Engine::Impl::Step31HcMidEnabled() {
    if (NoStep31()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP31_HC")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step31-hc");
  }

bool Hy4Engine::Impl::Step31IdxMidEnabled() {
    if (NoStep31()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP31_IDX")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step31-idx");
  }

bool Hy4Engine::Impl::Step31SwigluMidEnabled() {
    return Step31OptIn("HY4_STEP31_SWIGLU", "/tmp/hy4-step31-swiglu");
  }

bool Hy4Engine::Impl::Step31DflyCorrEnabled() {
    return Step31OptIn("HY4_STEP31_DFLY_CORR", "/tmp/hy4-step31-dfly-corr");
  }

bool Hy4Engine::Impl::NoStep38() {
    return Hy4EnvTruthy("HY4_NO_STEP38") ||
           Hy4FileExists("/tmp/hy4-no-step38");
  }

bool Hy4Engine::Impl::Step38BatchDflyGraphEnabled() {
    return !NoStep38() && Step36DflyGraphEnabled() &&
           !Hy4EnvTruthy("HY4_NO_STEP38_BATCH_GRAPH") &&
           !Hy4FileExists("/tmp/hy4-no-step38-batch-graph");
  }

bool Hy4Engine::Impl::Step38Dfly21LcQ8Enabled() {
    if (const char* v = std::getenv("HY4_DFLY21_LC_Q8")) {
      if (v[0] != '\0') {
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 &&
               std::strcmp(v, "off") != 0 && std::strcmp(v, "no") != 0;
      }
    }
    if (Hy4FileExists("/tmp/hy4-dfly21-lc-q8")) return true;
    return !NoStep38() && !Hy4EnvTruthy("HY4_NO_STEP38_LC_Q8") &&
           !Hy4FileExists("/tmp/hy4-no-step38-lc-q8");
  }

bool Hy4Engine::Impl::NoStep42() {
    return Hy4EnvTruthy("HY4_NO_STEP42") ||
           Hy4FileExists("/tmp/hy4-no-step42");
  }

bool Hy4Engine::Impl::Step42SlotIsolationEnabled() {
    return !NoStep42() && !Hy4EnvTruthy("HY4_NO_STEP42_SLOT_ISOLATION") &&
           !Hy4FileExists("/tmp/hy4-no-step42-slot-isolation");
  }

bool Hy4Engine::Impl::Step42VerifyFp32ArEnabled() {
    return !NoStep42() && !Hy4EnvTruthy("HY4_NO_STEP42_VERIFY_PREC") &&
           !Hy4FileExists("/tmp/hy4-no-step42-verify-prec") &&
           !Hy4EnvTruthy("HY4_NO_STEP42_VERIFY_AR") &&
           !Hy4FileExists("/tmp/hy4-no-step42-verify-ar");
  }

bool Hy4Engine::Impl::Step42DualBranchPldEnabled() {
    return !NoStep42() && !Hy4EnvTruthy("HY4_NO_STEP42_DUAL_PLD") &&
           !Hy4FileExists("/tmp/hy4-no-step42-dual-pld");
  }

bool Hy4Engine::Impl::Step42GreedyTreeEnabled() {
    return !NoStep42() && !Hy4EnvTruthy("HY4_NO_STEP42_GREEDY_TREE") &&
           !Hy4FileExists("/tmp/hy4-no-step42-greedy-tree");
  }

bool Hy4Engine::Impl::Step42CrossCorpusDefaultOff() {
    return !NoStep42() &&
           !Hy4EnvTruthy("HY4_NO_STEP42_CORPUS_ISOLATION") &&
           !Hy4FileExists("/tmp/hy4-no-step42-corpus-isolation");
  }

bool Hy4Engine::Impl::Step43Enabled() {
    return !Hy4EnvTruthy("HY4_NO_STEP43") &&
           !Hy4FileExists("/tmp/hy4-no-step43");
  }

bool Hy4Engine::Impl::Step43BytePldEnabled() {
    return Step43Enabled() && !Hy4EnvTruthy("HY4_NO_STEP43_BYTE_PLD") &&
           !Hy4FileExists("/tmp/hy4-no-step43-byte-pld");
  }

bool Hy4Engine::Impl::Step43BytePldCollectiveEnvEnabled() {
    return !Hy4EnvTruthy("HY4_NO_STEP43") &&
           !Hy4EnvTruthy("HY4_NO_STEP43_BYTE_PLD");
  }

bool Hy4Engine::Impl::Step43DflyEnabled() {
    return Step43Enabled() && !Hy4EnvTruthy("HY4_NO_STEP43_DFLY") &&
           !Hy4FileExists("/tmp/hy4-no-step43-dfly") &&
           (Hy4EnvTruthy("HY4_STEP43_DFLY") ||
            Hy4FileExists("/tmp/hy4-step43-dfly"));
  }

bool Hy4Engine::Impl::Step43HostArEnabled() {
    return Step43Enabled() && !Hy4EnvTruthy("HY4_NO_STEP43_RDMA") &&
           !Hy4EnvTruthy("HY4_NO_STEP43_HOST_AR") &&
           !Hy4FileExists("/tmp/hy4-no-step43-rdma") &&
           !Hy4FileExists("/tmp/hy4-no-step43-host-ar") &&
           (Hy4EnvTruthy("HY4_STEP43_HOST_AR") ||
            Hy4FileExists("/tmp/hy4-step43-host-ar"));
  }

bool Hy4Engine::Impl::Step43HostArSlotsEnabled() {
    return Step43HostArEnabled() &&
           (Hy4EnvTruthy("HY4_STEP43_HOST_AR_SLOTS") ||
            Hy4FileExists("/tmp/hy4-step43-host-ar-slots"));
  }

bool Hy4Engine::Impl::Step44Enabled() {
    return !Hy4EnvTruthy("HY4_NO_STEP44") &&
           !Hy4FileExists("/tmp/hy4-no-step44");
  }

bool Hy4Engine::Impl::Step44BorrowRowsEnabled() {
    return Step44Enabled() && !Hy4EnvTruthy("HY4_NO_STEP44_BORROW_ROWS") &&
           !Hy4FileExists("/tmp/hy4-no-step44-borrow-rows");
  }

bool Hy4Engine::Impl::Step44ShortSp2Enabled() {
    return Step44Enabled() && !Hy4EnvTruthy("HY4_NO_STEP44_SHORT_SP2") &&
           !Hy4FileExists("/tmp/hy4-no-step44-short-sp2");
  }

bool Hy4Engine::Impl::Step44BytePldColdGuardEnabled() {
    return Step44Enabled() &&
           !Hy4EnvTruthy("HY4_NO_STEP44_BYTE_PLD_GUARD") &&
           !Hy4FileExists("/tmp/hy4-no-step44-byte-pld-guard");
  }

bool Hy4Engine::Impl::Step44AsciiEqualsIgnoreCase(const char* value,
                                          const char* literal) {
    if (value == nullptr || literal == nullptr) return false;
    for (; *value != '\0' && *literal != '\0'; ++value, ++literal) {
      char a = *value;
      char b = *literal;
      if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
      if (b >= 'A' && b <= 'Z') b = static_cast<char>(b - 'A' + 'a');
      if (a != b) return false;
    }
    return *value == '\0' && *literal == '\0';
  }

bool Hy4Engine::Impl::Step44AutoKvQ8Enabled(std::uint32_t context) {
    if (NoStep26() || Hy4EnvTruthy("HY4_NO_STEP26_KVQ8") ||
        Hy4FileExists("/tmp/hy4-no-step26-kvq8") || !Step44Enabled() ||
        Hy4EnvTruthy("HY4_NO_STEP44_KVQ8") ||
        Hy4FileExists("/tmp/hy4-no-step44-kvq8")) {
      return false;
    }
    if (const char* v = std::getenv("HY4_KV_Q8")) {
      if (v[0] != '\0' && std::strcmp(v, "0") == 0) return false;
    }
    bool auto_on = Hy4EnvTruthy("HY4_STEP44_AUTO_KVQ8");
    if (const char* v = std::getenv("HY4_KV_Q8")) {
      if (v[0] != '\0' && Step44AsciiEqualsIgnoreCase(v, "auto")) {
        auto_on = true;
      }
    }
    if (!auto_on) return false;
    std::uint32_t min_ctx = 1048576u;
    if (const char* v = std::getenv("HY4_KV_Q8_AUTO_MIN_CTX")) {
      char* end = nullptr;
      const unsigned long parsed = std::strtoul(v, &end, 10);
      if (end != v && parsed > 0ul && parsed <= 0xFFFFFFFFul) {
        min_ctx = static_cast<std::uint32_t>(parsed);
      }
    }
    return context >= min_ctx;
  }

bool Hy4Engine::Impl::NoStep39() {
    return Hy4EnvTruthy("HY4_NO_STEP39") ||
           Hy4FileExists("/tmp/hy4-no-step39");
  }

std::uint32_t Hy4Engine::Impl::EnvInitialStep39LocalDflyMode() {
    if (Hy4EnvTruthy("HY4_NO_STEP39") ||
        Hy4EnvTruthy("HY4_NO_STEP39_LOCAL_DFLY")) {
      return 0u;
    }
    if (Hy4EnvTruthy("HY4_STEP39_LOCAL_SLOTS_ONLY")) return 1u;
    if (Hy4EnvTruthy("HY4_STEP39_LOCAL_DFLY")) return 2u;
    return 0u;
  }

std::uint32_t Hy4Engine::Impl::QueryRank0DesiredLocalDflyMode() {
    if (NoStep39() || Hy4EnvTruthy("HY4_NO_STEP39_LOCAL_DFLY") ||
        Hy4FileExists("/tmp/hy4-no-step39-local-dfly")) {
      return 0u;
    }
    if (Hy4EnvTruthy("HY4_STEP39_LOCAL_SLOTS_ONLY") ||
        Hy4FileExists("/tmp/hy4-step39-local-slots-only")) {
      return 1u;
    }
    if (Hy4EnvTruthy("HY4_STEP39_LOCAL_DFLY") ||
        Hy4FileExists("/tmp/hy4-step39-local-dfly")) {
      return 2u;
    }
    return 0u;
  }

bool Hy4Engine::Impl::Step39MoeTreePruneEnabled() {
    if (NoStep39() || Hy4EnvTruthy("HY4_NO_STEP39_MOE_PRUNE") ||
        Hy4FileExists("/tmp/hy4-no-step39-moe-prune")) {
      return false;
    }
    return Hy4EnvTruthy("HY4_STEP39_MOE_PRUNE") ||
           Hy4FileExists("/tmp/hy4-step39-moe-prune");
  }

bool Hy4Engine::Impl::Step39SamEnabled() {
    return !NoStep39() && !Hy4EnvTruthy("HY4_NO_STEP39_SAM") &&
           !Hy4FileExists("/tmp/hy4-no-step39-sam");
  }

bool Hy4Engine::Impl::Step39SamEagerEnabled() {
    return Step39SamEnabled() &&
           (Hy4EnvTruthy("HY4_STEP39_SAM_EAGER") ||
            Hy4FileExists("/tmp/hy4-step39-sam-eager"));
  }

bool Hy4Engine::Impl::Step39SamGraftEnabled() {
    if (!Step39SamEnabled() || Hy4EnvTruthy("HY4_NO_STEP39_SAM_GRAFT") ||
        Hy4FileExists("/tmp/hy4-no-step39-sam-graft")) {
      return false;
    }
    return Hy4EnvTruthy("HY4_STEP39_SAM_GRAFT") ||
           Hy4FileExists("/tmp/hy4-step39-sam-graft");
  }

bool Hy4Engine::Impl::EnvFlag(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
  }

bool Hy4Engine::Impl::NoStep33() {
    if (const char* v = std::getenv("HY4_NO_STEP33")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step33");
  }

bool Hy4Engine::Impl::Step33MixedSampleEnabled() {
    if (NoStep33()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP33_MIXED_SAMPLE")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step33-mixed-sample");
  }

bool Hy4Engine::Impl::Step33MixedInPassEnabled() {
    if (NoStep33()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP33_MIXED_INPASS")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step33-mixed-inpass");
  }

bool Hy4Engine::Impl::Step33MoePrep128Enabled() {
    if (NoStep33()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP33_MOE_PREP_128")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
    }
    return !Hy4FileExists("/tmp/hy4-no-step33-moe-prep-128");
  }

bool Hy4Engine::Impl::Step33MoeSmall96Enabled() {
    if (NoStep33()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP33_MOE_SMALL_96")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
    }
    if (Hy4FileExists("/tmp/hy4-no-step33-moe-small-96")) return false;
    if (const char* v = std::getenv("HY4_STEP33_MOE_SMALL_96")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-step33-moe-small-96");
  }

bool Hy4Engine::Impl::Step33BatchSampledTreeEnabled() {
    if (NoStep33()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP33_BATCH_SAMPLED_TREE")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
    }
    if (Hy4FileExists("/tmp/hy4-no-step33-batch-sampled-tree")) return false;
    if (const char* v = std::getenv("HY4_STEP33_BATCH_SAMPLED_TREE")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-step33-batch-sampled-tree");
  }

bool Hy4Engine::Impl::Hy4EnvTruthy(const char* name) {
    if (const char* v = std::getenv(name)) {
      return v[0] != '\0' && std::strcmp(v, "0") != 0;
    }
    return false;
  }

bool Hy4Engine::Impl::NoStep34() {
    if (Hy4EnvTruthy("HY4_NO_STEP34")) return true;
    return Hy4FileExists("/tmp/hy4-no-step34");
  }

bool Hy4Engine::Impl::NoStep34EnvOnly() { return Hy4EnvTruthy("HY4_NO_STEP34"); }

bool Hy4Engine::Impl::Step34PostVisionSpecEnabled() {
    if (NoStep34()) return false;
    if (Hy4EnvTruthy("HY4_NO_STEP34_VISION_SPEC")) return false;
    return !Hy4FileExists("/tmp/hy4-no-step34-vision-spec");
  }

bool Hy4Engine::Impl::Step34TpHeadEnvEnabled() {
    return !NoStep34EnvOnly() && !Hy4EnvTruthy("HY4_NO_STEP34_TP_HEAD");
  }

bool Hy4Engine::Impl::Step34HeadStitchEnvEnabled() {
    return !NoStep34EnvOnly() && !Hy4EnvTruthy("HY4_NO_STEP34_HEAD_STITCH");
  }

bool Hy4Engine::Impl::NoStep36() {
    return Hy4EnvTruthy("HY4_NO_STEP36") ||
           Hy4FileExists("/tmp/hy4-no-step36");
  }

bool Hy4Engine::Impl::Step36DflyGraphEnabled() {
    return !NoStep36() && !Hy4EnvTruthy("HY4_NO_STEP36_DFLY_GRAPH") &&
           !Hy4FileExists("/tmp/hy4-no-step36-dfly-graph") &&
           (Hy4EnvTruthy("HY4_STEP36_DFLY_GRAPH") ||
            Hy4FileExists("/tmp/hy4-step36-dfly-graph"));
  }

bool Hy4Engine::Impl::Step36PldPreBypassEnabled() {
    return !NoStep36() && !Hy4EnvTruthy("HY4_NO_STEP36_PLD_PREBYPASS") &&
           !Hy4FileExists("/tmp/hy4-no-step36-pld-prebypass");
  }

bool Hy4Engine::Impl::Step36PldSelfGateEnabled() {
    return !Hy4EnvTruthy("HY4_NO_STEP36_PLD_SELF_GATE") &&
           !Hy4FileExists("/tmp/hy4-no-step36-pld-self-gate");
  }

bool Hy4Engine::Impl::Step36PldPreBypassCollectiveEnvEnabled() {
    return !Hy4EnvTruthy("HY4_NO_STEP36") &&
           !Hy4EnvTruthy("HY4_NO_STEP36_PLD_PREBYPASS") &&
           !Hy4EnvTruthy("HY4_NO_STEP15") &&
           !Hy4EnvTruthy("HY4_NO_STEP15_PLD") &&
           !Hy4EnvTruthy("HY4_NO_STEP13") &&
           !Hy4EnvTruthy("HY4_NO_STEP13_DFLY");
  }

bool Hy4Engine::Impl::Step36PldSelfGateCollectiveEnvEnabled() {
    return !Hy4EnvTruthy("HY4_NO_STEP36") &&
           !Hy4EnvTruthy("HY4_NO_STEP36_PLD_SELF_GATE");
  }

bool Hy4Engine::Impl::Step26KvQ8Enabled() {
    if (NoStep26()) return false;
    if (const char* v = std::getenv("HY4_NO_STEP26_KVQ8")) {
      if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
    }
    if (Hy4FileExists("/tmp/hy4-no-step26-kvq8")) return false;
    if (Hy4EnvTruthy("HY4_NO_STEP44_KVQ8") ||
        Hy4FileExists("/tmp/hy4-no-step44-kvq8")) {
      return false;
    }
    if (const char* v = std::getenv("HY4_KV_Q8")) {
      if (v[0] != '\0') {
        if (std::strcmp(v, "0") == 0) return false;
        // "auto" is resolved by Step44AutoKvQ8Enabled(context) in Load().
        if (Step44AsciiEqualsIgnoreCase(v, "auto")) return false;
        return true;
      }
    }
    return Hy4FileExists("/tmp/hy4-kv-q8");
  }

std::uint32_t Hy4Engine::Impl::Step25TpVitMinPatches() {
    std::uint32_t min_patches = 8192u;
    if (std::FILE* f = std::fopen("/tmp/hy4-vit-tp-min-patches", "r")) {
      unsigned value = 0u;
      if (std::fscanf(f, "%u", &value) == 1 && value > 0u) {
        min_patches = value;
      }
      std::fclose(f);
    }
    if (const char* v = std::getenv("HY4_VIT_TP_MIN_PATCHES")) {
      unsigned value = 0u;
      if (std::sscanf(v, "%u", &value) == 1 && value > 0u) {
        min_patches = value;
      }
    }
    return min_patches;
  }

bool Hy4Engine::Impl::NoStep16Triple9() {
    if (const char* v = std::getenv("HY4_NO_STEP16_TRIPLE9")) {
      if (std::strcmp(v, "0") != 0) return true;
    }
    return Hy4FileExists("/tmp/hy4-no-step16-triple9");
  }

void Hy4Engine::Impl::RefreshStep5bToggles() {
    auto disabled = [](const char* env_name, const char* file_path) {
      if (const char* v = std::getenv(env_name)) {
        if (std::strcmp(v, "0") != 0) return true;
      }
      return Hy4FileExists(file_path);
    };
    const bool off = disabled("HY4_NO_STEP5B", "/tmp/hy4-no-step5b");
    step5b_idx_f16pool_ =
        !off && !disabled("HY4_NO_IDX_F16POOL", "/tmp/hy4-no-idx-f16pool");
    step5b_idx_prep_opt_ =
        !off && !disabled("HY4_NO_IDX_PREP_OPT", "/tmp/hy4-no-idx-prep-opt");
    step5b_f32_proj_fast_ =
        !off && !disabled("HY4_NO_F32_PROJ_FAST", "/tmp/hy4-no-f32-proj-fast");
  }

void Hy4Engine::Impl::SyncIndexerPoolF16(IndexerState& st, std::uint32_t target,
                          std::uint32_t width) {
    if (st.pool_f16 == nullptr || st.pool_norm == nullptr || width != 128u) {
      return;
    }
    if (st.pool_f16_synced > target) {
      st.pool_f16_synced = target;
      return;
    }
    if (st.pool_f16_synced < target) {
      CheckKernel(hy4_indexer_sync_pool_f16(st.pool, st.pool_f16, st.pool_norm,
                                            st.pool_f16_synced, target, width),
                  "indexer sync pool f16");
      st.pool_f16_synced = target;
    }
  }

void Hy4Engine::Impl::EnsureBatchMeta() {
    if (batch_meta_host_ != nullptr) return;
    const std::size_t bytes =
        static_cast<std::size_t>(run_layers_) * 2 * sizeof(BatchLayerMeta);
    Check(hipHostMalloc(&batch_meta_host_, bytes), "alloc batch meta host");
    Check(hipMalloc(&batch_meta_dev_, bytes), "alloc batch meta dev");
  }

void Hy4Engine::Impl::EnsureBatchKvTables() {
    if (batch_kv_host_ != nullptr) return;
    const std::size_t bytes = 2 * sizeof(BatchKvTables);
    Check(hipHostMalloc(&batch_kv_host_, bytes), "alloc batch kv host");
    Check(hipMalloc(&batch_kv_dev_, bytes), "alloc batch kv dev");
  }

Hy4Engine::Impl::BatchLayerMeta* Hy4Engine::Impl::UploadMlaBatchMeta(
      std::uint32_t il, std::span<const std::uint32_t> tok_state,
      std::span<const std::uint32_t> tok_pos, std::uint32_t* max_pos_out) {
    EnsureBatchMeta();
    const std::size_t meta_idx =
        static_cast<std::size_t>(batch_meta_slot_) * run_layers_ + il;
    BatchLayerMeta& hmeta = batch_meta_host_[meta_idx];
    BatchLayerMeta* dmeta = &batch_meta_dev_[meta_idx];
    std::uint32_t max_pos = 0;
    for (std::size_t s = 0; s < batch_states_.size(); ++s) {
      hmeta.kv_by_state[s] = batch_states_[s]->kv_cache[il];
    }
    const std::uint32_t n = static_cast<std::uint32_t>(tok_state.size());
    for (std::uint32_t t = 0; t < n; ++t) {
      hmeta.tok_state[t] = tok_state[t];
      hmeta.q_pos[t] = static_cast<std::int32_t>(tok_pos[t]);
      max_pos = std::max(max_pos, tok_pos[t]);
    }
    const std::size_t tail_off = offsetof(BatchLayerMeta, kv_by_state);
    Check(hipMemcpyAsync(reinterpret_cast<char*>(dmeta) + tail_off,
                         reinterpret_cast<const char*>(&hmeta) + tail_off,
                         sizeof(BatchLayerMeta) - tail_off,
                         hipMemcpyHostToDevice, nullptr),
          "batch mla meta upload");
    if (max_pos_out != nullptr) *max_pos_out = max_pos;
    return dmeta;
  }

;


Hy4Engine::Hy4Engine(
    std::string model_path, std::uint32_t rank, std::uint32_t world,
    std::uint32_t context, std::uint32_t layers, std::uint32_t pad_gib,
    std::shared_ptr<gufo::models::qwen38_flash_next::rocm::Communicator> comm,
    std::string vision_model_path, std::uint32_t vision_max_pixels)
    : impl_(std::make_unique<Impl>(std::move(model_path), rank, world, context,
                                   layers, pad_gib, std::move(comm),
                                   std::move(vision_model_path),
                                   vision_max_pixels)) {}

Hy4Engine::~Hy4Engine() = default;

void Hy4Engine::Load() { impl_->Load(); }

bool Hy4Engine::HasVision() const { return impl_->HasVision(); }

const Hy4VisionConfig& Hy4Engine::VisionConfig() const {
  return impl_->VisionConfig();
}

const std::string& Hy4Engine::VisionIdentity() const {
  return impl_->VisionIdentity();
}

void Hy4Engine::PrepareVisionForServing() { impl_->PrepareVisionForServing(); }

void Hy4Engine::ConfigureVision(State& state,
                                std::shared_ptr<const Hy4VisionPrompt> prompt) {
  impl_->ConfigureVision(state, std::move(prompt));
}

std::shared_ptr<Hy4Engine::State> Hy4Engine::NewState() {
  auto state = std::make_shared<State>();
  impl_->AllocateState(*state);
  return state;
}

void Hy4Engine::Reset(State& state) { impl_->Reset(state); }

void Hy4Engine::SetStateMutationHooks(
    State& state,
    std::function<void(std::size_t first_tok, std::size_t end_tok)>
        on_overwrite,
    std::function<void()> on_reset) {
  impl_->SetStateMutationHooks(state, std::move(on_overwrite),
                               std::move(on_reset));
}

std::span<const std::byte> Hy4Engine::BorrowKvRowsView(
    const State& state, std::uint32_t layer, std::size_t first,
    std::size_t end) const noexcept {
  return impl_->BorrowKvRowsView(state, layer, first, end);
}

std::span<const std::byte> Hy4Engine::BorrowIndexerPoolRowsView(
    const State& state, std::uint32_t layer, std::size_t first,
    std::size_t end) const noexcept {
  return impl_->BorrowIndexerPoolRowsView(state, layer, first, end);
}

void Hy4Engine::Prefill(State& state, std::span<const int> tokens,
                        bool want_logits) {
  impl_->Prefill(state, tokens, want_logits);
}

void Hy4Engine::PrefillChunk(State& state, std::span<const int> tokens,
                             bool want_logits) {
  impl_->Prefill(state, tokens, want_logits);
}

void Hy4Engine::PrefillChunkWithCheckpoints(
    State& state, std::span<const int> tokens,
    std::span<const std::uint32_t> capture_boundaries, bool want_logits) {
  impl_->Prefill(state, tokens, want_logits, capture_boundaries);
}

void Hy4Engine::SetCaptureBoundary(State& state, std::size_t index) {
  impl_->SetCaptureBoundary(state, index);
}

void Hy4Engine::ClearCaptureBoundary(State& state) noexcept {
  impl_->ClearCaptureBoundary(state);
}
void Hy4Engine::PrefillBatch(std::span<State*> states,
                             std::span<const int> tokens,
                             std::vector<std::int32_t>* argmax,
                             std::span<const std::uint32_t> positions) {
  impl_->PrefillBatch(states, tokens, argmax, positions);
}
void Hy4Engine::PrefillBatchRows(
    std::span<State*> states, std::span<const int> tokens,
    std::span<const std::uint32_t> state_indices,
    std::span<const std::uint32_t> positions,
    std::vector<std::int32_t>* argmax, bool need_full_logits,
    std::uint32_t argmax_first, bool rank0_only_logits,
    bool want_prefill_logits,
    std::span<const std::uint32_t> capture_boundaries) {
  impl_->PrefillBatchRows(states, tokens, state_indices, positions, argmax,
                          need_full_logits, argmax_first, rank0_only_logits,
                          want_prefill_logits, capture_boundaries);
}
void Hy4Engine::PrefillBatchMulti(
    std::span<State*> states, std::span<const int> tokens,
    std::span<const std::uint32_t> state_indices,
    std::span<const std::uint32_t> positions,
    std::span<const std::uint32_t> finish_state_indices,
    std::span<const std::uint32_t> finish_last_rows,
    std::vector<std::vector<float>>* out_logits) {
  impl_->PrefillBatchMulti(states, tokens, state_indices, positions,
                           finish_state_indices, finish_last_rows, out_logits);
}
void Hy4Engine::SaveBatchSpecRow(State& state, std::uint32_t row) {
  impl_->SaveBatchSpecRow(state, row);
}
std::size_t Hy4Engine::StateTokenCount(const State& state) const {
  return impl_->StateTokenCount(state);
}
bool Hy4Engine::HasSpecHidden(const State& state) const {
  return impl_->HasSpecHidden(state);
}
bool Hy4Engine::HasVisionPrompt(const State& state) const {
  return impl_->HasVisionPrompt(state);
}
void Hy4Engine::PrepareBatchSpecState(State& state, std::uint32_t rows) {
  impl_->PrepareBatchSpecState(state, rows);
}
void Hy4Engine::CommitBatchSpecState(State& state, std::size_t keep,
                                     std::uint32_t accepted,
                                     bool allow_corpus) {
  impl_->CommitBatchSpecState(state, keep, accepted, allow_corpus);
}
std::vector<int> Hy4Engine::DraftNext(State& state, int token,
                                      std::uint32_t count) {
  return impl_->DraftNext(state, token, count);
}
bool Hy4Engine::DraftBatchNext(std::span<State*> states,
                               std::span<const int> anchors,
                               std::span<const std::uint32_t> counts,
                               std::span<std::vector<int>> drafts,
                               float min_accept, bool* out_tp_synced) {
  return impl_->DflyDraftBatch(states, anchors, counts, drafts, min_accept,
                               out_tp_synced);
}
bool Hy4Engine::CanDflyBatchTree() const { return impl_->CanDflyBatchTree(); }
bool Hy4Engine::StateHasVisionRope(const State& state) const {
  return impl_->StateHasVisionRope(state);
}
bool Hy4Engine::DraftBatchTrees(std::span<State*> states,
                                std::span<const int> anchors,
                                std::span<const std::uint32_t> counts,
                                std::span<DraftTree> trees, float min_accept,
                                bool* out_tp_synced,
                                bool sampled_micro_tree) {
  std::span<std::vector<int>> empty_drafts;
  return impl_->DflyDraftBatch(states, anchors, counts, empty_drafts,
                               min_accept, out_tp_synced, &trees,
                               sampled_micro_tree);
}
void Hy4Engine::SyncBatchTrees(std::span<int> firsts,
                               std::span<DraftTree> trees) {
  impl_->SyncBatchTrees(firsts, trees);
}
void Hy4Engine::PrefillBatchTreeRows(std::span<State*> states,
                                     std::span<const DraftTree> trees,
                                     std::vector<std::int32_t>* argmax,
                                     bool need_full_logits,
                                     bool rank0_only_logits) {
  impl_->PrefillBatchTreeRows(states, trees, argmax, need_full_logits,
                              rank0_only_logits);
}
void Hy4Engine::CommitBatchTreeState(std::uint32_t sidx, State& state,
                                     const DraftTree& tree,
                                     std::span<const std::uint32_t> path_nodes,
                                     std::uint32_t row0, bool allow_corpus) {
  impl_->CommitBatchTreeState(sidx, state, tree, path_nodes, row0,
                              allow_corpus);
}
void Hy4Engine::CommitBatchTreeStates(
    std::span<const BatchTreeCommitItem> items) {
  impl_->CommitBatchTreeStates(items);
}
void Hy4Engine::SyncBatchTreeDecisions(
    std::span<BatchTreeDecision> decisions) {
  impl_->SyncBatchTreeDecisions(decisions);
}
void Hy4Engine::SyncBatchSpec(std::span<int> firsts,
                              std::span<std::vector<int>> drafts,
                              std::uint32_t max_drafts) {
  impl_->SyncBatchSpec(firsts, drafts, max_drafts);
}
void Hy4Engine::CopyBatchLogits(std::size_t tokens,
                                std::span<float> out) const {
  impl_->CopyBatchLogits(tokens, out);
}
void Hy4Engine::CopyBatchLogitsRange(std::size_t row_offset, std::size_t rows,
                                     std::span<float> out) const {
  impl_->CopyBatchLogitsRange(row_offset, rows, out);
}
bool Hy4Engine::PostImageTreeSafe(const State& state) const {
  return impl_->PostImageTreeSafe(state);
}
bool Hy4Engine::HasUnencodedImageInSpan(const State& state,
                                        std::size_t offset,
                                        std::size_t count) const {
  return impl_->HasUnencodedImageInSpan(state, offset, count);
}
std::optional<std::size_t> Hy4Engine::FirstUnencodedImageOffsetInSpan(
    const State& state, std::size_t offset, std::size_t count) const {
  return impl_->FirstUnencodedImageOffsetInSpan(state, offset, count);
}
void Hy4Engine::SetNextVerifyLogitRows(
    std::span<const std::uint32_t> row_indices) {
  impl_->SetNextVerifyLogitRows(row_indices);
}
void Hy4Engine::SyncBatchVerifyDecisions(
    std::span<BatchVerifyDecision> decisions) {
  impl_->SyncBatchVerifyDecisions(decisions);
}
std::uint32_t Hy4Engine::Rank() const { return impl_->rank_; }
std::uint32_t Hy4Engine::WorldSize() const {
  return impl_->comm_ ? impl_->comm_->world_size() : 1u;
}

std::vector<float> Hy4Engine::Evaluate(State& state, int token,
                                       bool want_logits) {
  return impl_->Evaluate(state, token, want_logits);
}

std::vector<float> Hy4Engine::LogitsHost() { return impl_->LogitsHost(); }

std::vector<float> Hy4Engine::LogitsHost(const State& state) {
  return impl_->LogitsHost(state);
}

void Hy4Engine::SetStateLogits(State& state, std::span<const float> values) {
  impl_->SetStateLogits(state, values);
}

void Hy4Engine::SetVocabPieces(
    std::span<const std::string> pieces,
    std::span<const std::uint8_t> valid_mask,
    std::function<std::vector<int>(std::string_view)> raw_encode) {
  impl_->SetVocabPieces(pieces, valid_mask, std::move(raw_encode));
}

void Hy4Engine::ClearVocabPieces() noexcept { impl_->ClearVocabPieces(); }

int Hy4Engine::MtpPredictNext(int token, std::uint32_t pos) {
  return impl_->MtpPredictNext(token, pos);
}

int Hy4Engine::MtpPredictFrom(const float* h_host, int token,
                              std::uint32_t pos) {
  return impl_->MtpPredictFrom(h_host, token, pos);
}

bool Hy4Engine::SyncRank0Flag(bool local_flag) {
  return impl_->SyncRank0Flag(local_flag);
}

int Hy4Engine::SyncRank0Int(int local_value) {
  return impl_->SyncRank0Int(local_value);
}

bool Hy4Engine::LookupBatchPld(State& state, int anchor, std::uint32_t max_out,
                               std::vector<int>* out_tokens,
                               std::uint32_t* out_match_len,
                               bool* out_unique) {
  return impl_->LookupBatchPld(state, anchor, max_out, out_tokens,
                               out_match_len, out_unique);
}

void Hy4Engine::NoteBatchPldOutcome(State& state, bool used_pld,
                                    std::uint32_t accepted) {
  impl_->NoteBatchPldOutcome(state, used_pld, accepted);
}

std::vector<int> Hy4Engine::SpeculativeDecode(
    State& state, int token, std::uint32_t drafts, std::uint32_t* accepted,
    const ConstraintPicker* picker, bool first_fresh, int* synced_first,
    const SampleVerifier* verifier, std::uint32_t pld_max_k,
    std::uint32_t* drafted) {
  std::uint32_t local_drafted = 0;
  return impl_->SpeculativeDecode(
      state, token, drafts, accepted,
      drafted != nullptr ? drafted : &local_drafted, picker, first_fresh,
      synced_first, verifier, pld_max_k);
}

std::vector<float> Hy4Engine::MtpLogitsHost() {
  return impl_->mtp_logits_;
}

std::uint64_t Hy4Engine::AllReduceCount() const { return impl_->ar_count_; }

std::uint32_t Hy4Engine::LastSpecCycleConsumed() const {
  return impl_->last_consumed_;
}

std::vector<float> Hy4Engine::LastHiddenHost() {
  std::vector<float> h(impl_->config_.hidden_size);
  Check(hipMemcpy(h.data(), impl_->final_norm_,
                  h.size() * sizeof(float), hipMemcpyDeviceToHost),
        "hidden host");
  return h;
}

const Config& Hy4Engine::config() const { return impl_->config(); }

const gufo::core::GgufReader* Hy4Engine::reader_for_tokenizer() const {
  return impl_->reader_for_tokenizer();
}

std::uint32_t Hy4Engine::Context() const { return impl_->Context(); }
std::uint32_t Hy4Engine::RunLayers() const { return impl_->RunLayers(); }

std::size_t Hy4Engine::WeightBytes() const { return impl_->WeightBytes(); }

std::size_t Hy4Engine::StateBytes() const { return impl_->StateBytes(); }

std::size_t Hy4Engine::FixedStateBytes() const {
  return impl_->FixedStateBytes();
}

std::size_t Hy4Engine::DemandStateBytes() const {
  return impl_->DemandStateBytes();
}

bool Hy4Engine::DemandMapped() const { return impl_->DemandMapped(); }

std::shared_ptr<gufo::mem::StateAccount> Hy4Engine::StateAccount(
    const State& state) const {
  return state.account;
}

std::uint32_t Hy4Engine::ChunkTokens() const { return impl_->chunk_tokens_; }

std::uint32_t Hy4Engine::ElasticChunkTokens() const {
  return impl_->ElasticChunkTokens();
}

void Hy4Engine::CaptureStatePiece(const State& state, std::size_t offset,
                                  std::span<std::byte> out) const {
  impl_->CaptureStatePiece(state, offset, out);
}

void Hy4Engine::LoadStatePiece(State& state, std::size_t offset,
                               std::span<const std::byte> in) {
  impl_->LoadStatePiece(state, offset, in);
}

void Hy4Engine::CommitRestore(State& state) { impl_->CommitRestore(state); }

bool Hy4Engine::BeginTpOperation(std::uint64_t index, std::string* error) {
  return !impl_->comm_ || impl_->comm_->BeginOperation(index, error);
}

bool Hy4Engine::EndTpOperation(std::uint64_t index, std::string* error) {
  return !impl_->comm_ || impl_->comm_->EndOperation(index, error);
}

bool Hy4Engine::Drain(std::string* error) {
  const auto start = std::chrono::steady_clock::now();
  const bool trace = std::getenv("HY4_DRAIN_DEBUG") != nullptr;
  if (trace) {
    const hipError_t q = hipStreamQuery(nullptr);
    std::fprintf(stderr, "[drain] query before=%s\n", hipGetErrorString(q));
  }
  const hipError_t sync_rc = hipStreamSynchronize(nullptr);
  const auto synced = std::chrono::steady_clock::now();
  if (trace) {
    const hipError_t q = hipStreamQuery(nullptr);
    std::fprintf(stderr, "[drain] sync=%.1f ms query after=%s\n",
                 std::chrono::duration<double, std::milli>(synced - start)
                     .count(),
                 hipGetErrorString(q));
  }
  if (sync_rc != hipSuccess) {
    if (error != nullptr) *error = "HIP stream drain failed";
    return false;
  }
  if (impl_->eval_start_ != nullptr && impl_->eval_end_ != nullptr &&
      std::getenv("HY4_DETAIL_TIMING") != nullptr) {
    float gpu_ms = 0.0F;
    (void)hipEventElapsedTime(&gpu_ms, impl_->eval_start_, impl_->eval_end_);
    std::fprintf(stderr, "[hy4] eval gpu %.1f ms\n", gpu_ms);
  }
  const bool ok = !impl_->comm_ || impl_->comm_->CheckQueued(error);
  if (std::getenv("HY4_DETAIL_TIMING") != nullptr) {
    const auto done = std::chrono::steady_clock::now();
    std::fprintf(stderr, "[hy4] drain sync %.1f check %.1f ms\n",
                 std::chrono::duration<double, std::milli>(synced - start)
                     .count(),
                 std::chrono::duration<double, std::milli>(done - synced)
                     .count());
  }
  return ok;
}

std::size_t Hy4Engine::LayerCount() const { return impl_->LayerCount(); }
bool Hy4Engine::LayerIsSwa(std::uint32_t layer) const {
  return impl_->LayerIsSwa(layer);
}
bool Hy4Engine::LayerHasIndexer(std::uint32_t layer) const {
  return impl_->LayerHasIndexer(layer);
}
std::size_t Hy4Engine::KvRowBytes() const { return impl_->KvRowBytes(); }
bool Hy4Engine::Q8KvEnabled() const { return impl_->Q8KvEnabled(); }
bool Hy4Engine::SwaCheckpointTrimEnabled() const noexcept {
  return impl_->SwaCheckpointTrimEnabled();
}
std::size_t Hy4Engine::KvRowBytes(std::uint32_t layer) const {
  return impl_->KvRowBytes(layer);
}
std::size_t Hy4Engine::KvRows(std::uint32_t layer) const {
  return impl_->KvRows(layer);
}
std::size_t Hy4Engine::IndexerRowBytes() const { return impl_->IndexerRowBytes(); }
std::size_t Hy4Engine::IndexerPoolRows() const { return impl_->IndexerPoolRows(); }
std::uint32_t Hy4Engine::SwaRows() const { return impl_->SwaRows(); }
std::uint32_t Hy4Engine::IndexerRingRows() const {
  return impl_->IndexerRingRowCount();
}
void Hy4Engine::CopyKvRowsOut(const State& state, std::uint32_t layer,
                              std::size_t first, std::size_t end,
                              std::span<std::byte> out,
                              gufo::hip::TransferStream* transfer) const {
  impl_->CopyKvRowsOut(state, layer, first, end, out, transfer);
}
void Hy4Engine::CopyKvRowsIn(State& state, std::uint32_t layer,
                             std::size_t first, std::size_t end,
                             std::span<const std::byte> in,
                             gufo::hip::TransferStream* transfer,
                             std::size_t valid_rows) {
  impl_->CopyKvRowsIn(state, layer, first, end, in, transfer, valid_rows);
}
void Hy4Engine::CopyIndexerRowsOut(const State& state, std::uint32_t layer,
                                   std::uint32_t which, std::size_t first,
                                   std::size_t end,
                                   std::span<std::byte> out,
                                   gufo::hip::TransferStream* transfer) const {
  impl_->CopyIndexerRowsOut(state, layer, which, first, end, out, transfer);
}
void Hy4Engine::CopyIndexerRowsIn(State& state, std::uint32_t layer,
                                  std::uint32_t which, std::size_t first,
                                  std::size_t end,
                                  std::span<const std::byte> in,
                                  gufo::hip::TransferStream* transfer,
                                  std::size_t valid_rows) {
  impl_->CopyIndexerRowsIn(state, layer, which, first, end, in, transfer,
                           valid_rows);
}
void Hy4Engine::CopyTokenRowsOut(const State& state, std::size_t first,
                                 std::size_t end,
                                 std::span<std::byte> out) const {
  impl_->CopyTokenRowsOut(state, first, end, out);
}
void Hy4Engine::CopyTokenRowsIn(State& state, std::size_t first,
                                std::size_t end,
                                std::span<const std::byte> in) {
  impl_->CopyTokenRowsIn(state, first, end, in);
}
void Hy4Engine::BeginRowRestore(State& state, std::size_t valid_rows) {
  impl_->BeginRowRestore(state, valid_rows);
}
void Hy4Engine::CommitRowRestore(State& state, std::size_t valid_rows) {
  impl_->CommitRowRestore(state, valid_rows);
}
void Hy4Engine::ReconcilePosition(State& state, std::size_t valid_rows) {
  impl_->ReconcilePosition(state, valid_rows);
}

std::size_t Hy4Engine::LogitsBytes() const { return impl_->LogitsBytes(); }
void Hy4Engine::CopyLogitsOut(std::span<std::byte> out) const {
  impl_->CopyLogitsOut(out);
}
void Hy4Engine::CopyLogitsIn(std::span<const std::byte> in) {
  impl_->CopyLogitsIn(in);
}
std::size_t Hy4Engine::PrivateStateBytes() const {
  return impl_->PrivateStateBytes();
}
void Hy4Engine::CopyPrivateOut(const State& state,
                               std::span<std::byte> out) const {
  impl_->CopyPrivateOut(state, out);
}
void Hy4Engine::CopyPrivateIn(State& state, std::span<const std::byte> in,
                              gufo::hip::TransferStream* transfer) {
  impl_->CopyPrivateIn(state, in, transfer);
}

}  // namespace gufo::models::hy4_flash
