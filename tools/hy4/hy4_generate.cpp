// Standalone Hy4-Flash TP2 runner used to bring the architecture up before it
// is wired into the serving extension. It loads only this rank's expert shard,
// keeps the Engram table on NVMe, and exchanges the two partial sums over TCP.

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
#include <fcntl.h>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "qfn_mmq.h"

#include "src/core/gguf_reader.hpp"
#include "src/families/qwen/text/tokenizer.hpp"
#include "src/models/hy4_flash/config.hpp"
#include "src/models/hy4_flash/distributed/tp_partition.hpp"
#include "src/models/hy4_flash/engram.hpp"
#include "src/models/hy4_flash/engram_nvme.hpp"
#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"
#include "src/models/hy4_flash/weights.hpp"

namespace hy4 = gufo::models::hy4_flash;
namespace tp = gufo::models::hy4_flash::distributed;
using gufo::core::GgmlType;

namespace {

void Check(hipError_t status, const char* what) {
  if (status != hipSuccess) {
    throw std::runtime_error(std::string(what) + ": " +
                             hipGetErrorString(status));
  }
}

void CheckKernel(int ok, const char* what) {
  if (ok == 0) {
    throw std::runtime_error(std::string("kernel failed: ") + what);
  }
}

std::uint32_t BlockSize(GgmlType type) {
  switch (type) {
    case GgmlType::kF32:
    case GgmlType::kF16:
    case GgmlType::kBF16:
    case GgmlType::kF8_E4M3:
      return 1;
    case GgmlType::kQ8_0:
      return 32;
    case GgmlType::kQ4_K:
    case GgmlType::kQ5_K:
    case GgmlType::kQ6_K:
    case GgmlType::kQ3_K:
    case GgmlType::kQ2_K:
      return 256;
    default:
      return 0;
  }
}

std::uint32_t BlockBytes(GgmlType type) {
  switch (type) {
    case GgmlType::kF32:
      return 4;
    case GgmlType::kF16:
    case GgmlType::kBF16:
      return 2;
    case GgmlType::kF8_E4M3:
      return 1;
    case GgmlType::kQ8_0:
      return 34;
    case GgmlType::kQ4_K:
      return 144;
    case GgmlType::kQ5_K:
      return 176;
    case GgmlType::kQ6_K:
      return 210;
    case GgmlType::kQ3_K:
      return 110;
    case GgmlType::kQ2_K:
      return 84;
    default:
      return 0;
  }
}

std::size_t RowBytes(GgmlType type, std::uint64_t elements) {
  const std::uint32_t block = BlockSize(type);
  const std::uint32_t bytes = BlockBytes(type);
  if (block == 0 || bytes == 0 || elements % block != 0) {
    throw std::runtime_error("unsupported quantized row");
  }
  return static_cast<std::size_t>(elements / block) * bytes;
}

std::uint32_t TypeCode(GgmlType type) {
  switch (type) {
    case GgmlType::kF32:
      return 0;
    case GgmlType::kF16:
      return 1;
    case GgmlType::kBF16:
      return 2;
    case GgmlType::kQ8_0:
      return 3;
    default:
      throw std::runtime_error("dense tensor is not a supported dense format");
  }
}

struct GpuBuffer {
  void* ptr{nullptr};
  std::size_t bytes{0};
  GpuBuffer() = default;
  explicit GpuBuffer(std::size_t n) : bytes(n) {
    Check(hipMalloc(&ptr, n == 0 ? 1 : n), "hipMalloc");
  }
  ~GpuBuffer() {
    if (ptr != nullptr) {
      (void)hipFree(ptr);
    }
  }
  GpuBuffer(const GpuBuffer&) = delete;
  GpuBuffer& operator=(const GpuBuffer&) = delete;
  template <typename T>
  T* as() const {
    return static_cast<T*>(ptr);
  }
};

struct DeviceTensor {
  void* data{nullptr};
  GgmlType type{GgmlType::kF32};
  std::uint32_t cols{0};
  std::uint32_t rows{0};
  std::uint32_t experts{1};
  [[nodiscard]] bool empty() const { return data == nullptr; }
  template <typename T>
  T* as() const { return static_cast<T*>(data); }
};

struct DeviceLayer {
  bool is_swa{false};
  bool dense_ffn{false};
  bool owns_indexer{false};
  std::uint32_t heads{0};
  int engram_index{-1};
  DeviceTensor attn_norm, attn_sinks, wq_a, q_a_norm, wq_b, wkv_a_mqa,
      kv_a_norm, wk_b, wv_b, wo, attn_gate, attn_post_norm;
  DeviceTensor ffn_norm, ffn_post_norm;
  DeviceTensor dense_gate, dense_up, dense_down;
  DeviceTensor router, router_bias, routed_down, routed_up;
  DeviceTensor gate_exps, up_exps, down_exps;
  DeviceTensor gate_shexp, up_shexp, down_shexp;
  DeviceTensor engram_kv, engram_kv_b, engram_gate, engram_lookup_norm,
      engram_pre_gamma, engram_hc_scale;
  DeviceTensor hc_attn_fn, hc_attn_base, hc_attn_scale, hc_ffn_fn,
      hc_ffn_base, hc_ffn_scale;
  DeviceTensor indexer_attn_k, indexer_k_norm, indexer_kpool_value,
      indexer_kpool_gate, indexer_kpool_ape, indexer_kpool_norm,
      indexer_attn_q_b, indexer_proj;
};

struct IndexerState {
  float* iv{nullptr};
  float* ig{nullptr};
  float* pool{nullptr};
  std::uint32_t pool_count{0};
};

struct Transport {
  int fd{-1};
  bool listener{false};
  std::uint32_t rank{0};
  std::uint32_t world{1};

  ~Transport() {
    if (fd >= 0) close(fd);
  }

  static void SendAll(int fd, const void* data, std::size_t bytes) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    while (bytes > 0) {
      const ssize_t n = send(fd, p, bytes, 0);
      if (n < 0) {
        if (errno == EINTR) continue;
        throw std::runtime_error(std::string("send: ") + std::strerror(errno));
      }
      p += n;
      bytes -= static_cast<std::size_t>(n);
    }
  }

  static void RecvAll(int fd, void* data, std::size_t bytes) {
    auto* p = static_cast<std::uint8_t*>(data);
    while (bytes > 0) {
      const ssize_t n = recv(fd, p, bytes, 0);
      if (n < 0) {
        if (errno == EINTR) continue;
        throw std::runtime_error(std::string("recv: ") + std::strerror(errno));
      }
      if (n == 0) throw std::runtime_error("peer closed the TP link");
      p += n;
      bytes -= static_cast<std::size_t>(n);
    }
  }

  static std::unique_ptr<Transport> Open(std::uint32_t rank,
                                         std::uint32_t world,
                                         const std::string& host,
                                         std::uint16_t port) {
    auto t = std::make_unique<Transport>();
    t->rank = rank;
    t->world = world;
    if (world == 1) return t;
    if (world != 2) throw std::runtime_error("only TP2 is supported");
    if (rank == 0) {
      t->fd = socket(AF_INET, SOCK_STREAM, 0);
      if (t->fd < 0) throw std::runtime_error("socket");
      int one = 1;
      setsockopt(t->fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
      sockaddr_in addr{};
      addr.sin_family = AF_INET;
      addr.sin_port = htons(port);
      addr.sin_addr.s_addr = INADDR_ANY;
      if (bind(t->fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        throw std::runtime_error(std::string("bind: ") + std::strerror(errno));
      }
      if (listen(t->fd, 1) != 0) throw std::runtime_error("listen");
      std::fprintf(stderr, "[hy4] rank0 waiting for rank1 on %s:%u\n",
                   host.c_str(), static_cast<unsigned>(port));
      sockaddr_in peer{};
      socklen_t len = sizeof(peer);
      const int conn = accept(t->fd, reinterpret_cast<sockaddr*>(&peer), &len);
      if (conn < 0) throw std::runtime_error("accept");
      close(t->fd);
      t->fd = conn;
      t->listener = false;
      std::fprintf(stderr, "[hy4] rank1 connected\n");
    } else {
      t->fd = socket(AF_INET, SOCK_STREAM, 0);
      if (t->fd < 0) throw std::runtime_error("socket");
      sockaddr_in addr{};
      addr.sin_family = AF_INET;
      addr.sin_port = htons(port);
      if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        throw std::runtime_error("bad bootstrap address");
      }
      bool connected = false;
      for (int attempt = 0; attempt < 120; ++attempt) {
        if (connect(t->fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) ==
            0) {
          connected = true;
          break;
        }
        usleep(500000);
        close(t->fd);
        t->fd = socket(AF_INET, SOCK_STREAM, 0);
        if (t->fd < 0) throw std::runtime_error("socket");
      }
      if (!connected) {
        throw std::runtime_error(std::string("connect: ") +
                                 std::strerror(errno));
      }
      std::fprintf(stderr, "[hy4] rank1 connected to rank0\n");
    }
    int one = 1;
    setsockopt(t->fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    return t;
  }

  void BroadcastTokens(std::vector<int>& tokens) {
    if (world == 1) return;
    if (rank == 0) {
      std::uint64_t n = tokens.size();
      SendAll(fd, &n, sizeof(n));
      if (n != 0) SendAll(fd, tokens.data(), n * sizeof(int));
    } else {
      std::uint64_t n = 0;
      RecvAll(fd, &n, sizeof(n));
      tokens.assign(static_cast<std::size_t>(n), 0);
      if (n != 0) RecvAll(fd, tokens.data(), n * sizeof(int));
    }
  }

  void AllReduce(float* device, std::uint32_t count) {
    if (world == 1) return;
    Check(hipDeviceSynchronize(), "allreduce pre sync");
    std::vector<float> mine(count);
    Check(hipMemcpy(mine.data(), device, count * sizeof(float),
                    hipMemcpyDeviceToHost),
          "allreduce D2H");
    if (rank == 1) {
      std::uint64_t n = count;
      SendAll(fd, &n, sizeof(n));
      SendAll(fd, mine.data(), mine.size() * sizeof(float));
      RecvAll(fd, &n, sizeof(n));
      if (n != count) throw std::runtime_error("allreduce size mismatch");
      RecvAll(fd, mine.data(), mine.size() * sizeof(float));
      if (std::getenv("HY4_DEBUG_AR") != nullptr) {
        std::uint64_t h = 1469598103934665603ULL;
        for (float v : mine) {
          std::uint32_t bits = 0;
          std::memcpy(&bits, &v, sizeof(bits));
          h = (h ^ bits) * 1099511628211ULL;
        }
        std::fprintf(stderr,
                     "[ar] rank1 n=%u hash=%016llx %.6f %.6f %.6f\n", count,
                     static_cast<unsigned long long>(h), mine[0], mine[1],
                     mine[2]);
      }
      Check(hipMemcpy(device, mine.data(), count * sizeof(float),
                      hipMemcpyHostToDevice),
            "allreduce H2D");
      Check(hipDeviceSynchronize(), "allreduce post sync");
    } else {
      std::uint64_t n = 0;
      RecvAll(fd, &n, sizeof(n));
      if (n != count) throw std::runtime_error("allreduce size mismatch");
      std::vector<float> other(count);
      RecvAll(fd, other.data(), other.size() * sizeof(float));
      for (std::uint32_t i = 0; i < count; ++i) mine[i] += other[i];
      SendAll(fd, &n, sizeof(n));
      SendAll(fd, mine.data(), mine.size() * sizeof(float));
      if (std::getenv("HY4_DEBUG_AR") != nullptr) {
        std::uint64_t h = 1469598103934665603ULL;
        for (float v : mine) {
          std::uint32_t bits = 0;
          std::memcpy(&bits, &v, sizeof(bits));
          h = (h ^ bits) * 1099511628211ULL;
        }
        std::fprintf(stderr,
                     "[ar] rank0 n=%u hash=%016llx %.6f %.6f %.6f\n", count,
                     static_cast<unsigned long long>(h), mine[0], mine[1],
                     mine[2]);
      }
      Check(hipMemcpy(device, mine.data(), count * sizeof(float),
                      hipMemcpyHostToDevice),
            "allreduce H2D");
      Check(hipDeviceSynchronize(), "allreduce post sync");
    }
  }
};

class Runner {
 public:
  Runner(std::string model_path, std::uint32_t rank, std::uint32_t world,
         std::uint32_t context, std::uint32_t layers, std::uint32_t pad_gib,
         std::string bootstrap_host, std::uint16_t bootstrap_port)
      : model_path_(std::move(model_path)),
        rank_(rank),
        world_(world),
        context_(context),
        run_layers_(layers),
        pad_gib_(pad_gib),
        bootstrap_host_(std::move(bootstrap_host)),
        bootstrap_port_(bootstrap_port) {}

  ~Runner() = default;

  void Load() {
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
    }
    transport_ = Transport::Open(rank_, world_, bootstrap_host_,
                                 bootstrap_port_);
    if (qfn_mmq_init(0) != 0) {
      throw std::runtime_error("qfn_mmq_init failed");
    }
    LoadWeights();
    AllocateScratch();
    AllocateKv();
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
  }

  void Prefill(std::span<const int> tokens, bool want_logits) {
    PrefillChunk(tokens, want_logits);
  }

  std::vector<float> Evaluate(int token, bool want_logits = true) {
    if (tokens_.size() >= context_) {
      throw std::runtime_error("context is full");
    }
    const std::uint32_t pos = static_cast<std::uint32_t>(tokens_.size());
    const std::uint32_t hc = config_.hc_mult;
    const std::uint32_t hidden = config_.hidden_size;

    CheckKernel(hy4_embedding(token_embd_.data, TypeCode(token_embd_.type),
                              token, config_.vocab_size, hidden, hc,
                              hc_state_),
                "embedding");

    for (std::uint32_t il = 0; il < run_layers_; ++il) {
      const DeviceLayer& l = layers_[il];
      if (l.engram_index >= 0 && std::getenv("HY4_NO_ENGRAM") == nullptr) {
        AddEngram(l, il, token, pos);
      }

      const std::uint32_t cur_pos = pos;
      const std::uint32_t graph_pos = cur_pos;
      (void)graph_pos;

      // Attention hyper-connection pre-mix.
      CheckKernel(hy4_rms_norm(hc_state_, nullptr, flat_norm_, 1, hc * hidden,
                               config_.rms_eps),
                  "hc attn norm");
      DenseMatvec(l.hc_attn_fn, flat_norm_, hc_mixes_, 2 * hc,
                  hc * hidden);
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
      Attention(l, il, pos);
      Check(hipDeviceSynchronize(), "post attention sync");

      CheckKernel(hy4_hc_post(hc_state_, attn_out_, hc_post_, hc, hidden,
                              hc_next_),
                  "hc attn post");
      std::swap(hc_state_, hc_next_);
      if (const char* layer_env = std::getenv("HY4_DUMP_ATTN_LAYER")) {
        if (il == static_cast<std::uint32_t>(std::atoi(layer_env))) {
          if (const char* path = std::getenv("HY4_DUMP_ATTN_FILE")) {
            DumpState(path);
          }
        }
      }

      // FFN hyper-connection pre-mix.
      CheckKernel(hy4_rms_norm(hc_state_, nullptr, flat_norm_, 1, hc * hidden,
                               config_.rms_eps),
                  "hc ffn norm");
      DenseMatvec(l.hc_ffn_fn, flat_norm_, hc_mixes_, 2 * hc, hc * hidden);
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

      if (l.dense_ffn) {
        DenseFfn(l, il);
      } else {
        MoE(l, il);
      }

      CheckKernel(hy4_rms_norm(ffn_out_, l.ffn_post_norm.as<float>(), norm_, 1,
                               hidden, config_.rms_eps),
                  "ffn post norm");
      CheckKernel(hy4_hc_post(hc_state_, norm_, hc_post_, hc, hidden,
                              hc_next_),
                  "hc ffn post");
      std::swap(hc_state_, hc_next_);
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

    // Output hyper-connection head.
    CheckKernel(hy4_rms_norm(hc_state_, nullptr, flat_norm_, 1, hc * hidden,
                             config_.rms_eps),
                "hc head norm");
    DenseMatvec(output_hc_fn_, flat_norm_, hc_mixes_, hc, hc * hidden);
    CheckKernel(hy4_hc_head_gate(hc_mixes_, output_hc_scale_value_,
                                 output_hc_base_.as<float>(), hc,
                                 config_.hc_eps, hc_pre_),
                "hc head gate");
    CheckKernel(hy4_hc_reduce(hc_state_, hc_pre_, hc, hidden, final_),
                "hc head reduce");
    CheckKernel(hy4_rms_norm(final_, output_norm_.as<float>(), final_norm_, 1,
                             hidden, config_.rms_eps),
                "output norm");
    DenseMatvec(output_, final_norm_, logits_, config_.vocab_size, hidden);
    if (want_logits) {
      Check(hipDeviceSynchronize(), "sync logits");
    }
    tokens_.push_back(token);
    return {};
  }

  void DumpInt(const std::string& path, const std::int32_t* ptr,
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

  void DumpBuffer(const std::string& path, const void* ptr,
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

  void DumpState(const std::string& path) {
    Check(hipDeviceSynchronize(), "dump state sync");
    std::vector<float> state(config_.hc_mult * config_.hidden_size);
    Check(hipMemcpy(state.data(), hc_state_,
                    state.size() * sizeof(float), hipMemcpyDeviceToHost),
          "dump state copy");
    FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) throw std::runtime_error("cannot open state dump");
    std::fwrite(state.data(), sizeof(float), state.size(), f);
    std::fclose(f);
  }

  void PrintFinalStats() {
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

  void DebugOutputPipeline() {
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

  std::vector<float> LogitsHost() {
    Check(hipDeviceSynchronize(), "sync logits");
    std::vector<float> out(config_.vocab_size);
    Check(hipMemcpy(out.data(), logits_, out.size() * sizeof(float),
                    hipMemcpyDeviceToHost),
          "copy logits");
    return out;
  }

  void PushToken(int token) { tokens_.push_back(token); }
  void Reset() {
    tokens_.clear();
    for (std::uint32_t il = 0; il < run_layers_; ++il) {
      const std::uint32_t rows =
          layers_[il].is_swa ? config_.sliding_window : context_;
      Check(hipMemset(kv_cache_[il], 0,
                      static_cast<std::size_t>(rows) * config_.kv_row_width *
                          sizeof(__half)),
            "reset kv");
      if (layers_[il].owns_indexer) {
        IndexerState& st = indexers_[il];
        const std::uint32_t width = config_.indexer_head_dim;
        Check(hipMemset(st.iv, 0,
                        static_cast<std::size_t>(context_) * width *
                            sizeof(float)),
              "reset indexer iv");
        Check(hipMemset(st.ig, 0,
                        static_cast<std::size_t>(context_) * width *
                            sizeof(float)),
              "reset indexer ig");
        st.pool_count = 0;
      }
    }
  }
  void BroadcastTokens(std::vector<int>& tokens) {
    transport_->BroadcastTokens(tokens);
  }
  [[nodiscard]] std::uint32_t Context() const { return context_; }
  [[nodiscard]] std::uint32_t RunLayers() const { return run_layers_; }
  [[nodiscard]] const hy4::Config& config() const { return config_; }
  [[nodiscard]] const gufo::core::GgufReader* reader_for_tokenizer() const {
    return reader_.get();
  }

 private:
  template <typename T>
  T* NewDevice(std::size_t count, bool managed = false) {
    auto b = std::make_unique<GpuBuffer>();
    b->bytes = count * sizeof(T);
    if (managed) {
      Check(hipMallocManaged(&b->ptr, b->bytes == 0 ? 1 : b->bytes),
            "hipMallocManaged");
    } else {
      Check(hipMalloc(&b->ptr, b->bytes == 0 ? 1 : b->bytes), "hipMalloc");
    }
    T* p = static_cast<T*>(b->ptr);
    buffers_.push_back(std::move(b));
    return p;
  }

  void DebugHash(const char* label, const void* ptr, std::size_t count) {
    if (std::getenv("HY4_DEBUG_ATTN") == nullptr) return;
    Check(hipDeviceSynchronize(), "debug attn sync");
    std::vector<float> data(count);
    Check(hipMemcpy(data.data(), ptr, count * sizeof(float),
                    hipMemcpyDeviceToHost),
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

  DeviceTensor UploadFull(const hy4::TensorRef& t, const char* label) {
    if (t.empty()) return {};
    const std::size_t bytes = t.SizeBytes();
    auto b = std::make_unique<GpuBuffer>(bytes);
    Check(hipMemcpy(b->ptr, t.data, bytes, hipMemcpyHostToDevice), label);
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

  DeviceTensor UploadExpertRows(const hy4::TensorRef& t,
                                std::uint32_t ff_begin,
                                std::uint32_t ff_count, const char* label) {
    const std::size_t src_row = t.RowBytes();
    const std::size_t per_expert = src_row * ff_count;
    const std::size_t bytes = per_expert * t.experts;
    auto b = std::make_unique<GpuBuffer>(bytes);
    std::vector<std::uint8_t> staging(bytes);
    auto* dst = staging.data();
    const auto* src = static_cast<const std::uint8_t*>(t.data);
    const std::size_t src_expert = src_row * t.rows;
    for (std::uint64_t e = 0; e < t.experts; ++e) {
      std::memcpy(dst + e * per_expert,
                  src + e * src_expert + ff_begin * src_row, per_expert);
    }
    Check(hipMemcpy(b->ptr, staging.data(), bytes, hipMemcpyHostToDevice),
          label);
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

  DeviceTensor UploadExpertCols(const hy4::TensorRef& t,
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
    std::vector<std::uint8_t> staging(bytes);
    auto* dst = staging.data();
    const auto* src = static_cast<const std::uint8_t*>(t.data);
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

  void LoadWeights() {
    std::fprintf(stderr, "[hy4] uploading weights\n");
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
    layers_.resize(run_layers_);
    for (std::uint32_t il = 0; il < run_layers_; ++il) {
      const hy4::LayerWeights& w = weights_->layers[il];
      DeviceLayer& d = layers_[il];
      d.is_swa = w.is_swa;
      d.dense_ffn = w.dense_ffn;
      d.owns_indexer = w.owns_indexer;
      d.heads = w.num_heads;
      d.engram_index = w.engram_index;
      d.attn_norm = UploadFull(w.attn_norm, "attn_norm");
      d.attn_sinks = UploadFull(w.attn_sinks, "attn_sinks");
      d.wq_a = UploadFull(w.wq_a, "wq_a");
      d.q_a_norm = UploadFull(w.q_a_norm, "q_a_norm");
      d.wq_b = UploadFull(w.wq_b, "wq_b");
      d.wkv_a_mqa = UploadFull(w.wkv_a_mqa, "wkv_a_mqa");
      d.kv_a_norm = UploadFull(w.kv_a_norm, "kv_a_norm");
      d.wk_b = UploadFull(w.wk_b, "wk_b");
      d.wv_b = UploadFull(w.wv_b, "wv_b");
      d.wo = UploadFull(w.wo, "wo");
      d.attn_gate = UploadFull(w.attn_gate, "attn_gate");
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
      d.hc_attn_fn = UploadFull(w.hc_attn_fn, "hc_attn_fn");
      d.hc_attn_base = UploadFull(w.hc_attn_base, "hc_attn_base");
      d.hc_attn_scale = UploadFull(w.hc_attn_scale, "hc_attn_scale");
      d.hc_ffn_fn = UploadFull(w.hc_ffn_fn, "hc_ffn_fn");
      d.hc_ffn_base = UploadFull(w.hc_ffn_base, "hc_ffn_base");
      d.hc_ffn_scale = UploadFull(w.hc_ffn_scale, "hc_ffn_scale");
      if ((il % 8) == 7 || il + 1 == run_layers_) {
        std::fprintf(stderr, "[hy4] loaded layer %u/%u\n", il + 1,
                     run_layers_);
      }
    }
    // Drop the file-backed range we copied, so the page cache does not hold
    // both the host copy and the GTT-resident weights.
    for (const auto& region : reader_->GetMappedRegions()) {
      if (region.file_descriptor >= 0) {
        (void)posix_fadvise(region.file_descriptor, 0, 0,
                            POSIX_FADV_DONTNEED);
      }
    }
  }

  void AllocateScratch() {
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
    idx_cells_ = NewDevice<std::int32_t>(config_.indexer_top_k);
    constexpr std::uint32_t B = kBatchTokens;
    b_tokens_ = NewDevice<std::int32_t>(B);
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
    b_expert_gate_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.experts_used *
        plan_.experts.ff_count);
    b_expert_up_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.experts_used *
        plan_.experts.ff_count);
    b_expert_mid_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.experts_used *
        plan_.experts.ff_count);
    b_expert_down_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.experts_used *
        config_.expert_latent);
    b_moe_latent_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.expert_latent);
    b_shared_gate_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.expert_ff);
    b_shared_up_ = NewDevice<float>(
        static_cast<std::size_t>(B) * config_.expert_ff);
    b_shared_mid_ = NewDevice<float>(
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
        static_cast<std::size_t>(B) * max_heads *
        std::max<std::uint32_t>(config_.sliding_window, 2048));
    indexers_.resize(run_layers_);
    for (std::uint32_t il = 0; il < run_layers_; ++il) {
      if (!layers_[il].owns_indexer) continue;
      IndexerState& st = indexers_[il];
      st.iv = NewDevice<float>(static_cast<std::size_t>(context_) * idx_width);
      st.ig = NewDevice<float>(static_cast<std::size_t>(context_) * idx_width);
      st.pool = NewDevice<float>(static_cast<std::size_t>(max_pool) * idx_width);
      Check(hipMemset(st.iv, 0,
                      static_cast<std::size_t>(context_) * idx_width *
                          sizeof(float)),
            "memset indexer iv");
      Check(hipMemset(st.ig, 0,
                      static_cast<std::size_t>(context_) * idx_width *
                          sizeof(float)),
            "memset indexer ig");
      Check(hipMemset(st.pool, 0,
                      static_cast<std::size_t>(max_pool) * idx_width *
                          sizeof(float)),
            "memset indexer pool");
    }
  }

  void AllocateKv() {
    kv_cache_.resize(run_layers_, nullptr);
    for (std::uint32_t il = 0; il < run_layers_; ++il) {
      const std::uint32_t rows =
          layers_[il].is_swa ? config_.sliding_window : context_;
      auto b = std::make_unique<GpuBuffer>(
          static_cast<std::size_t>(rows) * config_.kv_row_width *
          sizeof(__half));
      kv_cache_[il] = b->ptr;
      buffers_.push_back(std::move(b));
    }
  }

  void DenseMatvec(const DeviceTensor& w, const float* x, float* out,
                   std::uint32_t rows, std::uint32_t cols) {
    if (w.type == GgmlType::kQ8_0) {
      if (std::getenv("HY4_SIMPLE_Q8") != nullptr) {
        CheckKernel(hy4_q8_matvec(w.data, x, out, rows, cols), "q8 matvec");
      } else if (qfn_mmq_q8_0_dense(w.data, x, out, static_cast<int>(rows), 1,
                                    static_cast<int>(cols), nullptr) != 0) {
        throw std::runtime_error("q8 dense matvec");
      }
    } else {
      CheckKernel(hy4_dense_matvec(w.data, TypeCode(w.type), x, out, rows, cols),
                  "dense matvec");
    }
  }

  void RunIndexer(const DeviceLayer& l, std::uint32_t il,
                  std::uint32_t pos) {
    IndexerState& st = indexers_[il];
    const std::uint32_t hidden = config_.hidden_size;
    const std::uint32_t width = config_.indexer_head_dim;
    const std::uint32_t heads = config_.indexer_heads;
    const std::uint32_t kpool = config_.indexer_kpool;
    const std::uint32_t rot = config_.rotary_dim;
    const float theta = config_.RopeThetaFor(il);

    DenseMatvec(l.indexer_attn_k, norm_, idx_ik_, width, hidden);
    CheckKernel(hy4_rms_norm(idx_ik_, l.indexer_k_norm.as<float>(), idx_ik_, 1,
                             width, config_.rms_eps),
                "indexer k norm");
    DenseMatvec(l.indexer_kpool_value, idx_ik_, idx_iv_, width, width);
    DenseMatvec(l.indexer_kpool_gate, idx_ik_, idx_ig_, width, width);
    Check(hipMemcpy(st.iv + static_cast<std::size_t>(pos) * width, idx_iv_,
                    width * sizeof(float), hipMemcpyDeviceToDevice),
          "indexer iv store");
    Check(hipMemcpy(st.ig + static_cast<std::size_t>(pos) * width, idx_ig_,
                    width * sizeof(float), hipMemcpyDeviceToDevice),
          "indexer ig store");

    DenseMatvec(l.indexer_attn_q_b, qr_norm_, idx_iq_, heads * width,
                config_.q_lora_rank);
    CheckKernel(hy4_rope_tail(idx_iq_, heads, width, rot, pos, theta),
                "indexer q rope");
    DenseMatvec(l.indexer_proj, norm_, idx_weights_, heads, hidden);

    const std::uint32_t group_start = pos - (pos % kpool);
    if ((pos % kpool) == kpool - 1) {
      const std::uint32_t pool_row = st.pool_count;
      CheckKernel(hy4_indexer_pool(
                      st.iv + static_cast<std::size_t>(group_start) * width,
                      st.ig + static_cast<std::size_t>(group_start) * width,
                      l.indexer_kpool_ape.as<float>(),
                      l.indexer_kpool_norm.as<float>(),
                      st.pool + static_cast<std::size_t>(pool_row) * width,
                      group_start, kpool, width, rot, theta, config_.rms_eps),
                  "indexer pool");
      ++st.pool_count;
    }

    const std::uint32_t n_pool = st.pool_count;
    const std::uint32_t max_pools = std::max<std::uint32_t>(
        1, config_.indexer_top_k / kpool -
               (config_.indexer_select_tail ? 1U : 0U));
    std::vector<int32_t> cells;
    cells.reserve(config_.indexer_top_k);
    if (n_pool > 0) {
      const std::uint32_t n_top = std::min(n_pool, max_pools);
      CheckKernel(hy4_indexer_scores(
                      idx_iq_, idx_weights_, st.pool, n_pool, heads, width,
                      1.0F / std::sqrt(static_cast<float>(width * heads)),
                      idx_scores_),
                  "indexer scores");
      CheckKernel(hy4_indexer_topk(idx_scores_, idx_used_, idx_selected_,
                                   n_pool, n_top),
                  "indexer topk");
      std::vector<int32_t> selected(n_top);
      Check(hipMemcpy(selected.data(), idx_selected_,
                      n_top * sizeof(int32_t), hipMemcpyDeviceToHost),
            "indexer selected copy");
      for (int32_t g : selected) {
        for (std::uint32_t s = 0; s < kpool; ++s) {
          cells.push_back(g * static_cast<int32_t>(kpool) + s);
        }
      }
    }
    for (std::uint32_t p = group_start; p <= pos; ++p) {
      cells.push_back(static_cast<int32_t>(p));
    }
    std::sort(cells.begin(), cells.end());
    cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
    if (cells.size() > config_.indexer_top_k) cells.resize(config_.indexer_top_k);

    Check(hipMemcpy(idx_cells_, cells.data(),
                    cells.size() * sizeof(int32_t), hipMemcpyHostToDevice),
          "indexer cells copy");
    CheckKernel(hy4_mla_attention_cells_f16_buf(
                    q_abs_, kv_cache_[il], l.attn_sinks.as<float>(), 1,
                    static_cast<std::uint32_t>(cells.size()), idx_cells_, l.heads,
                    config_.kv_row_width, config_.kv_lora_rank,
                    1.0F / std::sqrt(static_cast<float>(config_.key_length_mla)),
                    attn_heads_, scores_),
                "indexed mla attention");
  }

  void DenseMatmulN(const DeviceTensor& w, const float* x, float* out,
                    std::uint32_t rows, std::uint32_t tokens,
                    std::uint32_t cols) {
    if (w.type == GgmlType::kQ8_0) {
      if (qfn_mmq_q8_0_dense(w.data, x, out, static_cast<int>(rows),
                             static_cast<int>(tokens), static_cast<int>(cols),
                             nullptr) != 0) {
        throw std::runtime_error("q8 dense matmul");
      }
    } else if (hy4_dense_matmul(w.data, TypeCode(w.type), x, out, rows, tokens,
                                cols) == 0) {
      std::fprintf(stderr,
                   "[hy4] dense matmul failed type=%s rows=%u tokens=%u cols=%u\n",
                   std::string(gufo::core::ToString(w.type)).c_str(), rows,
                   tokens, cols);
      throw std::runtime_error("dense matmul");
    }
  }

  void OutputHead(const float* state) {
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
    if (output_.type == GgmlType::kQ8_0) {
      DenseMatvec(output_, final_norm_, logits_, config_.vocab_size, hidden);
    } else {
      CheckKernel(hy4_dense_matvec(output_.data, TypeCode(output_.type),
                                   final_norm_, logits_, config_.vocab_size,
                                   hidden),
                  "output matvec");
    }
    Check(hipDeviceSynchronize(), "sync logits");
  }

  void Attention(const DeviceLayer& l, std::uint32_t il, std::uint32_t pos) {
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
    CheckKernel(hy4_rope_pairs(q_pe_, 1, heads, rot, pos,
                               config_.RopeThetaFor(il)),
                "q rope");
    CheckKernel(hy4_absorb_q(q_nope_, q_pe_, l.wk_b.data, 1, heads, nope,
                             config_.kv_lora_rank, rot, q_abs_),
                "absorb q");
    DebugHash("q_abs", q_abs_, heads * kv_width);
    DenseMatvec(l.wkv_a_mqa, norm_, kv_, kv_width, hidden);
    const std::uint32_t rows =
        l.is_swa ? config_.sliding_window : context_;
    const std::uint32_t cache_row = l.is_swa ? pos % rows : pos;
    CheckKernel(hy4_kv_store_ring_f16(kv_, l.kv_a_norm.as<float>(),
                                      kv_cache_[il], 1, kv_width,
                                      config_.kv_lora_rank, rot, pos, cache_row,
                                      l.is_swa ? rows : 0,
                                      config_.RopeThetaFor(il),
                                      config_.rms_eps),
                "kv store");
    const std::uint32_t n_raw =
        l.is_swa ? std::min<std::uint32_t>(pos + 1, rows) : pos + 1;
    const std::uint32_t start = pos + 1 - n_raw;
    if (l.owns_indexer && std::getenv("HY4_NO_INDEXER") == nullptr) {
      RunIndexer(l, il, pos);
    } else {
      CheckKernel(hy4_mla_attention_ring_f16_buf(
                      q_abs_, kv_cache_[il], l.attn_sinks.as<float>(),
                      1, n_raw, pos, start, heads, kv_width,
                      config_.kv_lora_rank, 0, l.is_swa ? rows : 0,
                      1.0F / std::sqrt(static_cast<float>(config_.key_length_mla)),
                      attn_heads_, scores_),
                  "mla attention");
    }
    DebugHash("attn_heads", attn_heads_, heads * config_.kv_lora_rank);
    CheckKernel(hy4_apply_wv(attn_heads_, l.wv_b.data, 1, heads,
                             config_.kv_lora_rank, v_head, attn_proj_),
                "apply wv");
    DebugHash("attn_proj", attn_proj_, heads * v_head);
    DenseMatvec(l.attn_gate, norm_, attn_gate_, v_dim, hidden);
    CheckKernel(hy4_sigmoid_mul(attn_proj_, attn_gate_, v_dim), "attn gate");
    DenseMatvec(l.wo, attn_proj_, attn_out_, hidden, v_dim);
    CheckKernel(hy4_rms_norm(attn_out_, l.attn_post_norm.as<float>(), attn_out_,
                             1, hidden, config_.rms_eps),
                "attn post norm");
    DebugHash("attn_out", attn_out_, hidden);
  }

  void AddEngramBatch(const DeviceLayer& l, std::uint32_t il,
                      std::span<const int> tokens, std::uint32_t start_pos) {
    const std::uint32_t hc = config_.hc_mult;
    const std::uint32_t hidden = config_.hidden_size;
    const std::uint32_t count = static_cast<std::uint32_t>(tokens.size());
    std::vector<int32_t> token_ids(tokens.begin(), tokens.end());
    std::vector<hy4::EngramHash> hashes;
    hasher_->HashBatch(static_cast<std::uint32_t>(l.engram_index),
                       std::span<const std::int32_t>(token_ids),
                       std::span<const std::int32_t>(tokens_), start_pos,
                       &hashes);
    if (std::getenv("HY4_DUMP_ENGRAM") != nullptr) {
      std::fprintf(stderr, "[eng] rank=%u range=[%llu,%llu)", rank_,
                   static_cast<unsigned long long>(plan_.engram.row_begin),
                   static_cast<unsigned long long>(plan_.engram.row_begin +
                                                   plan_.engram.row_count));
      for (std::size_t c = 0; c < hashes[0].ids.size(); ++c)
        std::fprintf(stderr, " %d", hashes[0].ids[c]);
      std::fprintf(stderr, "\n");
    }
    std::vector<float> rows;
    engram_store_->GatherBatch(hashes, &rows);
    std::vector<float> valid(static_cast<std::size_t>(count) *
                             config_.engram_columns);
    for (std::uint32_t t = 0; t < count; ++t) {
      for (std::uint32_t c = 0; c < config_.engram_columns; ++c) {
        valid[static_cast<std::size_t>(t) * config_.engram_columns + c] =
            hashes[t].valid[c];
      }
    }
    Check(hipMemcpy(b_engram_rows_, rows.data(), rows.size() * sizeof(float),
                    hipMemcpyHostToDevice),
          "engram batch rows");
    Check(hipMemcpy(b_engram_valid_, valid.data(),
                    valid.size() * sizeof(float), hipMemcpyHostToDevice),
          "engram batch valid");
    CheckKernel(hy4_engram_rows_norm_batch(
                    b_engram_rows_, l.engram_lookup_norm.as<float>(),
                    b_engram_valid_, count, config_.engram_columns,
                    config_.engram_head_dim, 1.1920929e-07F),
                "engram batch norm");
    if (hy4_dense_matmul(l.engram_kv.data, TypeCode(l.engram_kv.type),
                         b_engram_rows_, b_engram_kv_, hidden * (hc + 1),
                         count,
                         config_.engram_columns * config_.engram_head_dim) ==
        0) {
      throw std::runtime_error("engram batch matmul");
    }
    if (const char* p = std::getenv("HY4_DUMP_ENGRAM")) {
      DumpBuffer((std::string(p) + ".pre").c_str(), b_engram_kv_,
                 count * hidden * (hc + 1));
      DumpBuffer((std::string(p) + ".rows").c_str(), b_engram_rows_,
                 count * config_.engram_columns * config_.engram_head_dim);
      DumpBuffer((std::string(p) + ".valid").c_str(), b_engram_valid_,
                 count * config_.engram_columns);
    }
    transport_->AllReduce(b_engram_kv_, count * hidden * (hc + 1));
    if (const char* p = std::getenv("HY4_DUMP_ENGRAM")) {
      DumpBuffer((std::string(p) + ".post").c_str(), b_engram_kv_,
                 count * hidden * (hc + 1));
    }
    CheckKernel(hy4_add_bias_batch(b_engram_kv_, l.engram_kv_b.as<float>(),
                                   count, hidden * (hc + 1)),
                "engram batch bias");
    for (std::uint32_t t = 0; t < count; ++t) {
      CheckKernel(hy4_engram_gate(
                      b_hc_state_ + static_cast<std::size_t>(t) * hc * hidden,
                      b_engram_kv_ + static_cast<std::size_t>(t) * hidden *
                                         (hc + 1),
                      l.engram_gate.as<float>(),
                      l.engram_hc_scale.as<float>(),
                      l.engram_pre_gamma.as<float>(), hc, hidden,
                      1.1920929e-07F),
                  "engram batch gate");
    }
    (void)il;
  }

  void AddEngram(const DeviceLayer& l, std::uint32_t il,
                 int token, std::uint32_t pos) {
    const std::uint32_t hc = config_.hc_mult;
    const std::uint32_t hidden = config_.hidden_size;
    hy4::EngramHash hash;
    hasher_->HashToken(static_cast<std::uint32_t>(l.engram_index), token,
                       std::span<const std::int32_t>(tokens_), pos, &hash);
    std::vector<float> rows;
    engram_store_->GatherBatch(std::span<const hy4::EngramHash>(&hash, 1),
                               &rows);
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
    transport_->AllReduce(engram_kv_dev_, hidden * (hc + 1));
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

  void PrefillChunk(std::span<const int> tokens, bool want_logits) {
    const std::uint32_t T = static_cast<std::uint32_t>(tokens.size());
    if (T == 0 || T > kBatchTokens) {
      throw std::runtime_error("invalid prefill chunk");
    }
    const std::uint32_t start_pos = static_cast<std::uint32_t>(tokens_.size());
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

    std::vector<int32_t> ids(tokens.begin(), tokens.end());
    Check(hipMemcpy(b_tokens_, ids.data(), ids.size() * sizeof(int32_t),
                    hipMemcpyHostToDevice),
          "prefill token ids");
    CheckKernel(hy4_embedding_batch(token_embd_.data, TypeCode(token_embd_.type),
                                    b_tokens_, T, config_.vocab_size, hidden, hc,
                                    b_hc_state_),
                "prefill embedding");

    for (std::uint32_t il = 0; il < run_layers_; ++il) {
      const DeviceLayer& l = layers_[il];
      const std::uint32_t layer_q_dim = l.heads * config_.key_length_mla;
      const std::uint32_t layer_v_dim = l.heads * v_head;
      if (l.engram_index >= 0 && std::getenv("HY4_NO_ENGRAM") == nullptr) {
        AddEngramBatch(l, il, tokens, start_pos);
      }

      // Attention hyper-connection.
      CheckKernel(hy4_rms_norm(b_hc_state_, nullptr, b_flat_, T, hc * hidden,
                               config_.rms_eps),
                  "batch hc attn norm");
      DenseMatmulN(l.hc_attn_fn, b_flat_, b_hc_mixes_, 2 * hc, T,
                   hc * hidden);
      CheckKernel(hy4_hc_mix_batch(b_hc_mixes_, l.hc_attn_scale.as<float>(),
                                   l.hc_attn_base.as<float>(), hc, T,
                                   config_.hc_magnitude, config_.hc_eps,
                                   b_hc_pre_, b_hc_post_),
                  "batch hc attn mix");
      CheckKernel(hy4_hc_reduce_batch(b_hc_state_, b_hc_pre_, hc, hidden, T,
                                      b_cur_),
                  "batch hc attn reduce");
      CheckKernel(hy4_rms_norm(b_cur_, l.attn_norm.as<float>(), b_norm_, T,
                               hidden, config_.rms_eps),
                  "batch attn norm");

      // Q / KV projections for all T tokens.
      DenseMatmulN(l.wq_a, b_norm_, b_qr_, config_.q_lora_rank, T, hidden);
      CheckKernel(hy4_rms_norm(b_qr_, l.q_a_norm.as<float>(), b_qr_norm_, T,
                               config_.q_lora_rank, config_.rms_eps),
                  "batch q_a norm");
      DenseMatmulN(l.wq_b, b_qr_norm_, b_q_, layer_q_dim, T, config_.q_lora_rank);
      CheckKernel(hy4_split_q(b_q_, b_q_nope_, b_q_pe_, T, l.heads,
                              config_.key_length_mla, nope, rot),
                  "batch split q");
      CheckKernel(hy4_rope_pairs(b_q_pe_, T, l.heads, rot, start_pos,
                                 config_.RopeThetaFor(il)),
                  "batch q rope");
      CheckKernel(hy4_absorb_q(b_q_nope_, b_q_pe_, l.wk_b.data, T, l.heads,
                               nope, config_.kv_lora_rank, rot, b_q_abs_),
                  "batch absorb q");
      DenseMatmulN(l.wkv_a_mqa, b_norm_, b_kv_, kv_width, T, hidden);
      const std::uint32_t cache_rows =
          l.is_swa ? config_.sliding_window : context_;
      CheckKernel(hy4_kv_store_ring_f16(
                      b_kv_, l.kv_a_norm.as<float>(), kv_cache_[il], T,
                      kv_width, config_.kv_lora_rank, rot, start_pos,
                      start_pos, l.is_swa ? cache_rows : 0,
                      config_.RopeThetaFor(il), config_.rms_eps),
                  "batch kv store");

      if (l.owns_indexer && std::getenv("HY4_NO_INDEXER") == nullptr) {
        const std::uint32_t width = config_.indexer_head_dim;
        const std::uint32_t indexer_heads = config_.indexer_heads;
        const std::uint32_t kpool = config_.indexer_kpool;
        const float theta = config_.RopeThetaFor(il);
        IndexerState& st = indexers_[il];
        DenseMatmulN(l.indexer_attn_k, b_norm_, b_idx_ik_, width, T, hidden);
        CheckKernel(hy4_rms_norm(b_idx_ik_, l.indexer_k_norm.as<float>(),
                                 b_idx_ik_, T, width, config_.rms_eps),
                    "batch indexer k norm");
        DenseMatmulN(l.indexer_kpool_value, b_idx_ik_, b_idx_iv_, width, T,
                     width);
        DenseMatmulN(l.indexer_kpool_gate, b_idx_ik_, b_idx_ig_, width, T,
                     width);
        DenseMatmulN(l.indexer_attn_q_b, b_qr_norm_, b_idx_iq_,
                     indexer_heads * width, T, config_.q_lora_rank);
        DenseMatmulN(l.indexer_proj, b_norm_, b_idx_weights_, indexer_heads, T,
                     hidden);
        const std::uint32_t max_pools = std::max<std::uint32_t>(
            1, config_.indexer_top_k / kpool -
                   (config_.indexer_select_tail ? 1U : 0U));
        for (std::uint32_t t = 0; t < T; ++t) {
          const std::uint32_t pos = start_pos + t;
          Check(hipMemcpy(st.iv + static_cast<std::size_t>(pos) * width,
                          b_idx_iv_ + static_cast<std::size_t>(t) * width,
                          width * sizeof(float), hipMemcpyDeviceToDevice),
                "batch indexer iv store");
          Check(hipMemcpy(st.ig + static_cast<std::size_t>(pos) * width,
                          b_idx_ig_ + static_cast<std::size_t>(t) * width,
                          width * sizeof(float), hipMemcpyDeviceToDevice),
                "batch indexer ig store");
          const std::uint32_t group_start = pos - (pos % kpool);
          if ((pos % kpool) == kpool - 1) {
            const std::uint32_t pool_row = st.pool_count;
            CheckKernel(hy4_indexer_pool(
                            st.iv + static_cast<std::size_t>(group_start) * width,
                            st.ig + static_cast<std::size_t>(group_start) * width,
                            l.indexer_kpool_ape.as<float>(),
                            l.indexer_kpool_norm.as<float>(),
                            st.pool + static_cast<std::size_t>(pool_row) * width,
                            group_start, kpool, width, rot, theta,
                            config_.rms_eps),
                        "batch indexer pool");
            ++st.pool_count;
          }
          CheckKernel(hy4_rope_tail(
                          b_idx_iq_ + static_cast<std::size_t>(t) *
                                          indexer_heads * width,
                          indexer_heads, width, rot, pos, theta),
                      "batch indexer q rope");
          std::vector<int32_t> cells;
          cells.reserve(config_.indexer_top_k);
          const std::uint32_t n_pool = st.pool_count;
          if (n_pool > 0) {
            const std::uint32_t n_top = std::min(n_pool, max_pools);
            CheckKernel(hy4_indexer_scores(
                            b_idx_iq_ + static_cast<std::size_t>(t) *
                                            indexer_heads * width,
                            b_idx_weights_ + static_cast<std::size_t>(t) *
                                                 indexer_heads,
                            st.pool, n_pool, indexer_heads, width,
                            1.0F / std::sqrt(static_cast<float>(width *
                                                              indexer_heads)),
                            idx_scores_),
                        "batch indexer scores");
            CheckKernel(hy4_indexer_topk(idx_scores_, idx_used_, idx_selected_,
                                         n_pool, n_top),
                        "batch indexer topk");
            std::vector<int32_t> selected(n_top);
            Check(hipMemcpy(selected.data(), idx_selected_,
                            n_top * sizeof(int32_t), hipMemcpyDeviceToHost),
                  "batch indexer selected");
            for (int32_t g : selected) {
              for (std::uint32_t s = 0; s < kpool; ++s) {
                cells.push_back(g * static_cast<int32_t>(kpool) + s);
              }
            }
          }
          for (std::uint32_t p = group_start; p <= pos; ++p) {
            cells.push_back(static_cast<int32_t>(p));
          }
          std::sort(cells.begin(), cells.end());
          cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
          if (cells.size() > config_.indexer_top_k) {
            cells.resize(config_.indexer_top_k);
          }
          Check(hipMemcpy(idx_cells_, cells.data(),
                          cells.size() * sizeof(int32_t),
                          hipMemcpyHostToDevice),
                "batch indexer cells");
          CheckKernel(hy4_mla_attention_cells_f16_buf(
                          b_q_abs_ + static_cast<std::size_t>(t) * l.heads *
                                          kv_width,
                          kv_cache_[il], l.attn_sinks.as<float>(), 1,
                          static_cast<std::uint32_t>(cells.size()),
                          idx_cells_, l.heads, kv_width, config_.kv_lora_rank,
                          1.0F /
                              std::sqrt(static_cast<float>(
                                  config_.key_length_mla)),
                          b_attn_heads_ + static_cast<std::size_t>(t) *
                                              l.heads * config_.kv_lora_rank,
                          scores_),
                      "batch indexed mla attention");
        }
      } else if (l.is_swa) {
        const std::uint32_t n_raw =
            std::min<std::uint32_t>(start_pos + T, cache_rows);
        const std::uint32_t cache_start = start_pos + T - n_raw;
        CheckKernel(hy4_mla_attention_ring_f16_buf(
                        b_q_abs_, kv_cache_[il], l.attn_sinks.as<float>(), T,
                        n_raw, start_pos, cache_start, l.heads, kv_width,
                        config_.kv_lora_rank, 0, cache_rows,
                        1.0F / std::sqrt(static_cast<float>(
                                   config_.key_length_mla)),
                        b_attn_heads_, b_scores_),
                    "batch swa attention");
      } else {
        for (std::uint32_t t = 0; t < T; ++t) {
          const std::uint32_t pos = start_pos + t;
          CheckKernel(hy4_mla_attention_ring_f16_buf(
                          b_q_abs_ + static_cast<std::size_t>(t) * l.heads *
                                          kv_width,
                          kv_cache_[il], l.attn_sinks.as<float>(), 1,
                          pos + 1, pos, 0, l.heads, kv_width,
                          config_.kv_lora_rank, 0, 0,
                          1.0F / std::sqrt(static_cast<float>(
                                     config_.key_length_mla)),
                          b_attn_heads_ + static_cast<std::size_t>(t) *
                                              l.heads * config_.kv_lora_rank,
                          scores_),
                      "batch dense attention");
        }
      }

      CheckKernel(hy4_apply_wv(b_attn_heads_, l.wv_b.data, T, l.heads,
                               config_.kv_lora_rank, v_head, b_attn_proj_),
                  "batch apply wv");
      DenseMatmulN(l.attn_gate, b_norm_, b_attn_gate_, layer_v_dim, T, hidden);
      CheckKernel(hy4_sigmoid_mul(b_attn_proj_, b_attn_gate_, T * layer_v_dim),
                  "batch attn gate");
      DenseMatmulN(l.wo, b_attn_proj_, b_attn_out_, hidden, T, layer_v_dim);
      CheckKernel(hy4_rms_norm(b_attn_out_, l.attn_post_norm.as<float>(),
                               b_attn_out_, T, hidden, config_.rms_eps),
                  "batch attn post norm");
      CheckKernel(hy4_hc_post_batch(b_hc_state_, b_attn_out_, b_hc_post_, hc,
                                    hidden, T, b_hc_next_),
                  "batch hc attn post");
      std::swap(b_hc_state_, b_hc_next_);

      // FFN hyper-connection.
      CheckKernel(hy4_rms_norm(b_hc_state_, nullptr, b_flat_, T, hc * hidden,
                               config_.rms_eps),
                  "batch hc ffn norm");
      DenseMatmulN(l.hc_ffn_fn, b_flat_, b_hc_mixes_, 2 * hc, T,
                   hc * hidden);
      CheckKernel(hy4_hc_mix_batch(b_hc_mixes_, l.hc_ffn_scale.as<float>(),
                                   l.hc_ffn_base.as<float>(), hc, T,
                                   config_.hc_magnitude, config_.hc_eps,
                                   b_hc_pre_, b_hc_post_),
                  "batch hc ffn mix");
      CheckKernel(hy4_hc_reduce_batch(b_hc_state_, b_hc_pre_, hc, hidden, T,
                                      b_cur_),
                  "batch hc ffn reduce");
      CheckKernel(hy4_rms_norm(b_cur_, l.ffn_norm.as<float>(), b_norm_, T,
                               hidden, config_.rms_eps),
                  "batch ffn norm");

      if (l.dense_ffn) {
        DenseMatmulN(l.dense_gate, b_norm_, b_dense_gate_, config_.dense_ff,
                     T, hidden);
        DenseMatmulN(l.dense_up, b_norm_, b_dense_up_, config_.dense_ff, T,
                     hidden);
        CheckKernel(hy4_swiglu_clamp(b_dense_gate_, b_dense_up_, b_dense_mid_,
                                     T * config_.dense_ff,
                                     std::numeric_limits<float>::infinity()),
                    "batch dense swiglu");
        DenseMatmulN(l.dense_down, b_dense_mid_, b_ffn_out_, hidden, T,
                     config_.dense_ff);
      } else {
        const std::uint32_t latent = config_.expert_latent;
        const std::uint32_t used = config_.experts_used;
        const std::uint32_t local_ff = plan_.experts.ff_count;
        const float clamp =
            il < config_.swiglu_clamp_exp.size()
                ? config_.swiglu_clamp_exp[il]
                : 0.0F;
        DenseMatmulN(l.router, b_norm_, b_router_logits_,
                     config_.num_experts, T, hidden);
        DenseMatmulN(l.routed_down, b_norm_, b_routed_in_, latent, T, hidden);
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
        if (l.gate_exps.type == GgmlType::kQ4_K &&
            l.up_exps.type == GgmlType::kQ4_K &&
            (l.down_exps.type == GgmlType::kQ6_K ||
             l.down_exps.type == GgmlType::kQ4_K)) {
          if (qfn_mmq_q4_K_moe_raw(
                  l.gate_exps.data, b_routed_in_, b_selected_, b_expert_gate_,
                  static_cast<int>(local_ff), static_cast<int>(latent),
                  static_cast<int>(T), static_cast<int>(config_.num_experts),
                  static_cast<int>(used), nullptr) != 0 ||
              qfn_mmq_q4_K_moe_raw(
                  l.up_exps.data, b_routed_in_, b_selected_, b_expert_up_,
                  static_cast<int>(local_ff), static_cast<int>(latent),
                  static_cast<int>(T), static_cast<int>(config_.num_experts),
                  static_cast<int>(used), nullptr) != 0) {
            throw std::runtime_error("batch expert gate/up failed");
          }
          Check(hipStreamSynchronize(nullptr), "batch expert gate/up sync");
          CheckKernel(hy4_swiglu_clamp(
                          b_expert_gate_, b_expert_up_, b_expert_mid_,
                          T * used * local_ff,
                          clamp > 1e-6F
                              ? clamp
                              : std::numeric_limits<float>::infinity()),
                      "batch expert swiglu");
          if (std::getenv("HY4_DUMP_BATCH_EXPERT") != nullptr) {
            DumpBuffer("/tmp/hy4-batch-gate.bin", b_expert_gate_,
                       T * used * local_ff);
            DumpBuffer("/tmp/hy4-batch-mid.bin", b_expert_mid_,
                       T * used * local_ff);
          }
          const int down_rc =
              l.down_exps.type == GgmlType::kQ6_K
                  ? qfn_mmq_q6_K_moe_raw(
                        l.down_exps.data, b_expert_mid_, b_selected_,
                        b_expert_down_, static_cast<int>(latent),
                        static_cast<int>(local_ff),
                        static_cast<int>(T * used),
                        static_cast<int>(config_.num_experts), 1, nullptr)
                  : qfn_mmq_q4_K_moe_raw(
                        l.down_exps.data, b_expert_mid_, b_selected_,
                        b_expert_down_, static_cast<int>(latent),
                        static_cast<int>(local_ff),
                        static_cast<int>(T * used),
                        static_cast<int>(config_.num_experts), 1, nullptr);
          if (down_rc != 0) {
            throw std::runtime_error("batch expert down failed");
          }
          Check(hipStreamSynchronize(nullptr), "batch expert down sync");
          if (std::getenv("HY4_DUMP_BATCH_EXPERT") != nullptr) {
            DumpBuffer("/tmp/hy4-batch-down.bin", b_expert_down_,
                       T * used * latent);
          }
        } else {
          throw std::runtime_error("unsupported batch expert format");
        }
        CheckKernel(hy4_moe_weighted_sum(b_expert_down_, b_router_weights_,
                                         b_moe_latent_, T, used, latent),
                    "batch expert weighted sum");
        if (std::getenv("HY4_DUMP_BATCH_MOE") != nullptr) {
          char path[128];
          std::snprintf(path, sizeof(path), "/tmp/hy4-batch-moe-pre-r%u.bin",
                        rank_);
          DumpBuffer(path, b_moe_latent_, T * latent);
        }
        transport_->AllReduce(b_moe_latent_, T * latent);
        if (std::getenv("HY4_DUMP_BATCH_MOE") != nullptr) {
          char path[128];
          std::snprintf(path, sizeof(path), "/tmp/hy4-batch-moe-post-r%u.bin",
                        rank_);
          DumpBuffer(path, b_moe_latent_, T * latent);
        }
        DenseMatmulN(l.routed_up, b_moe_latent_, b_ffn_out_, hidden, T, latent);
        DenseMatmulN(l.gate_shexp, b_norm_, b_shared_gate_,
                     config_.expert_ff, T, hidden);
        DenseMatmulN(l.up_shexp, b_norm_, b_shared_up_, config_.expert_ff, T,
                     hidden);
        CheckKernel(hy4_swiglu_clamp(
                        b_shared_gate_, b_shared_up_, b_shared_mid_,
                        T * config_.expert_ff,
                        std::numeric_limits<float>::infinity()),
                    "batch shared swiglu");
        DenseMatmulN(l.down_shexp, b_shared_mid_, b_shared_out_, hidden, T,
                     config_.expert_ff);
        CheckKernel(hy4_add_rows(b_ffn_out_, b_shared_out_, T * hidden),
                    "batch shared add");
      }

      CheckKernel(hy4_rms_norm(b_ffn_out_, l.ffn_post_norm.as<float>(),
                               b_norm_, T, hidden, config_.rms_eps),
                  "batch ffn post norm");
      CheckKernel(hy4_hc_post_batch(b_hc_state_, b_norm_, b_hc_post_, hc,
                                    hidden, T, b_hc_next_),
                  "batch hc ffn post");
      std::swap(b_hc_state_, b_hc_next_);
      if (std::getenv("HY4_DUMP_BATCH_LAYERS") != nullptr) {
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

    tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
    if (want_logits) {
      if (const char* dump = std::getenv("HY4_DUMP_LAST")) {
        DumpBuffer(dump, b_hc_state_ +
                             static_cast<std::size_t>(T - 1) * hc * hidden,
                   hc * hidden);
      }
      OutputHead(b_hc_state_ + static_cast<std::size_t>(T - 1) * hc * hidden);
      if (const char* dump = std::getenv("HY4_DUMP_LOGITS")) {
        DumpBuffer(dump, logits_, config_.vocab_size);
      }
    }
  }

  void DenseFfn(const DeviceLayer& l, std::uint32_t il) {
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

  void MoE(const DeviceLayer& l, std::uint32_t il) {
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
    // qfn_mmq hands its stream-keyed scratch back when the call returns; wait
    // before the next call can reuse it.
    Check(hipStreamSynchronize(nullptr), "expert gate/up sync");
    CheckKernel(hy4_swiglu_clamp(expert_gate_, expert_up_, expert_mid_,
                                 used * local_ff,
                                 clamp > 1e-6F
                                     ? clamp
                                     : std::numeric_limits<float>::infinity()),
                "expert swiglu");
    int down_rc = -1;
    if (l.down_exps.type == GgmlType::kQ6_K) {
      down_rc = qfn_mmq_q6_K_moe_raw(
          l.down_exps.data, expert_mid_, selected_, expert_down_,
          static_cast<int>(latent), static_cast<int>(local_ff),
          static_cast<int>(used), static_cast<int>(config_.num_experts), 1,
          nullptr);
    } else if (l.down_exps.type == GgmlType::kQ4_K) {
      down_rc = qfn_mmq_q4_K_moe_raw(
          l.down_exps.data, expert_mid_, selected_, expert_down_,
          static_cast<int>(latent), static_cast<int>(local_ff),
          static_cast<int>(used), static_cast<int>(config_.num_experts), 1,
          nullptr);
    }
    if (down_rc != 0) throw std::runtime_error("expert down projection failed");
    Check(hipStreamSynchronize(nullptr), "expert down sync");
    if (std::getenv("HY4_DUMP_EXPERTS") != nullptr) {
      DumpBuffer("/tmp/hy4-expert-down.bin", expert_down_, used * latent);
      DumpBuffer("/tmp/hy4-expert-mid.bin", expert_mid_, used * local_ff);
    }
    CheckKernel(hy4_moe_weighted_sum(expert_down_, router_weights_,
                                     moe_latent_, 1, used, latent),
                "expert weighted sum");
    transport_->AllReduce(moe_latent_, latent);
    if (const char* p = std::getenv("HY4_DUMP_MOE_LATENT")) {
      DumpBuffer(p, moe_latent_, latent);
    }
    DenseMatvec(l.routed_up, moe_latent_, ffn_out_, hidden, latent);

    DenseMatvec(l.gate_shexp, norm_, shared_gate_, config_.expert_ff, hidden);
    DenseMatvec(l.up_shexp, norm_, shared_up_, config_.expert_ff, hidden);
    CheckKernel(hy4_swiglu_clamp(shared_gate_, shared_up_, shared_mid_,
                                 config_.expert_ff,
                                 std::numeric_limits<float>::infinity()),
                "shared swiglu");
    DenseMatvec(l.down_shexp, shared_mid_, shared_out_, hidden,
                config_.expert_ff);
    if (const char* p = std::getenv("HY4_DUMP_SHARED_OUT")) {
      DumpBuffer(p, shared_out_, hidden);
    }
    CheckKernel(hy4_add_rows(ffn_out_, shared_out_, hidden), "shared add");
    if (const char* p = std::getenv("HY4_DUMP_FFN_SUM")) {
      DumpBuffer(p, ffn_out_, hidden);
    }
  }

  std::string model_path_;
  std::uint32_t rank_{0};
  std::uint32_t world_{1};
  std::uint32_t context_{0};
  std::uint32_t run_layers_{0};
  std::uint32_t pad_gib_{0};
  std::string bootstrap_host_;
  std::uint16_t bootstrap_port_{18517};
  std::unique_ptr<gufo::core::GgufReader> reader_;
  std::optional<hy4::ModelWeights> weights_;
  hy4::Config config_;
  tp::TpPlan plan_;
  std::unique_ptr<hy4::EngramHasher> hasher_;
  std::unique_ptr<hy4::EngramNvmeStore> engram_store_;
  std::unique_ptr<Transport> transport_;
  std::vector<DeviceLayer> layers_;
  std::vector<IndexerState> indexers_;
  std::vector<std::unique_ptr<GpuBuffer>> buffers_;
  std::vector<void*> kv_cache_;
  std::vector<std::int32_t> tokens_;
  std::uint64_t weight_bytes_{0};
  float output_hc_scale_value_{0.0F};

  DeviceTensor token_embd_, output_, output_norm_, output_hc_fn_,
      output_hc_base_, output_hc_scale_;
  float* hc_state_{nullptr};
  float* hc_next_{nullptr};
  float* flat_norm_{nullptr};
  float* hc_mixes_{nullptr};
  float* hc_pre_{nullptr};
  float* hc_post_{nullptr};
  float* cur_{nullptr};
  float* norm_{nullptr};
  float* qr_{nullptr};
  float* qr_norm_{nullptr};
  float* q_{nullptr};
  float* q_nope_{nullptr};
  float* q_pe_{nullptr};
  float* q_abs_{nullptr};
  float* kv_{nullptr};
  float* attn_heads_{nullptr};
  float* attn_out_{nullptr};
  float* attn_gate_{nullptr};
  float* attn_proj_{nullptr};
  float* ffn_out_{nullptr};
  float* router_logits_{nullptr};
  std::int32_t* selected_{nullptr};
  float* router_weights_{nullptr};
  float* routed_in_{nullptr};
  float* expert_gate_{nullptr};
  float* expert_up_{nullptr};
  float* expert_mid_{nullptr};
  float* expert_down_{nullptr};
  float* moe_latent_{nullptr};
  float* shared_gate_{nullptr};
  float* shared_up_{nullptr};
  float* shared_mid_{nullptr};
  float* shared_out_{nullptr};
  float* dense_gate_{nullptr};
  float* dense_up_{nullptr};
  float* dense_mid_{nullptr};
  float* engram_rows_dev_{nullptr};
  float* engram_valid_dev_{nullptr};
  float* engram_kv_dev_{nullptr};
  float* final_{nullptr};
  float* final_norm_{nullptr};
  float* logits_{nullptr};
  float* scores_{nullptr};
  static constexpr std::uint32_t kBatchTokens = 16;
  std::int32_t* b_tokens_{nullptr};
  float* b_hc_state_{nullptr};
  float* b_hc_next_{nullptr};
  float* b_flat_{nullptr};
  float* b_hc_mixes_{nullptr};
  float* b_hc_pre_{nullptr};
  float* b_hc_post_{nullptr};
  float* b_cur_{nullptr};
  float* b_norm_{nullptr};
  float* b_qr_{nullptr};
  float* b_qr_norm_{nullptr};
  float* b_q_{nullptr};
  float* b_q_nope_{nullptr};
  float* b_q_pe_{nullptr};
  float* b_q_abs_{nullptr};
  float* b_kv_{nullptr};
  float* b_attn_heads_{nullptr};
  float* b_attn_proj_{nullptr};
  float* b_attn_gate_{nullptr};
  float* b_attn_out_{nullptr};
  float* b_ffn_out_{nullptr};
  float* b_router_logits_{nullptr};
  std::int32_t* b_selected_{nullptr};
  float* b_router_weights_{nullptr};
  float* b_routed_in_{nullptr};
  float* b_expert_gate_{nullptr};
  float* b_expert_up_{nullptr};
  float* b_expert_mid_{nullptr};
  float* b_expert_down_{nullptr};
  float* b_moe_latent_{nullptr};
  float* b_shared_gate_{nullptr};
  float* b_shared_up_{nullptr};
  float* b_shared_mid_{nullptr};
  float* b_shared_out_{nullptr};
  float* b_dense_gate_{nullptr};
  float* b_dense_up_{nullptr};
  float* b_dense_mid_{nullptr};
  float* b_engram_rows_{nullptr};
  float* b_engram_valid_{nullptr};
  float* b_engram_kv_{nullptr};
  float* b_idx_ik_{nullptr};
  float* b_idx_iv_{nullptr};
  float* b_idx_ig_{nullptr};
  float* b_idx_iq_{nullptr};
  float* b_idx_weights_{nullptr};
  float* b_scores_{nullptr};
  float* idx_ik_{nullptr};
  float* idx_iv_{nullptr};
  float* idx_ig_{nullptr};
  float* idx_iq_{nullptr};
  float* idx_weights_{nullptr};
  float* idx_scores_{nullptr};
  std::int32_t* idx_selected_{nullptr};
  std::uint8_t* idx_used_{nullptr};
  std::int32_t* idx_cells_{nullptr};
};

}  // namespace

int main(int argc, char** argv) {
  std::string model;
  std::string prompt = "你好，请用一句话介绍你自己。";
  std::string bootstrap = "192.168.110.228";
  std::uint32_t rank = 0;
  std::uint32_t world = 1;
  std::uint32_t context = 0;
  std::uint32_t generate = 8;
  std::uint32_t layers = 0;
  std::uint32_t pad_gib = 0;
  std::uint16_t port = 18517;
  bool chat = true;
  bool serve = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing argument");
      return argv[++i];
    };
    if (a == "--model") model = next();
    else if (a == "--prompt") prompt = next();
    else if (a == "--rank") rank = std::stoul(next());
    else if (a == "--world") world = std::stoul(next());
    else if (a == "--ctx") context = std::stoul(next());
    else if (a == "--layers") layers = std::stoul(next());
    else if (a == "--pad-gib") pad_gib = std::stoul(next());
    else if (a == "--generate") generate = std::stoul(next());
    else if (a == "--bootstrap") bootstrap = next();
    else if (a == "--port") port = static_cast<std::uint16_t>(std::stoul(next()));
    else if (a == "--raw") chat = false;
    else if (a == "--serve") serve = true;
    else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  if (model.empty()) {
    std::fprintf(stderr,
                 "usage: %s --model <gguf> [--rank N --world 2 "
                 "--bootstrap HOST] [--ctx N] [--prompt TEXT] [--generate N]\n",
                 argv[0]);
    return 2;
  }
  try {
    Runner runner(model, rank, world, context, layers, pad_gib, bootstrap,
                  port);
    runner.Load();
    std::string error;
    auto tokenizer = gufo::tokenization::QwenTokenizer::CreateFromGguf(
        *runner.reader_for_tokenizer(), &error);
    if (!tokenizer) throw std::runtime_error("tokenizer: " + error);
    std::vector<gufo::tokenization::TokenId> prompt_ids;
    if (chat) {
      const std::string text =
          "<｜hy_start:6124c78e｜>system<｜hy_middle:6124c78e｜>"
          "<｜reasoning_mode:6124c78e｜>reasoning_effort:high"
          "<｜hy_end:6124c78e｜>"
          "<｜hy_start:6124c78e｜>user<｜hy_middle:6124c78e｜>" + prompt +
          "<｜hy_end:6124c78e｜>"
          "<｜hy_start:6124c78e｜>assistant<｜hy_middle:6124c78e｜>"
          "<think:6124c78e>";
      prompt_ids = tokenizer->Encode(text, {});
    } else {
      prompt_ids = tokenizer->Encode(prompt, {});
    }
    auto make_prompt = [&](const std::string& text) {
      if (!chat) return text;
      return std::string(
                 "<｜hy_start:6124c78e｜>system<｜hy_middle:6124c78e｜>"
                 "<｜reasoning_mode:6124c78e｜>reasoning_effort:high"
                 "<｜hy_end:6124c78e｜>"
                 "<｜hy_start:6124c78e｜>user<｜hy_middle:6124c78e｜>") +
             text +
             "<｜hy_end:6124c78e｜>"
             "<｜hy_start:6124c78e｜>assistant<｜hy_middle:6124c78e｜>"
             "<think:6124c78e>";
    };
    auto run_one = [&](const std::string& text,
                       std::vector<gufo::tokenization::TokenId> ids) {
      runner.Reset();
      std::fprintf(stderr, "[hy4] prompt tokens:");
      for (auto id : ids) std::fprintf(stderr, " %u", id);
      std::fprintf(stderr, "\n");
      const auto prefill_start = std::chrono::steady_clock::now();
      if (std::getenv("HY4_SINGLE_PREFILL") != nullptr) {
        for (auto id : ids) runner.Evaluate(static_cast<int>(id), false);
      } else {
        for (std::size_t off = 0; off < ids.size(); off += 16) {
          const std::size_t n = std::min<std::size_t>(16, ids.size() - off);
          std::vector<int> chunk;
          chunk.reserve(n);
          for (std::size_t j = 0; j < n; ++j) {
            chunk.push_back(static_cast<int>(ids[off + j]));
          }
          runner.Prefill(chunk, off + n == ids.size());
        }
      }
      const auto prefill_end = std::chrono::steady_clock::now();
      if (rank == 0) {
        const double ms = std::chrono::duration<double, std::milli>(
                              prefill_end - prefill_start)
                              .count();
        std::fprintf(stderr,
                     "[hy4] prefill %zu tokens in %.1f ms (%.2f tok/s)\n",
                     ids.size(), ms,
                     ms > 0.0 ? ids.size() * 1000.0 / ms : 0.0);
      }
      if (const char* dump = std::getenv("HY4_DUMP_STATE")) {
        runner.DumpState(dump);
      }
      if (rank == 0) {
        runner.PrintFinalStats();
        runner.DebugOutputPipeline();
      }
      std::vector<float> logits = runner.LogitsHost();
      if (rank == 0) {
        const auto best_it = std::max_element(logits.begin(), logits.end());
        const auto best_index =
            static_cast<long long>(best_it - logits.begin());
        std::fprintf(stderr, "[hy4] logits top=%lld value=%.6f\n",
                     best_index, best_it == logits.end() ? 0.0F : *best_it);
        double mean = 0.0, sq = 0.0;
        for (float v : logits) { mean += v; sq += (double)v * v; }
        mean /= logits.size();
        std::fprintf(stderr, "[hy4] logits mean=%.5f rms=%.5f\n", mean,
                     std::sqrt(sq / logits.size()));
        std::fprintf(stderr, "[hy4] logits[0..4]=%.6f %.6f %.6f %.6f %.6f\n",
                     logits[0], logits[1], logits[2], logits[3], logits[4]);
        std::printf("PROMPT %s\nOUTPUT ", text.c_str());
      }
      const auto decode_start = std::chrono::steady_clock::now();
      for (std::uint32_t i = 0; i < generate; ++i) {
        int best = static_cast<int>(
            std::max_element(logits.begin(), logits.end()) - logits.begin());
        if (rank == 0) {
          std::printf("%s",
                      std::string(tokenizer->DecodeTokenCopy(best)).c_str());
          std::fflush(stdout);
        }
        runner.Evaluate(best, false);
        logits = runner.LogitsHost();
      }
      const auto decode_end = std::chrono::steady_clock::now();
      if (rank == 0) {
        const double ms = std::chrono::duration<double, std::milli>(
                              decode_end - decode_start)
                              .count();
        std::fprintf(stderr,
                     "[hy4] decode %u tokens in %.1f ms (%.2f tok/s)\n",
                     generate, ms,
                     ms > 0.0 ? generate * 1000.0 / ms : 0.0);
      }
      if (rank == 0) std::printf("\n");
    };

    if (serve) {
      std::string line;
      while (true) {
        std::vector<int> ids;
        if (rank == 0) {
          if (!std::getline(std::cin, line)) line = "exit";
          if (line == "exit" || line == "quit") {
            ids.clear();
          } else {
            const auto encoded = tokenizer->Encode(make_prompt(line), {});
            ids.assign(encoded.begin(), encoded.end());
          }
        }
        runner.BroadcastTokens(ids);
        if (ids.empty()) break;
        std::vector<gufo::tokenization::TokenId> typed;
        typed.assign(ids.begin(), ids.end());
        run_one(rank == 0 ? line : std::string("<mirror>"), typed);
        if (rank == 0) std::fprintf(stderr, "[hy4] READY\n");
      }
    } else {
      run_one(prompt, prompt_ids);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "hy4: %s\n", e.what());
    return 1;
  }
  return 0;
}
