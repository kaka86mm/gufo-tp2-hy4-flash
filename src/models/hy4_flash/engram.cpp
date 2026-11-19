#include "src/models/hy4_flash/engram.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

namespace gufo::models::hy4_flash {
namespace {

constexpr std::int64_t kDead = -1;

}  // namespace

EngramHasher::EngramHasher(const Config& config)
    : enabled_(config.engram_enabled),
      ngram_(config.engram_ngram),
      columns_(config.engram_columns),
      heads_per_ngram_(config.engram_heads_per_ngram),
      modules_(config.engram_ngram == 0
                   ? 0
                   : static_cast<std::uint32_t>(config.engram_multipliers.size() /
                                                config.engram_ngram)),
      pad_id_(config.engram_pad_token_id),
      token_map_(config.engram_token_map),
      multipliers_(config.engram_multipliers),
      offsets_(config.engram_offsets),
      vocab_sizes_(config.engram_vocab_sizes) {
  if (!enabled_ || ngram_ < 2 || columns_ == 0 || modules_ == 0 ||
      token_map_.empty() || pad_id_ >= token_map_.size() ||
      multipliers_.size() != static_cast<std::size_t>(modules_) * ngram_ ||
      offsets_.size() != static_cast<std::size_t>(modules_) * columns_ ||
      offsets_.size() != vocab_sizes_.size()) {
    enabled_ = false;
  }
}

void EngramHasher::HashToken(std::uint32_t module, std::int32_t token,
                             std::span<const std::int32_t> prior,
                             std::uint32_t position, EngramHash* out) const {
  if (out == nullptr) {
    return;
  }
  out->Resize(columns_);
  if (!enabled_ || module >= modules_) {
    return;
  }

  const auto compressed = [&](std::int32_t id) -> std::int64_t {
    if (id < 0 || static_cast<std::size_t>(id) >= token_map_.size()) {
      return kDead;
    }
    return token_map_[static_cast<std::size_t>(id)];
  };

  const std::uint64_t pad = token_map_[pad_id_];
  const bool dead = compressed(token) == kDead;

  const std::uint64_t* multipliers =
      multipliers_.data() + static_cast<std::size_t>(module) * ngram_;
  const std::uint64_t* offsets =
      offsets_.data() + static_cast<std::size_t>(module) * columns_;
  const std::uint64_t* vocab_sizes =
      vocab_sizes_.data() + static_cast<std::size_t>(module) * columns_;

  std::uint64_t tokens[8] = {};
  tokens[0] = dead ? pad : static_cast<std::uint64_t>(compressed(token));
  for (std::uint32_t s = 1; s < ngram_; ++s) {
    std::int64_t value = kDead;
    if (position >= s) {
      if (prior.size() >= s) {
        value = compressed(prior[prior.size() - s]);
      } else if (position - s < prior.size()) {
        value = compressed(prior[static_cast<std::size_t>(position - s)]);
      }
    }
    tokens[s] = value == kDead ? pad : static_cast<std::uint64_t>(value);
  }

  std::uint64_t rolling = tokens[0] * multipliers[0];
  for (std::uint32_t order = 1; order < ngram_; ++order) {
    rolling ^= tokens[order] * multipliers[order];
    for (std::uint32_t head = 0; head < heads_per_ngram_; ++head) {
      const std::uint32_t column = (order - 1) * heads_per_ngram_ + head;
      if (column >= columns_) {
        continue;
      }
      const std::uint64_t prime = vocab_sizes[column];
      const std::uint64_t offset = offsets[column];
      out->ids[column] =
          static_cast<std::int32_t>(rolling % prime + offset);
      out->valid[column] = dead ? 0.0F : 1.0F;
    }
  }
}

void EngramHasher::HashBatch(std::uint32_t module,
                             std::span<const std::int32_t> tokens,
                             std::span<const std::int32_t> history,
                             std::uint32_t first_position,
                             std::vector<EngramHash>* out) const {
  if (out == nullptr) {
    return;
  }
  out->resize(tokens.size());
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    // Build the prior span for this token: history followed by earlier tokens
    // in this batch, keeping only the longest trailing (ngram-1)-token window.
    std::vector<std::int32_t> prior;
    const std::size_t needed = ngram_ == 0 ? 0 : ngram_ - 1;
    const std::size_t preceding = history.size() + i;
    const std::size_t take = std::min(needed, preceding);
    prior.reserve(take);
    for (std::size_t k = preceding - take; k < preceding; ++k) {
      if (k < history.size()) {
        prior.push_back(history[k]);
      } else {
        prior.push_back(tokens[k - history.size()]);
      }
    }
    HashToken(module, tokens[i], prior,
              first_position + static_cast<std::uint32_t>(i), &(*out)[i]);
  }
}

void GatherEngramRows(const EngramTableView& table, const EngramHash& hash,
                      std::vector<float>* out) {
  if (out == nullptr) {
    return;
  }
  const std::size_t columns = hash.ids.size();
  const std::size_t width = table.head_dim;
  out->assign(columns * width, 0.0F);
  if (!table.Valid()) {
    return;
  }
  for (std::size_t column = 0; column < columns; ++column) {
    if (hash.valid[column] == 0.0F || !table.OwnsRow(hash.ids[column])) {
      continue;
    }
    const std::uint8_t* row = table.RowData(hash.ids[column]);
    float* dst = out->data() + column * width;
    for (std::size_t i = 0; i < width; ++i) {
      dst[i] = EngramHasher::Fp8E4M3ToFloat(row[i]);
    }
  }
}

float EngramHasher::Fp8E4M3ToFloat(std::uint8_t value) noexcept {
  const std::uint32_t sign = (value >> 7) & 1U;
  const std::uint32_t exponent = (value >> 3) & 0xFU;
  const std::uint32_t mantissa = value & 0x7U;
  float result = 0.0F;
  if (exponent == 0) {
    result = std::ldexp(static_cast<float>(mantissa), -9);
  } else if (exponent == 0xF && mantissa == 0x7) {
    return std::numeric_limits<float>::quiet_NaN();
  } else {
    result = std::ldexp(1.0F + static_cast<float>(mantissa) / 8.0F,
                        static_cast<int>(exponent) - 7);
  }
  return sign != 0 ? -result : result;
}

}  // namespace gufo::models::hy4_flash
