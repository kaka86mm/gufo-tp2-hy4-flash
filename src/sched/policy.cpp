#include "src/sched/policy.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string_view>

#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

namespace gufo::sched {

Policy::Policy(PolicyOptions options) : options_(options) {
  if (options_.unit_tokens == 0)
    throw std::invalid_argument("prefill unit must be at least one token");
  const auto& profile = options_.profile;
  if (profile.pass_tokens == 0)
    throw std::invalid_argument(
        "text runner declares no scheduling profile "
        "(TextRunnerDescriptor::scheduling)");
  if (profile.max_layer_groups == 0 || profile.max_yield_decode_width == 0)
    throw std::invalid_argument("invalid text scheduling profile");
}

std::size_t Policy::LayerGroups(const PrefillRate& rate,
                                std::size_t remaining_tokens) const {
  const auto& profile = options_.profile;
  // A short remainder, such as a cached continuation, is a short pass: each
  // group adds a decode round to its time to first token. One within a unit
  // runs unsplit.
  if (remaining_tokens <= options_.unit_tokens)
    return 1;
  const std::size_t tokens = std::min(remaining_tokens, profile.pass_tokens);
  const auto pass = rate.Estimate(tokens);
  // Until a lone pass has been measured, assume a full pass needs the most
  // groups.
  const double groups =
      pass ? std::ceil(*pass / PrefillRate::Milliseconds(kTargetDecoderWait))
           : std::ceil(static_cast<double>(profile.max_layer_groups) *
                       static_cast<double>(tokens) /
                       static_cast<double>(profile.pass_tokens));
  // At most one group per unit of these tokens, which is how arXiv
  // 2510.08055 (section 4.4) sizes its groups: every group adds a decode
  // round to the prompt's time to first token. A dense model's full pass
  // saves too little over unit-sized passes to pay for more rounds; a deep
  // pass still gets groups no longer than a unit-sized pass at that depth.
  const std::size_t units =
      (tokens + options_.unit_tokens - 1) / options_.unit_tokens;
  return std::clamp<std::size_t>(static_cast<std::size_t>(groups), 1,
                                 std::min(profile.max_layer_groups, units));
}

std::optional<DecodeWork> Policy::BetweenGroups(
    std::span<const DecodingRequest> decoding) const {
  if (decoding.empty())
    return std::nullopt;
  return DecodeWork{
      .candidates =
          std::min(decoding.size(), options_.profile.max_yield_decode_width)};
}

namespace {

/// Step 46 live P/D policy: auto keeps the mixed default slice, decode narrows
/// it for latency, prefill widens it for prompt throughput.
enum class PdPolicyMode { kAuto, kDecode, kPrefill };

PdPolicyMode ReadPdPolicyMode() noexcept;

/// Prompt tokens one pass may consume while decoders are runnable, for a
/// runner that cannot park inside a pass. A full 4096-row pass holds the
/// device for about four seconds, and every co-resident decoder waits that
/// long. Measured on two 395s, cold 32K prefill against a 54-token request
/// arriving 6 s in: 4096 rows gives 1017 tokens/s and leaves the arrival
/// waiting 4.4 s (7.1 s for the second), 2048 gives 971 and 2.2 s, 1024 gives
/// 872 and 2.0 s, 512 gives 731 and 0.8 s. 1024 is the knee: an arrival waits
/// about two seconds for 14% of prefill, and with five decoders co-resident
/// the same value keeps them at 14.5 tokens/s against 7.9 at 4096.
/// /tmp/hy4-prefill-slice overrides the value live (0 restores the pass-sized
/// budget, which is what a bulk load wants).
bool Step14SchedEnabled() {
  if (const char* v = std::getenv("HY4_NO_STEP14")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (const char* v = std::getenv("HY4_NO_STEP14_SCHED")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step14", "r")) {
    std::fclose(f);
    return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step14-sched", "r")) {
    std::fclose(f);
    return false;
  }
  return true;
}

/// Step 29's mixed scheduling: a pass beside live decoders takes a wider prompt
/// slice so a speculative rider's several rounds still leave prefill fast, and
/// the scheduler gives a long mixed pass a second decode round. HY4_NO_STEP29
/// turns it off live, as HY4_NO_STEP29_MIXED_SCHED and the /tmp/hy4-no-step29*
/// files do. An empty or "0" value leaves it on.
bool Step29MixedSchedEnabled() {
  if (const char* v = std::getenv("HY4_NO_STEP29")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (const char* v = std::getenv("HY4_NO_STEP29_MIXED_SCHED")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step29", "r")) {
    std::fclose(f);
    return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step29-mixed-sched", "r")) {
    std::fclose(f);
    return false;
  }
  return true;
}

std::size_t BesideDecodersSlice(std::size_t pass_tokens) {
  std::size_t default_slice = 1024;
  if (Step14SchedEnabled()) {
    // Step 29 widens the slice a speculative rider rides beside: the rider's
    // extra round costs the prompt a share of a longer pass, not a whole one.
    default_slice = Step29MixedSchedEnabled() ? 768 : 512;
  }
  switch (ReadPdPolicyMode()) {
    case PdPolicyMode::kDecode:
      default_slice = 512;
      break;
    case PdPolicyMode::kPrefill:
      default_slice = 1536;
      break;
    case PdPolicyMode::kAuto:
      break;
  }
  std::size_t slice = std::min<std::size_t>(pass_tokens, default_slice);
  if (std::FILE* file = std::fopen("/tmp/hy4-prefill-slice", "r")) {
    int value = -1;
    if (std::fscanf(file, "%d", &value) == 1 && value >= 0) {
      slice = value == 0 ? pass_tokens
                         : std::min<std::size_t>(pass_tokens,
                                                 static_cast<std::size_t>(value));
    }
    std::fclose(file);
  }
  return slice;
}

/// Step 27: a prompt one pass finishes, or one token short of it, keeps its
/// turn ahead of untouched peers, so a nearly complete prompt never starves
/// behind them. HY4_NO_STEP27 or HY4_NO_STEP27_TTFT turns it off live, as the
/// /tmp/hy4-no-step27 and /tmp/hy4-no-step27-ttft files do.
bool Step27TtftEnabled() {
  const auto off = [](const char* value) {
    return value != nullptr && value[0] != '\0' && value[0] != '0';
  };
  if (off(std::getenv("HY4_NO_STEP27")) ||
      off(std::getenv("HY4_NO_STEP27_TTFT"))) {
    return false;
  }
  if (std::FILE* file = std::fopen("/tmp/hy4-no-step27", "r")) {
    std::fclose(file);
    return false;
  }
  if (std::FILE* file = std::fopen("/tmp/hy4-no-step27-ttft", "r")) {
    std::fclose(file);
    return false;
  }
  return true;
}

bool PolicyTmpEnvTruthy(const char* name) noexcept {
  const char* value = std::getenv(name);
  return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
}

std::int64_t PolicyParseTmpTtlMs() noexcept {
  const char* raw = std::getenv("HY4_TMP_TOGGLE_TTL_MS");
  if (raw == nullptr || raw[0] == '\0') return 500;
  char* end = nullptr;
  const long long parsed = std::strtoll(raw, &end, 10);
  if (end == raw || end == nullptr || *end != '\0') return 500;
  if (parsed < 0) return 0;
  return static_cast<std::int64_t>(parsed);
}

bool PolicyTmpTogglesDisabled() noexcept {
  static const bool disabled = PolicyTmpEnvTruthy("HY4_NO_TMP_TOGGLES");
  return disabled;
}

std::int64_t PolicyTmpTtlMs() noexcept {
  static const std::int64_t ttl = PolicyParseTmpTtlMs();
  return ttl;
}

bool PolicyRawTmpToggleExists(const char* path) noexcept {
  if (path == nullptr || path[0] == '\0') return false;
#if defined(_WIN32)
  return ::_access(path, 0) == 0;
#else
  return ::access(path, F_OK) == 0;
#endif
}

bool PolicyTmpToggleExists(const char* path) noexcept {
  if (PolicyTmpTogglesDisabled() || path == nullptr || path[0] == '\0')
    return false;
  const std::int64_t ttl_ms = PolicyTmpTtlMs();
  if (ttl_ms <= 0) return PolicyRawTmpToggleExists(path);
  const std::size_t length = std::strlen(path);
  if (length >= 128) return PolicyRawTmpToggleExists(path);

  struct Entry {
    char key[128];
    std::uint64_t hash;
    std::chrono::steady_clock::time_point checked_at;
    bool exists;
    bool used;
  };
  constexpr std::size_t kSlots = 64;
  static thread_local Entry cache[kSlots] = {};

  std::uint64_t hash = 14695981039346656037ULL;
  for (std::size_t i = 0; i < length; ++i) {
    hash ^= static_cast<unsigned char>(path[i]);
    hash *= 1099511628211ULL;
  }
  const auto now = std::chrono::steady_clock::now();
  const std::size_t start = static_cast<std::size_t>(hash) & (kSlots - 1);
  for (std::size_t probe = 0; probe < kSlots; ++probe) {
    Entry& entry = cache[(start + probe) & (kSlots - 1)];
    if (!entry.used) {
      const bool exists = PolicyRawTmpToggleExists(path);
      entry.hash = hash;
      std::memcpy(entry.key, path, length + 1);
      entry.checked_at = now;
      entry.exists = exists;
      entry.used = true;
      return exists;
    }
    if (entry.hash == hash && std::strncmp(entry.key, path, 128) == 0) {
      if (now - entry.checked_at < std::chrono::milliseconds(ttl_ms)) {
        return entry.exists;
      }
      const bool exists = PolicyRawTmpToggleExists(path);
      entry.checked_at = now;
      entry.exists = exists;
      return exists;
    }
  }
  return PolicyRawTmpToggleExists(path);
}

/// Step 45: true shortest-job-first prompt choice without decoders, elastic
/// tail absorption beside decoders, and the scheduler's small-request bypasses.
/// HY4_NO_STEP45 or HY4_NO_STEP45_SCHED turns it off live, as the matching
/// /tmp files do. An empty or "0" value leaves it on.
bool Step45SchedEnabled() {
  const auto off = [](const char* value) {
    return value != nullptr && value[0] != '\0' && value[0] != '0';
  };
  if (off(std::getenv("HY4_NO_STEP45")) ||
      off(std::getenv("HY4_NO_STEP45_SCHED"))) {
    return false;
  }
  return !PolicyTmpToggleExists("/tmp/hy4-no-step45") &&
         !PolicyTmpToggleExists("/tmp/hy4-no-step45-sched");
}

/// Step 46: live P/D policy modes (auto, decode, prefill).
/// HY4_NO_STEP46 or HY4_NO_STEP46_SCHED turns it off live, as the matching
/// /tmp files do. An empty or "0" value leaves it on.
bool Step46SchedEnabled() {
  const auto off = [](const char* value) {
    return value != nullptr && value[0] != '\0' && value[0] != '0';
  };
  if (off(std::getenv("HY4_NO_STEP46")) ||
      off(std::getenv("HY4_NO_STEP46_SCHED"))) {
    return false;
  }
  return !PolicyTmpToggleExists("/tmp/hy4-no-step46") &&
         !PolicyTmpToggleExists("/tmp/hy4-no-step46-sched");
}

std::optional<PdPolicyMode> ParsePdPolicyToken(const char* text) noexcept {
  if (text == nullptr) return std::nullopt;
  const char* begin = text;
  while (*begin != '\0' && static_cast<unsigned char>(*begin) <= ' ') ++begin;
  const char* end = begin;
  while (*end != '\0' && static_cast<unsigned char>(*end) > ' ') ++end;
  std::string_view token(begin, static_cast<std::size_t>(end - begin));
  constexpr std::string_view kPrefix = "mode=";
  if (token.size() >= kPrefix.size() &&
      token.substr(0, kPrefix.size()) == kPrefix) {
    token.remove_prefix(kPrefix.size());
  }
  if (token == "auto") return PdPolicyMode::kAuto;
  if (token == "decode") return PdPolicyMode::kDecode;
  if (token == "prefill") return PdPolicyMode::kPrefill;
  return std::nullopt;
}

std::optional<PdPolicyMode> ReadPdPolicyFileMode() noexcept {
  if (PolicyTmpTogglesDisabled()) return std::nullopt;
  struct Cache {
    bool used{false};
    std::chrono::steady_clock::time_point checked_at{};
    std::optional<PdPolicyMode> mode;
  };
  static thread_local Cache cache;
  const auto now = std::chrono::steady_clock::now();
  const std::int64_t ttl_ms = PolicyTmpTtlMs();
  if (ttl_ms > 0 && cache.used &&
      now - cache.checked_at < std::chrono::milliseconds(ttl_ms)) {
    return cache.mode;
  }
  std::optional<PdPolicyMode> parsed;
  if (std::FILE* file = std::fopen("/tmp/hy4-pd-policy", "r")) {
    char buffer[128] = {};
    if (std::fgets(buffer, sizeof(buffer), file) != nullptr) {
      parsed = ParsePdPolicyToken(buffer);
    }
    std::fclose(file);
  }
  if (ttl_ms > 0) {
    cache.used = true;
    cache.checked_at = now;
    cache.mode = parsed;
  }
  return parsed;
}

PdPolicyMode ReadPdPolicyMode() noexcept {
  if (!Step46SchedEnabled()) return PdPolicyMode::kAuto;
  if (const auto file_mode = ReadPdPolicyFileMode()) return *file_mode;
  if (const char* env = std::getenv("HY4_PD_POLICY")) {
    if (const auto env_mode = ParsePdPolicyToken(env)) return *env_mode;
  }
  return PdPolicyMode::kAuto;
}

bool PrefillSliceForcedOrStep7Off() {
  if (const char* v = std::getenv("HY4_NO_STEP7")) {
    if (v[0] != '\0' && v[0] != '0') return true;
  }
  if (std::FILE* file = std::fopen("/tmp/hy4-no-step7", "r")) {
    std::fclose(file);
    return true;
  }
  if (std::FILE* file = std::fopen("/tmp/hy4-prefill-slice", "r")) {
    std::fclose(file);
    return true;
  }
  return false;
}

}  // namespace

Work Policy::Next(const WorkQueues& queues, const PrefillRate& rate) const {
  if (queues.prefilling.empty() && queues.decoding.empty())
    throw std::invalid_argument("work decision requires a resident request");

  const auto due = std::ranges::count_if(
      queues.decoding,
      [](const DecodingRequest& request) { return request.due; });
  // Give simultaneous new requests one bounded chunk to form their first
  // batch. Once decoding starts, every due decoder runs before more prefill.
  const bool assemble_initial_batch =
      queues.forming_batch && queues.after_decode &&
      !queues.prefilling.empty() && Short(queues.prefilling.front()) &&
      std::ranges::none_of(queues.decoding, &DecodingRequest::started);
  // A mixed pass advances a prompt and the due decoders together, so it is
  // preferred over a decode round while both are resident; a host that cannot
  // ride them takes the round instead, because a prefill here would starve
  // them.
  if (!queues.prefilling.empty() && !queues.decoding.empty() &&
      (due == 0 || assemble_initial_batch ||
       options_.mixed_prefill_decode)) {
    // A runner that cannot stop a prompt mid-way runs all of it.
    if (!options_.incremental_prefill)
      return PrefillWork{.beside_decoders = true};
    // The runner keeps its efficient pass width and splits the pass by
    // layers, so decoders wait for one group, not one pass. Full passes would
    // make a prompt that one pass finishes wait a whole pass of each longer
    // peer per turn; one of them goes first, and a longer prompt waits at most
    // one pass per such peer.
    const auto& profile = options_.profile;
    // Step 27: an almost complete prompt goes first, then the shortest prompt
    // one pass finishes. Both are one pass, so neither delays the peers it
    // passes by more than that pass, and no prompt that only needs a single
    // row waits behind every untouched peer.
    std::size_t index = 0;
    if (Step27TtftEnabled()) {
      const auto lone_token = std::ranges::find_if(
          queues.prefilling, [](const PrefillingRequest& request) {
            return request.remaining_tokens <= 1;
          });
      if (lone_token != queues.prefilling.end()) {
        index = static_cast<std::size_t>(lone_token -
                                         queues.prefilling.begin());
      } else {
        std::optional<std::size_t> shortest;
        for (std::size_t candidate = 0; candidate < queues.prefilling.size();
             ++candidate) {
          const auto remaining = queues.prefilling[candidate].remaining_tokens;
          if (remaining > profile.pass_tokens) continue;
          // Strictly smaller, so a tie keeps the earliest queue index.
          if (!shortest || remaining <
                               queues.prefilling[*shortest].remaining_tokens) {
            shortest = candidate;
          }
        }
        index = shortest.value_or(0);
      }
    } else {
      const auto fits = std::ranges::find_if(
          queues.prefilling, [&](const PrefillingRequest& request) {
            return request.remaining_tokens <= profile.pass_tokens;
          });
      index = fits == queues.prefilling.end()
                  ? 0
                  : static_cast<std::size_t>(fits -
                                            queues.prefilling.begin());
    }
    // With layer groups the pass stops between layers; without them the only
    // way to give decoders a turn is a shorter pass.
    const std::size_t groups =
        LayerGroups(rate, queues.prefilling[index].remaining_tokens);
    const std::size_t slice = BesideDecodersSlice(profile.pass_tokens);
    const std::size_t rem = queues.prefilling[index].remaining_tokens;
    // Step 45: a tail just past the slice is absorbed into one pass so a
    // prompt like 879 tokens finishes instead of splitting 768 + 111.
    const bool elastic_tail =
        Step45SchedEnabled() && rem > slice && rem <= slice + 192 &&
        rem <= profile.pass_tokens;
    return PrefillWork{
        .request = index,
        .beside_decoders = true,
        .max_tokens = groups > 1
                          ? profile.pass_tokens
                          : (elastic_tail ? rem : slice),
        .layer_groups = groups};
  }

  if (!queues.decoding.empty()) {
    return DecodeWork{.candidates = due != 0 ? static_cast<std::size_t>(due)
                                             : queues.decoding.size(),
                      .due_only = due != 0};
  }

  // No decoder is runnable: serve the shortest waiting prompt, not the front.
  // Without this the front request takes every unit and a chat question that
  // arrived behind it waits for the whole upload: measured at 4.4 s of queue
  // time for a 54-token prompt behind a 128K prefill, even with a 512-token
  // unit. One unit finishes a short prompt, and the long one continues after.
  {
    std::size_t short_index = 0;
    bool found = false;
    if (Step45SchedEnabled()) {
      // Step 45: true shortest-job-first among the waiting short prompts, so
      // a 67-token prompt behind a 390-token one goes first. Strictly smaller
      // keeps the earliest queue index on a tie.
      std::optional<std::size_t> best;
      for (std::size_t candidate = 0; candidate < queues.prefilling.size();
           ++candidate) {
        if (!Short(queues.prefilling[candidate])) continue;
        if (!best || queues.prefilling[candidate].remaining_tokens <
                         queues.prefilling[*best].remaining_tokens) {
          best = candidate;
        }
      }
      if (best) {
        short_index = *best;
        found = short_index != 0;
      }
    } else {
      const auto short_peer = std::ranges::find_if(
          queues.prefilling, [&](const PrefillingRequest& request) {
            return Short(request);
          });
      if (short_peer != queues.prefilling.end()) {
        short_index = static_cast<std::size_t>(short_peer -
                                               queues.prefilling.begin());
        found = short_index != 0;
      }
    }
    if (found) {
      // A runner that cannot stop a prompt mid-way runs all of it: bounding
      // the pass by a unit would leave its prompt unresumable.
      return PrefillWork{
          .request = short_index,
          .peer_waiting = true,
          .max_tokens = options_.incremental_prefill
                            ? std::optional<std::size_t>(options_.unit_tokens)
                            : std::nullopt,
          .layer_groups = 1};
    }
  }

  // Bound work for short waiting prefills and captures as well as decoders.
  // Long prefills alone retain the model's efficient chunk size.
  const bool peer_waiting =
      queues.capturing ||
      std::any_of(queues.prefilling.begin() + 1, queues.prefilling.end(),
                  [&](const auto& peer) { return Short(peer); });
  // A pass no shorter than the runner's own width holds the device for about
  // four seconds, and an arrival waits that long before it can be seen: with a
  // free session, a 54-token question landed 3.6-4.4 s of queue time behind a
  // 128K prefill. Slice every pass while an arrival is possible, and keep the
  // wide pass only when nothing can join (#470 still chooses it there).
  std::optional<std::size_t> max_tokens;
  if (options_.incremental_prefill && peer_waiting)
    max_tokens = options_.unit_tokens;
  else if (options_.incremental_prefill && queues.admission_open &&
           PrefillSliceForcedOrStep7Off())
    max_tokens = BesideDecodersSlice(options_.profile.pass_tokens);
  return PrefillWork{.peer_waiting = peer_waiting, .max_tokens = max_tokens};
}

}  // namespace gufo::sched
