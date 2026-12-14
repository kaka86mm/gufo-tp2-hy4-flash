#include "src/sched/policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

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
    return PrefillWork{
        .request = index,
        .beside_decoders = true,
        .max_tokens = groups > 1 ? profile.pass_tokens
                                 : BesideDecodersSlice(profile.pass_tokens),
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
    const auto short_peer = std::ranges::find_if(
        queues.prefilling, [&](const PrefillingRequest& request) {
          return Short(request);
        });
    if (short_peer != queues.prefilling.end() &&
        static_cast<std::size_t>(short_peer - queues.prefilling.begin()) != 0) {
      // A runner that cannot stop a prompt mid-way runs all of it: bounding
      // the pass by a unit would leave its prompt unresumable.
      return PrefillWork{
          .request = static_cast<std::size_t>(
              short_peer - queues.prefilling.begin()),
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
