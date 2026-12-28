#include "src/sched/policy.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "src/sched/prefill_rate.hpp"

using namespace gufo::sched;

namespace {

// An unsplit profile one unit wide, like a runner whose pass is short.
constexpr TextSchedulingProfile kUnit{.pass_tokens = kPrefillUnitTokens};
const Policy kIncremental({.profile = kUnit, .incremental_prefill = true});

template<class Exception, class F>
bool Throws(F&& function) {
  try {
    function();
  } catch (const Exception&) {
    return true;
  }
  return false;
}

PrefillWork Prefill(const Work& work) {
  assert(std::holds_alternative<PrefillWork>(work));
  return std::get<PrefillWork>(work);
}

DecodeWork Decode(const Work& work) {
  assert(std::holds_alternative<DecodeWork>(work));
  return std::get<DecodeWork>(work);
}

void Preconditions() {
  assert(Throws<std::invalid_argument>([] {
    Policy({.profile = kUnit, .incremental_prefill = true, .unit_tokens = 0});
  }));
  assert(Throws<std::invalid_argument>([] { (void)kIncremental.Next({}); }));
}

void LonePromptKeepsFullPasses() {
  const std::vector<PrefillingRequest> prefilling{{.remaining_tokens = 9000}};
  const auto work = Prefill(kIncremental.Next({.prefilling = prefilling}));
  assert(!work.beside_decoders && !work.peer_waiting && !work.max_tokens);
}

void WaitingPeersBoundPrefill() {
  // A short prompt behind a long one bounds the long one's unit.
  const std::vector<PrefillingRequest> short_peer{{.remaining_tokens = 9000},
                                                  {.remaining_tokens = 512}};
  auto work = Prefill(kIncremental.Next({.prefilling = short_peer}));
  assert(work.peer_waiting && work.max_tokens == 512u);

  // A long peer does not; the front request is not its own peer.
  const std::vector<PrefillingRequest> long_peer{{.remaining_tokens = 100},
                                                 {.remaining_tokens = 513}};
  work = Prefill(kIncremental.Next({.prefilling = long_peer}));
  assert(!work.peer_waiting && !work.max_tokens);

  // A pending capture is a waiting peer.
  work =
      Prefill(kIncremental.Next({.prefilling = long_peer, .capturing = true}));
  assert(work.peer_waiting && work.max_tokens == 512u);
}

void DecodersBoundPrefillUntilDue() {
  const std::vector<PrefillingRequest> prefilling{{.remaining_tokens = 9000}};
  std::vector<DecodingRequest> decoding{{.started = true}, {.started = true}};
  auto work = Prefill(
      kIncremental.Next({.prefilling = prefilling, .decoding = decoding}));
  assert(work.beside_decoders && !work.peer_waiting && work.max_tokens == 512u);

  // A due decoder runs before more prefill; only due ones are candidates.
  decoding[1].due = true;
  const auto decode = Decode(
      kIncremental.Next({.prefilling = prefilling, .decoding = decoding}));
  assert(decode.due_only && decode.candidates == 1);
}

void DecodersWithoutPrefill() {
  const std::vector<DecodingRequest> idle{{.started = true}, {.started = true}};
  auto decode = Decode(kIncremental.Next({.decoding = idle}));
  assert(!decode.due_only && decode.candidates == 2);

  const std::vector<DecodingRequest> due{
      {.due = true, .started = true}, {.started = true}, {.due = true}};
  decode = Decode(kIncremental.Next({.decoding = due}));
  assert(decode.due_only && decode.candidates == 2);
}

void FirstBatchAssembles() {
  // New requests forming a batch get one short chunk before due decoders,
  // but only before any of them has produced a token, right after a decode.
  const std::vector<PrefillingRequest> prefilling{{.remaining_tokens = 300}};
  std::vector<DecodingRequest> decoding{{.due = true}};
  const WorkQueues forming{
      .prefilling = prefilling, .decoding = decoding, .forming_batch = true};
  assert(Prefill(kIncremental.Next(forming)).beside_decoders);

  auto queues = forming;
  queues.after_decode = false;
  assert(std::holds_alternative<DecodeWork>(kIncremental.Next(queues)));

  queues = forming;
  queues.forming_batch = false;
  assert(std::holds_alternative<DecodeWork>(kIncremental.Next(queues)));

  const std::vector<PrefillingRequest> long_prompt{{.remaining_tokens = 513}};
  queues = forming;
  queues.prefilling = long_prompt;
  assert(std::holds_alternative<DecodeWork>(kIncremental.Next(queues)));

  decoding[0].started = true;
  assert(std::holds_alternative<DecodeWork>(kIncremental.Next(forming)));
}

void WholePromptRunners() {
  // A runner that cannot resume a prompt mid-way always gets all of it, in
  // one unsplit pass, whatever its profile.
  const Policy whole({.profile = TextSchedulingProfile{.pass_tokens = 4096,
                                                       .max_layer_groups = 8},
                      .unit_tokens = 64});
  const std::vector<PrefillingRequest> prefilling{{.remaining_tokens = 9000},
                                                  {.remaining_tokens = 1}};
  const std::vector<DecodingRequest> decoding{{.started = true}};
  const auto beside =
      Prefill(whole.Next({.prefilling = prefilling, .decoding = decoding}));
  assert(beside.beside_decoders && !beside.max_tokens &&
         beside.layer_groups == 1);
  const auto work = Prefill(whole.Next({.prefilling = prefilling}));
  assert(work.peer_waiting && !work.max_tokens);
}

void CustomUnit() {
  const Policy policy(
      {.profile = kUnit, .incremental_prefill = true, .unit_tokens = 2048});
  const std::vector<PrefillingRequest> prefilling{{.remaining_tokens = 9000},
                                                  {.remaining_tokens = 2048}};
  assert(Prefill(policy.Next({.prefilling = prefilling})).max_tokens == 2048u);
}

void PrefillRateTracksRecentWork() {
  PrefillRate rate;
  assert(!rate.Estimate(4096));
  rate.Observe(255, 100);
  rate.Observe(4096, 0.5);
  assert(!rate.Estimate(4096));
  rate.Observe(4096, 2000);
  assert(rate.Estimate(2048)->count() == 1000);
  for (int i = 0; i < 8; ++i)
    rate.Observe(1000, 100);
  assert(rate.Estimate(2048)->count() == 204.8);
}

void ProfiledPassesSplitByLayers() {
  const Policy policy(
      {.profile = TextSchedulingProfile{.pass_tokens = 4096,
                                        .max_layer_groups = 8,
                                        .max_yield_decode_width = 2},
       .incremental_prefill = true});
  const std::vector<PrefillingRequest> prefilling{{.remaining_tokens = 9000}};
  const std::vector<DecodingRequest> decoding{{.started = true}};
  const WorkQueues queues{.prefilling = prefilling, .decoding = decoding};

  // Uncalibrated: the most groups.
  auto work = Prefill(policy.Next(queues));
  assert(work.beside_decoders && work.max_tokens == 4096u &&
         work.layer_groups == 8);

  // 2.1 s per pass: ceil(2100 / 250) = 9 groups, capped at 8.
  PrefillRate rate;
  rate.Observe(4096, 2100);
  assert(Prefill(policy.Next(queues, rate)).layer_groups == 8);
  // 0.6 s: three groups of at most 250 ms.
  PrefillRate fast;
  fast.Observe(4096, 600);
  assert(Prefill(policy.Next(queues, fast)).layer_groups == 3);
  // Shorter than one target wait: unsplit.
  PrefillRate tiny;
  tiny.Observe(4096, 100);
  assert(Prefill(policy.Next(queues, tiny)).layer_groups == 1);

  // A shorter remainder is a shorter pass, with fewer groups: 1,000 tokens
  // at 2.1 s per 4,096 take about 513 ms, three groups of 250 ms, but get
  // no more than one per 512-token unit: two.
  const std::vector<PrefillingRequest> tail{{.remaining_tokens = 1000}};
  const WorkQueues tail_queues{.prefilling = tail, .decoding = decoding};
  work = Prefill(policy.Next(tail_queues, rate));
  assert(work.max_tokens == 4096u && work.layer_groups == 2);
  // 1,600 tokens take about 820 ms: four groups, the unit count.
  const std::vector<PrefillingRequest> mid{{.remaining_tokens = 1600}};
  assert(Prefill(policy.Next({.prefilling = mid, .decoding = decoding}, rate))
             .layer_groups == 4);
  // A cached continuation's few tokens run unsplit.
  const std::vector<PrefillingRequest> continuation{{.remaining_tokens = 300}};
  assert(Prefill(policy.Next({.prefilling = continuation, .decoding = decoding},
                             rate))
             .layer_groups == 1);
  // Up to one 512-token unit, even a slow pass runs unsplit: 512 tokens at
  // 2 ms each would be five groups.
  PrefillRate slow;
  slow.Observe(4096, 8192);
  const std::vector<PrefillingRequest> budget{{.remaining_tokens = 512}};
  assert(
      Prefill(policy.Next({.prefilling = budget, .decoding = decoding}, slow))
          .layer_groups == 1);
  // Past it, a slow pass gets at most one group per unit: 513 tokens take
  // about 1 s, four target waits, but two units.
  const std::vector<PrefillingRequest> past_budget{{.remaining_tokens = 513}};
  assert(Prefill(policy.Next({.prefilling = past_budget, .decoding = decoding},
                             slow))
             .layer_groups == 2);
  // A slow full pass (8 s) reaches the profile's maximum.
  assert(Prefill(policy.Next(queues, slow)).layer_groups == 8);
  // Uncalibrated, the most groups scale with the remainder: ceil(8 * 1000 /
  // 4096) = 2, and a continuation still runs unsplit.
  assert(Prefill(policy.Next(tail_queues)).layer_groups == 2);
  assert(
      Prefill(policy.Next({.prefilling = continuation, .decoding = decoding}))
          .layer_groups == 1);

  // Alone, or beside a waiting short peer, the profile does not apply: a
  // short peer bounds the long prompt to one unit.
  work = Prefill(policy.Next({.prefilling = prefilling}, fast));
  assert(!work.max_tokens && work.layer_groups == 1);
  const std::vector<PrefillingRequest> short_peer{{.remaining_tokens = 9000},
                                                  {.remaining_tokens = 100}};
  work = Prefill(policy.Next({.prefilling = short_peer}, fast));
  assert(work.max_tokens == 512u && work.layer_groups == 1);
}

void OnePassPeersGoFirst() {
  const Policy policy({.profile = TextSchedulingProfile{.pass_tokens = 4096,
                                                        .max_layer_groups = 8},
                       .incremental_prefill = true});
  const std::vector<DecodingRequest> decoding{{.started = true}};
  PrefillRate rate;
  rate.Observe(4096, 2100);
  // A 12K prompt ahead of two that one pass finishes: the first of those
  // goes, with groups sized for its own 800 tokens (about 410 ms, two).
  const std::vector<PrefillingRequest> burst{{.remaining_tokens = 12000},
                                             {.remaining_tokens = 800},
                                             {.remaining_tokens = 3000}};
  auto work =
      Prefill(policy.Next({.prefilling = burst, .decoding = decoding}, rate));
  assert(work.request == 1 && work.beside_decoders &&
         work.max_tokens == 4096u && work.layer_groups == 2);
  // Exactly one pass still fits; only longer peers keep queue order.
  const std::vector<PrefillingRequest> full{{.remaining_tokens = 9000},
                                            {.remaining_tokens = 4097},
                                            {.remaining_tokens = 4096}};
  assert(Prefill(policy.Next({.prefilling = full, .decoding = decoding}, rate))
             .request == 2);
  const std::vector<PrefillingRequest> longer{{.remaining_tokens = 9000},
                                              {.remaining_tokens = 5000}};
  assert(
      Prefill(policy.Next({.prefilling = longer, .decoding = decoding}, rate))
          .request == 0);
  // Without decoders, or when no peer fits one pass, the front runs.
  assert(Prefill(policy.Next({.prefilling = burst}, rate)).request == 0);
  assert(Prefill(kIncremental.Next({.prefilling = burst, .decoding = decoding}))
             .request == 0);
}

void Step27LoneTokenGoesFirst() {
  const Policy policy({.profile = TextSchedulingProfile{.pass_tokens = 4096,
                                                       .max_layer_groups = 8},
                       .incremental_prefill = true});
  const std::vector<DecodingRequest> decoding{{.started = true}};
  PrefillRate rate;
  rate.Observe(4096, 2100);
  // A prompt one token short of complete is behind two peers and a longer
  // prompt: it goes first, so its last row is not starved every round.
  const std::vector<PrefillingRequest> lone{{.remaining_tokens = 12000},
                                            {.remaining_tokens = 900},
                                            {.remaining_tokens = 1}};
  auto work =
      Prefill(policy.Next({.prefilling = lone, .decoding = decoding}, rate));
  assert(work.request == 2 && work.beside_decoders);
  // The lone token wins even over a shorter peer ahead of it.
  const std::vector<PrefillingRequest> behind{{.remaining_tokens = 800},
                                              {.remaining_tokens = 0}};
  assert(Prefill(policy.Next({.prefilling = behind, .decoding = decoding},
                             rate))
             .request == 1);
  // No lone token: the shortest prompt one pass finishes goes first, also
  // ahead of nearer peers, and a tie keeps queue order.
  const std::vector<PrefillingRequest> shortest{{.remaining_tokens = 12000},
                                                {.remaining_tokens = 3000},
                                                {.remaining_tokens = 400}};
  assert(Prefill(policy.Next({.prefilling = shortest, .decoding = decoding},
                             rate))
             .request == 2);
  const std::vector<PrefillingRequest> tie{{.remaining_tokens = 12000},
                                           {.remaining_tokens = 700},
                                           {.remaining_tokens = 700}};
  assert(
      Prefill(policy.Next({.prefilling = tie, .decoding = decoding}, rate))
          .request == 1);
  // None fits one pass: the front runs.
  const std::vector<PrefillingRequest> long_peers{{.remaining_tokens = 9000},
                                                  {.remaining_tokens = 5000}};
  assert(Prefill(policy.Next({.prefilling = long_peers, .decoding = decoding},
                             rate))
             .request == 0);
  // Without decoders this branch does not apply: a short waiting peer goes
  // first through the lone-prompt path instead, which does not look for a
  // lone token at all.
  assert(Prefill(policy.Next({.prefilling = lone}, rate)).request == 2);
}

void Step27TtftDisablesLoneTokenPriority() {
  setenv("HY4_NO_STEP27_TTFT", "1", 1);
  const Policy policy({.profile = TextSchedulingProfile{.pass_tokens = 4096,
                                                       .max_layer_groups = 8},
                       .incremental_prefill = true});
  const std::vector<DecodingRequest> decoding{{.started = true}};
  const std::vector<PrefillingRequest> lone{{.remaining_tokens = 12000},
                                            {.remaining_tokens = 900},
                                            {.remaining_tokens = 1}};
  // Disabled, the first peer one pass finishes goes, as before Step 27.
  assert(Prefill(policy.Next({.prefilling = lone, .decoding = decoding}))
             .request == 1);
  unsetenv("HY4_NO_STEP27_TTFT");
  assert(Prefill(policy.Next({.prefilling = lone, .decoding = decoding}))
             .request == 2);
}

void RoundsBetweenGroups() {
  const Policy batched(
      {.profile = TextSchedulingProfile{.pass_tokens = 4096,
                                        .max_layer_groups = 4,
                                        .max_yield_decode_width = 2},
       .incremental_prefill = true});
  assert(!batched.BetweenGroups({}));
  const std::vector<DecodingRequest> three(3);
  const auto round = batched.BetweenGroups(three);
  assert(round && round->candidates == 2 && !round->due_only);
  assert(kIncremental.BetweenGroups(three)->candidates == 1);
  const std::vector<DecodingRequest> one(1);
  assert(batched.BetweenGroups(one)->candidates == 1);
}

void Step29MixedSlice() {
  // Beside a resident decoder a pass takes the Step 29 slice (768) instead of
  // the Step 14 one, and the runner's own pass width still caps it.
  const Policy policy({.profile = TextSchedulingProfile{.pass_tokens = 4096},
                       .incremental_prefill = true,
                       .mixed_prefill_decode = true});
  const std::vector<PrefillingRequest> prefilling{{.remaining_tokens = 9000}};
  const std::vector<DecodingRequest> decoding{{.started = true}};
  const WorkQueues queues{.prefilling = prefilling, .decoding = decoding};
  assert(Prefill(policy.Next(queues)).max_tokens == 768u);
  const Policy narrow({.profile = TextSchedulingProfile{.pass_tokens = 512},
                       .incremental_prefill = true,
                       .mixed_prefill_decode = true});
  assert(Prefill(narrow.Next(queues)).max_tokens == 512u);

  // The sub-switch and the master switch restore the legacy 512 slice.
  setenv("HY4_NO_STEP29_MIXED_SCHED", "1", 1);
  assert(Prefill(policy.Next(queues)).max_tokens == 512u);
  unsetenv("HY4_NO_STEP29_MIXED_SCHED");
  setenv("HY4_NO_STEP29", "1", 1);
  assert(Prefill(policy.Next(queues)).max_tokens == 512u);
  unsetenv("HY4_NO_STEP29");
  assert(Prefill(policy.Next(queues)).max_tokens == 768u);

  // /tmp/hy4-prefill-slice overrides the default verbatim: 0 restores the
  // pass-sized budget and a positive value is clamped to the prompt.
  const auto write_slice = [](const char* text) {
    std::FILE* file = std::fopen("/tmp/hy4-prefill-slice", "w");
    assert(file != nullptr);
    std::fputs(text, file);
    std::fclose(file);
  };
  write_slice("0\n");
  assert(Prefill(policy.Next(queues)).max_tokens == 4096u);
  write_slice("300\n");
  assert(Prefill(policy.Next(queues)).max_tokens == 300u);
  std::remove("/tmp/hy4-prefill-slice");
  assert(Prefill(policy.Next(queues)).max_tokens == 768u);
}

void Step45SjfAndElasticTail() {
  const Policy policy({.profile = TextSchedulingProfile{.pass_tokens = 4096},
                       .incremental_prefill = true,
                       .mixed_prefill_decode = true});
  // Without decoders, Step 45 picks the shortest waiting short prompt, not the
  // first one in queue order.
  const std::vector<PrefillingRequest> waiting{{.remaining_tokens = 9000},
                                               {.remaining_tokens = 390},
                                               {.remaining_tokens = 67}};
  auto work = Prefill(policy.Next({.prefilling = waiting}));
  assert(work.request == 2 && work.peer_waiting && work.max_tokens == 512u);
  // Beside decoders, a tail just past the 768-token slice finishes in one
  // pass; one past the 192-token tail keeps the slice.
  const std::vector<DecodingRequest> decoding{{.started = true}};
  const std::vector<PrefillingRequest> tail{{.remaining_tokens = 879}};
  work = Prefill(policy.Next({.prefilling = tail, .decoding = decoding}));
  assert(work.beside_decoders && work.max_tokens == 879u);
  const std::vector<PrefillingRequest> past_tail{{.remaining_tokens = 961}};
  work = Prefill(policy.Next({.prefilling = past_tail, .decoding = decoding}));
  assert(work.beside_decoders && work.max_tokens == 768u);

  // HY4_NO_STEP45_SCHED restores legacy first-short and non-elastic behavior.
  setenv("HY4_NO_STEP45_SCHED", "1", 1);
  work = Prefill(policy.Next({.prefilling = waiting}));
  assert(work.request == 1 && work.peer_waiting && work.max_tokens == 512u);
  work = Prefill(policy.Next({.prefilling = tail, .decoding = decoding}));
  assert(work.beside_decoders && work.max_tokens == 768u);
  unsetenv("HY4_NO_STEP45_SCHED");
  assert(Prefill(policy.Next({.prefilling = waiting})).request == 2);
}

struct ScopedEnvVar {
  std::string name;
  std::optional<std::string> previous;
  ScopedEnvVar(const char* key, const char* value) : name(key) {
    if (const char* old = std::getenv(key)) previous = std::string(old);
    if (value != nullptr)
      setenv(key, value, 1);
    else
      unsetenv(key);
  }
  ~ScopedEnvVar() {
    if (previous)
      setenv(name.c_str(), previous->c_str(), 1);
    else
      unsetenv(name.c_str());
  }
};

struct ScopedTempFile {
  const char* path;
  ~ScopedTempFile() { std::remove(path); }
};

void TestStep46PdPolicy() {
  ScopedTempFile pd_file{"/tmp/hy4-pd-policy"};
  ScopedTempFile slice_file{"/tmp/hy4-prefill-slice"};
  std::remove("/tmp/hy4-pd-policy");
  std::remove("/tmp/hy4-prefill-slice");
  ScopedEnvVar ttl("HY4_TMP_TOGGLE_TTL_MS", "0");
  ScopedEnvVar no_step46("HY4_NO_STEP46", nullptr);
  ScopedEnvVar no_step46_sched("HY4_NO_STEP46_SCHED", nullptr);
  ScopedEnvVar pd_env("HY4_PD_POLICY", nullptr);
  ScopedEnvVar no_tmp("HY4_NO_TMP_TOGGLES", nullptr);
  const Policy policy({.profile = TextSchedulingProfile{.pass_tokens = 4096},
                       .incremental_prefill = true,
                       .mixed_prefill_decode = true});
  const std::vector<PrefillingRequest> prefilling{{.remaining_tokens = 9000}};
  const std::vector<DecodingRequest> decoding{{.started = true}};
  const WorkQueues queues{.prefilling = prefilling, .decoding = decoding};
  const auto slice = [&] { return Prefill(policy.Next(queues)).max_tokens; };
  const auto write = [](const char* path, const char* text) {
    std::FILE* file = std::fopen(path, "w");
    assert(file != nullptr);
    std::fputs(text, file);
    std::fclose(file);
  };

  // Default auto mode keeps the Step 29 768-token mixed slice.
  assert(slice() == 768u);
  write("/tmp/hy4-pd-policy", "decode\n");
  assert(slice() == 512u);
  write("/tmp/hy4-pd-policy", "prefill\n");
  assert(slice() == 1536u);
  write("/tmp/hy4-pd-policy", "  mode=prefill \r\n");
  assert(slice() == 1536u);

  // An explicit /tmp/hy4-prefill-slice always overrides the P/D policy.
  write("/tmp/hy4-prefill-slice", "1024\n");
  assert(slice() == 1024u);
  std::remove("/tmp/hy4-prefill-slice");
  assert(slice() == 1536u);

  // The master Step 46 switch falls back to auto even with a policy file.
  setenv("HY4_NO_STEP46", "1", 1);
  assert(slice() == 768u);
  unsetenv("HY4_NO_STEP46");
  assert(slice() == 1536u);

  // Env var is read live when no valid policy file overrides it.
  std::remove("/tmp/hy4-pd-policy");
  setenv("HY4_PD_POLICY", "decode", 1);
  assert(slice() == 512u);
  setenv("HY4_PD_POLICY", "prefill", 1);
  assert(slice() == 1536u);
  setenv("HY4_PD_POLICY", "bogus", 1);
  assert(slice() == 768u);
  unsetenv("HY4_PD_POLICY");
  assert(slice() == 768u);
}

void InvalidProfiles() {
  // Every runner declares a profile; the default one is empty.
  assert(Throws<std::invalid_argument>(
      [] { Policy({.incremental_prefill = true}); }));
  const TextSchedulingProfile valid{.pass_tokens = 4096, .max_layer_groups = 4};
  // One that cannot resume a prompt mid-way may declare any valid profile.
  Policy({.profile = valid});
  auto zero_pass = valid;
  zero_pass.pass_tokens = 0;
  auto zero_groups = valid;
  zero_groups.max_layer_groups = 0;
  auto zero_width = valid;
  zero_width.max_yield_decode_width = 0;
  for (const auto& profile : {zero_pass, zero_groups, zero_width})
    assert(Throws<std::invalid_argument>(
        [&] { Policy({.profile = profile, .incremental_prefill = true}); }));
}

}  // namespace

int main() {
  setenv("HY4_TMP_TOGGLE_TTL_MS", "0", 1);
  Preconditions();
  LonePromptKeepsFullPasses();
  WaitingPeersBoundPrefill();
  DecodersBoundPrefillUntilDue();
  DecodersWithoutPrefill();
  FirstBatchAssembles();
  WholePromptRunners();
  CustomUnit();
  PrefillRateTracksRecentWork();
  ProfiledPassesSplitByLayers();
  OnePassPeersGoFirst();
  Step27LoneTokenGoesFirst();
  Step27TtftDisablesLoneTokenPriority();
  Step29MixedSlice();
  Step45SjfAndElasticTail();
  TestStep46PdPolicy();
  RoundsBetweenGroups();
  InvalidProfiles();
}
