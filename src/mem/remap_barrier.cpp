#include "src/mem/remap_barrier.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <new>
#include <span>
#include <thread>

namespace gufo::mem {
namespace {

using Clock = std::chrono::steady_clock;

struct ThreadHold {
  std::thread::id thread;
  int depth{0};
  std::int64_t until{0};
};

struct State {
  std::atomic<std::uint64_t> epoch{1};
  std::atomic<std::uint64_t> clean{0};
  std::atomic<std::uint64_t> notes{0};
  std::atomic<std::uint64_t> answered{0};
  std::atomic<std::int64_t> open{0};
  std::atomic<std::uint64_t> entered{0};
  std::array<ThreadHold, RemapBarrier::kHolders> holds{};
  std::size_t holding{0};
  std::thread::id settler{};
  std::atomic<std::size_t> holders{0};
  std::atomic<std::int64_t> gate_until{0};
  std::atomic<void (*)() noexcept> drain{nullptr};
  std::atomic<bool (*)() noexcept> flush{nullptr};
  std::atomic<std::uint64_t> settles{0}, unquiet{0}, micros{0}, unflushed{0};
  std::mutex settle_mutex;
  std::mutex gate_mutex;
  std::condition_variable gate;
};

thread_local bool may_hold = false;

State& Shared() {
  alignas(State) static std::byte storage[sizeof(State)];
  static State* const state = new (storage) State();
  return *state;
}

std::span<ThreadHold> Holds(State& s) {
  return std::span(s.holds).first(s.holding);
}
std::span<const ThreadHold> Holds(const State& s) {
  return std::span(s.holds).first(s.holding);
}

template<typename Drop>
void DropHolds(State& s, Drop drop) {
  const auto held = Holds(s);
  s.holding = static_cast<std::size_t>(
      std::remove_if(held.begin(), held.end(), drop) - held.begin());
}

std::int64_t NowNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             Clock::now().time_since_epoch())
      .count();
}

std::int64_t GateEndLocked(const State& s, std::thread::id me,
                           std::int64_t now) {
  bool mine = false;
  std::int64_t others = 0, settle = 0;
  for (const auto& hold : Holds(s)) {
    if (hold.until <= now)
      continue;
    if (hold.thread == me) {
      mine = true;
    } else {
      others = std::max(others, hold.until);
      if (hold.thread == s.settler)
        settle = hold.until;
    }
  }
  return mine ? settle : others;
}

bool Gated(State& s) {
  if (s.holders.load(std::memory_order_acquire) == 0)
    return false;
  const auto now = NowNs();
  if (now >= s.gate_until.load(std::memory_order_acquire))
    return false;
  const std::lock_guard lock(s.gate_mutex);
  return GateEndLocked(s, std::this_thread::get_id(), now) > now;
}

bool BeginHold(State& s, int depth, bool settle) {
  const auto me = std::this_thread::get_id();
  std::unique_lock lock(s.gate_mutex);
  std::int64_t now = 0;
  ThreadHold* mine = nullptr;
  for (;;) {
    now = NowNs();
    DropHolds(s, [&](const ThreadHold& hold) { return hold.until <= now; });
    const auto held = Holds(s);
    const auto found =
        std::find_if(held.begin(), held.end(),
                     [&](const ThreadHold& hold) { return hold.thread == me; });
    if (found != held.end()) {
      mine = &*found;
      break;
    }
    if (s.holding < s.holds.size())
      break;
    const auto earliest = std::min_element(
        held.begin(), held.end(), [](const ThreadHold& a, const ThreadHold& b) {
          return a.until < b.until;
        });
    s.gate.wait_until(
        lock, Clock::time_point(std::chrono::nanoseconds(earliest->until)));
  }
  const auto until =
      now + std::chrono::nanoseconds(RemapBarrier::kHoldLimit).count();
  const bool first = mine == nullptr;
  if (first) {
    mine = &s.holds[s.holding++];
    *mine = ThreadHold{me, 0, until};
  }
  mine->depth += depth;
  mine->until = until;
  if (settle)
    s.settler = me;
  may_hold = true;
  if (until > s.gate_until.load(std::memory_order_relaxed))
    s.gate_until.store(until, std::memory_order_release);
  s.holders.store(s.holding, std::memory_order_release);
  return first;
}

void EndHold(State& s) {
  const auto me = std::this_thread::get_id();
  {
    const std::lock_guard lock(s.gate_mutex);
    DropHolds(s, [&](const ThreadHold& hold) { return hold.thread == me; });
    if (s.settler == me)
      s.settler = {};
    s.holders.store(s.holding, std::memory_order_release);
  }
  may_hold = false;
  s.gate.notify_all();
}

void WaitForOthers(const State& s, std::chrono::milliseconds patience) {
  const auto end = Clock::now() + patience;
  while (s.open.load(std::memory_order_acquire) > 0 && Clock::now() < end)
    std::this_thread::yield();
}

void SpinFor(std::chrono::microseconds time) {
  const auto end = Clock::now() + time;
  while (Clock::now() < end)
    std::this_thread::yield();
}

}  // namespace

std::uint64_t RemapBarrier::Stamp() noexcept {
  return Shared().epoch.load(std::memory_order_acquire);
}

bool RemapBarrier::Clean(std::uint64_t stamp) noexcept {
  return stamp <= Shared().clean.load(std::memory_order_acquire);
}

void RemapBarrier::NoteRemap() noexcept {
  Shared().notes.fetch_add(1, std::memory_order_acq_rel);
}

bool RemapBarrier::Pending() noexcept {
  const auto& s = Shared();
  return s.notes.load(std::memory_order_acquire) >
         s.answered.load(std::memory_order_acquire);
}

void RemapBarrier::Enter() noexcept {
  auto& s = Shared();
  const auto me = std::this_thread::get_id();
  for (;;) {
    if (Gated(s)) {
      std::unique_lock lock(s.gate_mutex);
      for (auto now = NowNs();; now = NowNs()) {
        const auto end = GateEndLocked(s, me, now);
        if (end <= now)
          break;
        s.gate.wait_until(lock,
                          Clock::time_point(std::chrono::nanoseconds(end)));
      }
    }
    s.open.fetch_add(1, std::memory_order_acq_rel);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!Gated(s))
      break;
    s.open.fetch_sub(1, std::memory_order_acq_rel);
  }
  s.entered.fetch_add(1, std::memory_order_acq_rel);
}

void RemapBarrier::Hold() noexcept {
  auto& s = Shared();
  if (!BeginHold(s, 1, false))
    return;
  std::atomic_thread_fence(std::memory_order_seq_cst);
  WaitForOthers(s, std::chrono::milliseconds(2));
}

void RemapBarrier::Release() noexcept {
  auto& s = Shared();
  const auto me = std::this_thread::get_id();
  {
    const std::lock_guard lock(s.gate_mutex);
    const auto held = Holds(s);
    const auto it =
        std::find_if(held.begin(), held.end(),
                     [&](const ThreadHold& hold) { return hold.thread == me; });
    if (it == held.end())
      return;
    if (it->depth > 1) {
      --it->depth;
      return;
    }
  }
  EndHold(s);
}

void RemapBarrier::ReleaseAll() noexcept {
  if (may_hold)
    EndHold(Shared());
}

void RemapBarrier::Leave() noexcept {
  Shared().open.fetch_sub(1, std::memory_order_acq_rel);
}

void RemapBarrier::SetDeviceDrain(void (*drain)() noexcept) noexcept {
  Shared().drain.store(drain, std::memory_order_release);
}

void RemapBarrier::SetTranslationFlush(bool (*flush)() noexcept) noexcept {
  Shared().flush.store(flush, std::memory_order_release);
}

RemapBarrier::Counts RemapBarrier::Stats() noexcept {
  const auto& s = Shared();
  return {s.settles.load(std::memory_order_relaxed),
          s.unquiet.load(std::memory_order_relaxed),
          s.micros.load(std::memory_order_relaxed),
          s.unflushed.load(std::memory_order_relaxed)};
}

bool RemapBarrier::Settle() noexcept {
  using std::chrono::microseconds;
  auto& s = Shared();
  const std::lock_guard settle_lock(s.settle_mutex);
  (void)BeginHold(s, 0, true);
  std::atomic_thread_fence(std::memory_order_seq_cst);
  const auto covered = s.epoch.fetch_add(1, std::memory_order_acq_rel);
  const auto noted = s.notes.load(std::memory_order_acquire);
  const auto flush = s.flush.load(std::memory_order_acquire);
  const auto start = Clock::now();
  const auto deadline = start + std::chrono::milliseconds(20);
  bool quiet = false;
  for (;;) {
    WaitForOthers(s, std::chrono::milliseconds(2));
    const auto mark = s.entered.load(std::memory_order_acquire);
    const auto drain = s.drain.load(std::memory_order_acquire);
    if (drain)
      drain();
    if (!flush)
      SpinFor(microseconds(kIdleMicros));
    const auto before = Clock::now();
    if (drain)
      drain();
    quiet = Clock::now() - before < microseconds(100) &&
            s.entered.load(std::memory_order_acquire) == mark &&
            s.open.load(std::memory_order_acquire) <= 0;
    if (quiet || Clock::now() >= deadline)
      break;
  }
  bool flushed = true;
  if (flush) {
    flushed = flush();
    for (int attempt = 1; !flushed && attempt < kFlushAttempts; ++attempt) {
      SpinFor(std::chrono::milliseconds(1));
      flushed = flush();
    }
  }
  s.settles.fetch_add(1, std::memory_order_relaxed);
  if (!quiet)
    s.unquiet.fetch_add(1, std::memory_order_relaxed);
  if (!flushed)
    s.unflushed.fetch_add(1, std::memory_order_relaxed);
  s.micros.fetch_add(
      static_cast<std::uint64_t>(
          std::chrono::duration_cast<microseconds>(Clock::now() - start)
              .count()),
      std::memory_order_relaxed);
  if (flushed) {
    s.clean.store(covered, std::memory_order_release);
    s.answered.store(noted, std::memory_order_release);
  }
  EndHold(s);
  return flushed;
}

}  // namespace gufo::mem
