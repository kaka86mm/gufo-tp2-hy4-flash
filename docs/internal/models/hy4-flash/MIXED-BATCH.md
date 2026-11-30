# Mixed batching: one pass that carries a prefill slice and decode rows

Status: groundwork landed and verified, the scheduler call is not.

## The problem it solves

A prefill slice and the decode rows of other sessions want the same pass. Today
they take turns: the scheduler caps a prefill at 1024 rows so the decoders are
not starved, which costs 14 % of prefill throughput and still leaves the
decoders at 14.5 tok/s instead of their 40 tok/s single-stream rate (measured,
see BENCHMARKS.md: slice 4096 → 7.9 tok/s decoders and 917 tok/s prefill;
slice 1024 → 14.5 and 872-876). Removing either half costs the other one.

The engine already knows how to run several sessions in one pass: batched
decode goes through `PrefillBatchRows`, which takes a (state index, position)
per row. What is missing is a scheduler that asks for such a pass, and one
control instruction that carries it.

## What is already in place (verified, behaviour-neutral)

| commit | what |
|---|---|
| `85095a57` | a batch row carries its own position (`TpBatchMember::position`, zero = the state's token count); it rides in `TpInstruction::offset`, so the agreement digest covers it — two ranks that place a row differently fail loudly instead of computing different states |
| `77ec5038` | one engine primitive: `PrefillBatchRows` does the drafter's tap bookkeeping per state and takes `need_full_logits`; `PrefillBatch` keeps its batched-decode contract by delegating to it. The hy4 runner's `AdvanceBatch` gathers the states a batch names and routes to `PrefillBatchRows` whenever one state repeats |

Verified on `b26-189bca3b`: greedy hash `6f6094b2c58153a6`, decode 40.2,
conc 6 137.3, 49/49 harness checks.

## The remaining change

### 1. Runner (`src/ext/text.hpp`, `src/models/hy4_flash/runner.cpp`)

```cpp
/// One pass that advances `prefill` by `rows` prompt tokens at `offset` and
/// produces the next token for each greedy decoder.
virtual TextPrefillStep PrefillBesideDecode(
    TextRunnerState& prefill, std::span<const TextRunnerToken> prompt,
    std::uint32_t offset, std::uint32_t rows,
    std::span<TextMixedDecode> decoders);
```

The hy4 implementation is short because both halves exist:

1. Rows: `rows` prompt tokens of `prefill` at `offset .. offset+rows-1`
   (state index 0), then each decoder's pending token at its own position.
2. One `engine_->PrefillBatchRows(...)`; `argmax` has one entry per row.
3. `prefill`: `set_position(position + rows)`; `consumed_tokens = rows`;
   no logits, so the scheduler must **not** route the prompt's last slice
   through this call — the final slice stays a plain `Prefill(..., want_logits)`.
4. Each decoder: the `accepted == 0` branch of `RunDecodeBatch`'s bookkeeping
   (runner.cpp ~1135-1195): `corrected = argmax[row]`, selection + piece,
   stop token check, `set_pending(corrected)`, `set_position(base + 1)`,
   `mark_valid()`. Call `engine_->PrepareBatchSpecState(state, 1)` per decoder
   first, and `engine_->Drain(...)` at the end, as `DecodeBatch` does.

Base `TextModelRunner` returns a step marked unsupported so rank 0 falls back
to two calls.

### 2. Protocol (`src/cli/serve/tp_control.hpp`, `tp_executor.cpp`)

New op `kPrefillBesideDecode`: `state` = the prefill session, `offset` = its
first row's position, `count` = rows, `batch` = one member per decoder
(`state`, `token` = its pending token). Rank 1 slices the same prompt from
`request.prompt.subspan(instruction.prompt_size)` as `kPrefill` does
(tp_executor.cpp ~2908) and calls the same runner method.

Replies stay per request, as today: one response per decoder member, carrying
the produced token. The prefill request's own progress is known to rank 0
locally (`rows`), so it needs no response — rank 0's mirror returns the step
after the batch's replies arrive.

Digest: extend `DigestTpCall` for the new op to cover the prefill state,
offset, count, and every member's (state, token) — the batch digest already
covers members, keep it.

### 3. Scheduler (`src/cli/serve/text_generation_scheduler.cpp`)

Where `StepPrefill` picks a budget (`BesideDecodersSlice`, policy.cpp
~131-175): when the slice switch is on, at least one decoder is due and
greedy, and the prefill has more than `rows` tokens left, emit the mixed call
instead of a prefill-only pass. The decoders must be **greedy**
(`sampling.temperature == 0`, no constraints, no drafts): their token comes
from `argmax`, which a sampler cannot reproduce. Everything else keeps the
current path, so the switch failing open is the existing behaviour.

Two hard constraints found in the code:

- `kMaxBatchVerifyRows` (64) bounds the speculative verify rows, not this
  path — a plain `PrefillChunk` pass already takes 1024 rows, so a mixed pass
  of 1024 + 6 rows is within what the engine does today.
- The final prompt slice must not go through this call: it needs logits
  (`want_logits`), which the mixed pass does not produce.

## Expected result, and how to accept it

Decoders run at their own rate while a prefill is in flight, and the prefill
runs at its full 1009-1024 tok/s: the two stop competing for the pass.

Acceptance, per restart, in this order:

1. `verify-harness-b7.py` → 0 failures.
2. Greedy hash on the 4096-token prompt → `6f6094b2c58153a6`.
3. Switch off: decode 40.2, conc 6 137.3 (b26 numbers, unchanged by the code).
4. Switch on: 5 decoders + a cold 128K prefill → decoders ≥ 25 tok/s (from
   14.5) and prefill ≥ 1000 tok/s (from 876), with the same hash.

## Where the numbers in this repo came from

All measured on the pair (gu22m rank 0, gu44 rank 1), greedy, `HY4_THINK=off`,
6 × 512K session pool. Slice table, spec sweep and session scaling are in
BENCHMARKS.md; the attempts that did not pay are in EXPERIMENTS.md.
