# Mixed batching: one pass that carries a prefill slice and decode rows

Status: built and verified end to end, and off by default because the engine's
multi-state pass is 5x slower per prompt row than a plain prefill pass (see
"Measured" below). The mechanism is complete; the engine fast path is not.

## The problem it solves

A prefill slice and the decode rows of other sessions want the same pass. Today
they take turns: the scheduler caps a prefill at 1024 rows so the decoders are
not starved, which costs 14 % of prefill throughput and still leaves the
decoders at 14.5 tok/s instead of their 40 tok/s single-stream rate (measured,
see BENCHMARKS.md: slice 4096 → 7.9 tok/s decoders and 917 tok/s prefill;
slice 1024 → 14.5 and 872-876). Removing either half costs the other one.

## What is in place

| commit | what |
|---|---|
| `85095a57` | a batch row carries its own position (`TpBatchMember::position`, zero = the state's token count); it rides in `TpInstruction::offset`, so the agreement digest covers it — two ranks that place a row differently fail loudly instead of computing different states |
| `77ec5038` | one engine primitive: `PrefillBatchRows` does the drafter's tap bookkeeping per state and takes `need_full_logits`; `PrefillBatch` keeps its batched-decode contract by delegating to it. The hy4 runner's `AdvanceBatch` gathers the states a batch names and routes to `PrefillBatchRows` whenever one state repeats |
| `a2c…` (this work) | the pass itself: `TextModelRunner::PrefillBesideDecode`, the `kPrefillBesideDecode` instruction, the pool call and the scheduler decision |

The pass, top to bottom:

- `engine`: `PrefillBatchRows(..., need_full_logits, argmax_first)`. `argmax_first`
  is the first row whose token the pass needs, so a pass whose first 1024 rows
  are prompt rows runs the output head over the last (decode) rows only. The
  head scratch stays sized for `kMaxBatchVerifyRows` (64): the decode rows are
  bounded, the prompt rows are not.
- `hy4 runner`: `PrefillBesideDecode(prefill, prompt, offset, rows, decoders)`
  builds 1024 prompt rows for one state plus one row per decoder (its own
  pending token at its own position), one `PrefillBatchRows`, then the
  `accepted == 0` bookkeeping of `RunDecodeBatch` for each decoder. No logits
  for the prompt rows, `consumed_tokens = rows`, `decode_ready = false`.
  `MixedDecodeReady(state)` is `pending() >= 0`: a row whose token would have to
  be sampled has no argmax to take.
- `tp`: `kPrefillBesideDecode` carries the prefill state, offset, rows,
  `prompt_size`, the owner request id (`TpInstruction::owner`) and one member
  per decoder. Rank 1 slices its own copy of the prompt, runs the same runner
  method and digests `DigestTpPrefill` for the owner and `DigestTpDecode` per
  member; both ranks record the same calls, so a disagreement still fails the
  requests rather than returning a mixed-up token.
- pool: `TextRunnerPool::PrefillBesideDecode` clamps the slice so it never takes
  the prompt's last token, never crosses a capture boundary, and lands on the
  prefill alignment; it also refuses a prompt context with indivisible inputs.
- scheduler: `StepPrefillBesideDecode` rides the due, greedy, pending-token
  decoders (at most `max_yield_decode_width`), gives each its one token, and
  keeps their own decode round for the next decision (`prefer_decode_once`), so
  the mixed row is additive rather than a replacement. `Policy::Next` prefers
  the prefill while a decoder is due only when the runner advertises
  `mixed_prefill_decode`, and the host falls back to the decode round when no
  decoder can ride.

Live switches: `/tmp/hy4-mixed-on` enables mixing (absent = the old
alternation, byte for byte), `/tmp/hy4-mixed-debug` writes one stderr line per
stage plus `event=mixed_decline reason=…` when a pass cannot run.

## Measured (b36-9d715df7, 6 × 512K, greedy, HY4_THINK=off)

The pass works and the numbers are the same as b26 when it is off:

| check | result |
|---|---|
| `verify-harness-b7.py` | 0 failures (49 checks) |
| greedy hash, 4096-token prompt (4350 prompt tokens) | `6f6094b2c58153a6` |
| decode, 54-token prompt, 256 generated | 40.1 tok/s |
| conc 6 × 512 | 135.4 tok/s total |
| 5 decoders + cold 128K (142,682 prompt tokens, seed 9311) | prefill 733.9 tok/s, decoders 14.7 tok/s total |

With `/tmp/hy4-mixed-on`, same build, cold 32K (35,714 prompt tokens) and five
greedy decoders:

| | prefill | five decoders |
|---|---|---|
| mixing off (seed 9501) | 769.6 tok/s | 10.2 tok/s |
| mixing on (seed 9502) | 289.1 tok/s | 2.8 tok/s |

and the pass itself, from the log (`event=mixed_pass request=74 rows=1024
decoders=5 ms=6499.3`): 1024 prompt rows + 5 decode rows take 6.5 s, i.e. 158
prompt rows/s against about 1000 for a plain `PrefillChunk` pass of the same
1024 rows.

## Why it is slow, and what would fix it

`PrefillChunk` has two shapes. The single-state prefill path (what a sliced
prefill uses today) runs the indexer selection **once per chunk** —
`hy4_indexer_select_batch` over all rows — and the fused attention once per
chunk. The multi-state batch path (`batch_mode`, written for batched decode and
speculative verify, a handful of rows) runs the indexer **per token**: one rope,
one `hy4_indexer_scores`, one `hy4_indexer_topk` and one
`hy4_indexer_cells_strided` per token per indexer layer, plus one
`hy4_mla_prefill_f16` per token whenever the rows are past the top-k window.
For 1024 prompt rows that is roughly 100k kernel launches per pass, and it is
launch-bound: the dense/MoE work is the same in both shapes and is not the cost.

So the missing piece is not the scheduler, the protocol or the row bookkeeping —
it is that the batch path must run a *run* (consecutive rows of one state) the
way the plain path runs a chunk: one batched indexer selection per run with the
rows offset into `b_idx_*` and `b_mask_cells_`, one fused attention call per run
with `sel` per row, and the per-token loop only for runs shorter than a
threshold (the decode rows). The plain path's `sparse_batch` block is the model
to lift into a per-run helper; the numerics are already per-token inside the
sparse attention, which is why the slice cap is hash-neutral today.

Until that lands, mixing cannot pay: a pass of `1024 + 5` rows costs 6.5 s
instead of 1.05 s, which loses on both sides at once (289 vs 770 tok/s prefill,
2.8 vs 10.2 tok/s decoders). The mechanism is therefore dormant and
`/tmp/hy4-mixed-on` is the opt-in.

## Expected result once the batch path is fast

With the pass at the plain path's rate (1024 prompt rows ≈ 1.0 s) a cycle is the
mixed pass plus the decoders' own round: the prompt keeps its full rate and the
decoders get their speculative block *and* one free token per pass. The pass is
what the scheduler already does; only the engine row path has to change.

## Where the numbers in this repo came from

All measured on the pair (gu22m rank 0, gu44 rank 1), greedy, `HY4_THINK=off`,
6 × 512K session pool. Slice table, spec sweep and session scaling are in
BENCHMARKS.md; the attempts that did not pay are in EXPERIMENTS.md.
