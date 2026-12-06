# Mixed batching: one pass that carries a prefill slice and decode rows

Status: shipped and on by default (`/tmp/hy4-no-mixed` turns it off live). The
engine's multi-state pass ran prompt rows through per-token indexer and
attention; a long run now takes the plain path's shape, and a pass of 1024
prompt rows + 5 decode rows costs 1.06x a plain pass of the same rows on the
shipped b47 build (1.03x on b41, before the clean rebuild).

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

It is on by default: `/tmp/hy4-no-mixed` turns it off live and restores the old
alternation byte for byte, and `/tmp/hy4-mixed-debug` writes one stderr line per
stage plus `event=mixed_decline reason=…` when a pass cannot run.

## Measured (b47-af6478d9, 6 × 512K, greedy, HY4_THINK=off)

Mixing on by default, five greedy decoders, cold prompts, `mixed-bench.py`
(`results/fixtures-1024-window/` in the ops repo). Acceptance run, one fresh
boot, harness then suite:

| prompt (seed) | prefill | decoders total | per stream | short TTFT |
|---|---|---|---|---|
| 128K, 142,679 (9311) | 727.0 tok/s | 18.13 | 3.56–3.88 | 2.19 / 1.40 / 1.42 s (7601) |
| 32K, 35,711 (9501) | 765.1 tok/s | 16.73 | 3.24–3.79 | — |
| 128K, pass off (9311) | 738.5 tok/s | 14.75 | 2.83–3.45 | 1.50 / 1.41 / 0.27 s |

The evidence for one boot — 49-item harness log, suite JSON and log, the mixed
pass log lines and cold needle runs at 128K — is indexed in the ops repo at
`results/evidence-b47.md`, with `provenance-b47.txt` recording the source commit
(`a0822b0b`), a clean `git status`, the source archive digest and the binary
digest. The build is a clean checkout's build, the launcher names it
(`builds/b47-af6478d9`), and a plain restart with no `HY4_BIN_*` resolves to it.

Over five suite runs of b41 (the same code path, before the clean rebuild at
`a0822b0b`): 128K totals 18.12–18.79, 32K totals 16.76–18.09, single-stream
decode 40.0–40.5, conc 6 133.4–135.7, short TTFT 1.28–2.39 s. The acceptance
floors (700 / 3.4 / 17.5 and 730 / 3.1 / 16) sit about 5 % under those means;
the b47 run above is the one taken as acceptance.

Against the same measurements with the pass disabled (`/tmp/hy4-no-mixed`), i.e.
the alternation b36 shipped: 128K 738.5 tok/s and 14.75 decoders; 32K 773.4 and
11.83. So the mixed pass buys **+33 % decode at −3.5 % prefill** at the default
slice of 1024, and the short-request latency stays under 2.2 s.

The pass itself, b47's log: 173 passes of 1024 prompt + 5 decode rows, 1086.7 ms
min, 1229.9 ms median, 1321.7 ms max. A plain pass of the same 1024 rows on this
build is 1161 ms (its solo 32K prefill at slice 1024: 35,714 tokens in 40.481 s =
882.2 tok/s), so the mixed pass is 1.06x. Before the run path was batched the
same pass took 6499 ms; on b41 the row was 1205–1225 ms.

Correctness: 49/49 `verify-harness-b7.py` (which runs with mixing on), greedy
hash `6f6094b2c58153a6` on the neutral paths, and the same hash from a
4350-token prompt whose prefill rode five mixed passes while a decoder generated
249 tokens beside it (`fixture-b39-hash-beside-decode.json`).

The slice still trades the two sides against each other (cold 32K, mixing on):

| slice | prefill | decoders total | per stream | short TTFT |
|---|---|---|---|---|
| 4096 | 927.0 | 8.51 | 1.5–2.4 | up to 7.3 s |
| 2048 | 866.7 | 9.25 | 1.7–2.5 | up to 3.3 s |
| 1024 | 749.1 | 18.00 | 3.5–4.1 | ≤2.0 s |
| 512 | 565.6 | 28.08 | 5.5–6.3 | ≤1.3 s |
| 256 | 390.8 | 40.54 | 8.0–8.5 | ≤0.8 s |

and cold 128K: slice 4096 → 885.3 tok/s (13 % off the 1009–1024 solo width) with
9.57 decoders; slice 1024 → 712.9 with 19.71.

## What the shape of this says about the remaining target

A decoder advances only once per pass, by about four tokens, and a pass costs
68 ms of floor plus 1.0–1.4 ms per prompt row. Per-stream decode is therefore
`y / t_pass` and prefill is `R / t_pass`: 20 tok/s per stream needs a pass every
0.3 s, which leaves room for ~165 prompt rows, i.e. about 550 tok/s of prefill.
No slice reaches both; the frontier in `results/frontier-b40-mixed.md` (ops repo)
lists the achievable windows.

## Where the numbers in this repo came from

All measured on the dual-Strix Halo TP2 pair (rank 0 + rank 1), greedy, `HY4_THINK=off`,
6 × 512K session pool. Slice table, spec sweep and session scaling are in
BENCHMARKS.md; the attempts that did not pay are in EXPERIMENTS.md.
