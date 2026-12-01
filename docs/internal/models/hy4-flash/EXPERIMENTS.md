# Hy4-Flash: what we tried, and what it bought

Each entry is something we measured on the two-host pair. The point is to stop
the next person from repeating it, including the part where our own reasoning
was wrong.

## Things that broke, and why

### The exchange plan read live per-rank switches

Symptom: a 32K prefill that restored a cached prefix killed the pair.

    TP2 all-reduce queue failed: verbs communicator is poisoned:
    verbs collective identity or size mismatch:
    outgoing=1762/265/12582912 incoming=1762/265/6291456

The two sizes differ by exactly two. Both ranks agreed on the scope and
operation id, so they were in the same collective with different partial sizes.

The plan that decides how a reduce is sliced (sliced attention output, sliced
Engram projection, overlapped MoE latent) was a function of live, per-rank
state: the `HY4_EXPERT_TIMING` file toggle, `HY4_NAN_CHECK`, `HY4_SPEC_DEBUG`,
`HY4_DUMP_ENGRAM`, `HY4_DUMP_BATCH_MOE`, `/tmp/hy4-no-sliced-ar`, and
`ArChunkFloats()`, which re-read `/tmp/hy4-ar-chunk-floats` every 250 ms. One
host holding an extra toggle was enough to make rank 0 post a 4096-row slice
where rank 1 posted 2048.

`HY4_AR_TRACE=1` prints one line per collective, numbered per rank; diffing the
two traces showed 141 identical collectives followed by one extra one on rank 0.
`[slice]` printing the plan made the cause obvious.

Fixed in `722938a`: the plan now reads only the pass's row count, `tp_attn_` and
a startup constant; the chunk file is read once and logged as
`[tp] event=exchange_plan chunk_floats=N`.

### A request inherited the previous request's pending token

Rank 0's state object was fresh (pending -1), rank 1's was reused (pending 259),
so one rank sampled the first decode token from the prompt's logits and the
other emitted the stale token. The call digests disagreed and the request
returned 500. Fixed by clearing the pending token when a request binds a
context, which both ranks do at the same point in the call order.

Same class of bug: a cached vision prefix restored under the whole-context
identity instead of the image boundary's, because the decoded context did not
rebuild the per-image prefix identities. Rank 1 restored a different checkpoint
and the digests disagreed.

The pattern to remember: anything that changes the *wire format* or the *number
of rows in a collective* must be a function of data both ranks share.

## Things that did not pay

### Splitting the hyper-connection mix (neutral)

`hc_norm_mix_kernel` gives each token one 256-thread workgroup below 1024
tokens, so a decode pass has 1-8 workgroups. We rewrote the short-pass path to
split the reduction across the width, with per-split partials and a fixed-order
reduce so the result stays deterministic.

Measured: 42.5 tok/s before and after, same greedy hash. A/B with
`HY4_NO_HC_FUSED=1`: 41.7 against 42.5, so the whole mix costs about half a
millisecond per pass. Our estimate of 13.5 ms came from a `hy4_dense_bench`
line that read `hc mix 8x12288 ... f32 mix gemm (rc 1)`; that `rc 1` is the
*benchmark* declining its own f32 kernel, not the engine taking a fallback.
The change stayed because it repairs that fallback, not because it is faster.

### Split-K for narrow single-token shapes (slower)

At n=1 the GEMV kernel skips its split path, so a 576-row projection ran at
12 GB/s. We allowed the split for `m <= 1024`, measured min-of-three runs:

| Shape | split | no split |
| --- | --- | --- |
| wkv 576x3072 | 0.113 ms | 0.068 ms |
| wq_a 1024x3072 | 0.056 ms | 0.068 ms |
| router 512x3072 | 0.048 ms | 0.047 ms |

Net negative, and n=1 is one token per request. Reverted.

The shipped `hy4_gemv.hip.cpp` carries a *different* narrow split, for a single
token only (`kCols == 1 && m <= 1024`, `HY4_NO_SPLIT_SMALL` to disable). It had
lived only in the build tree, so `a0822b0b` put it in the repository; A/B on
b47: with it 40.3 decode / 134.9 conc, without it 41.4 / 136.4 — inside the
noise, so it stays and neither number depends on it.

### A Q8 mirror for the router during decode (already there)

`DenseMatmulN` mirrors F32 weights to Q8 only above 64 tokens, which looked like
decode reading 6.3 MB of F32 per layer. Removing the condition changed nothing:
the router is already uploaded through `MakeQ8Mirror` at load, and the 64-token
branch is the *exact* copy used for wide passes.

### More sessions (9%, at a price)

12 x 256K uses the same 40 GB of state as 6 x 512K and measured 149.4 against
136.9 tokens/s total, while per-stream fell from 25.2 to 13.2. Not worth a
config change; the knee is at four to six.

## What the numbers say about where time goes

With `HY4_EXPERT_TIMING` and `HY4_PREFILL_TIMING` armed (both add stream syncs,
so read the ratios, not the milliseconds):

| Pass | Total | attn (proj / core / out) | ffn (experts) | engram |
| --- | --- | --- | --- | --- |
| T=1 | 46.9 ms | 22.2 (7.9 / 2.4 / 11.9) | 23.2 (20.0) | 1.0 |
| T=6 | 70.7 ms | 30.0 (9.4 / 2.8 / 17.8) | 38.7 (35.5) | 1.5 |
| T=7 | 77.5 ms | 32.0 (9.8 / 2.8 / 19.4) | 43.4 (40.1) | 1.5 |

Marginal cost is about 6.5 ms per extra row, nearly all of it experts. Dense
projections cost the same at T=1 and T=6 (`hy4_dense_bench`: 3072x13824 is 0.335
ms at one token, 0.346 at six), which is why batching amortises them and why
aggregate throughput stops rising once expert traffic dominates.

Isolated bandwidth of the shapes, one token: 127-157 GB/s for the wide ones
(3072x13824, 15360x1536) against a 256 GB/s peak, but 12-40 GB/s for the narrow
ones (576 rows key-value, 512 rows router). The narrow ones are launch-bound;
fusing them was the fix we did not write.

## Profiling costs

`HY4_EXPERT_TIMING` brackets each expert step with a stream sync, which drops
decode from 42.5 to 33.6-36.1 tok/s. The file-backed switches (`[prefill]`,
`[verify]`, `[slice]`, `[spec-eng]`, `HY4_AR_TRACE`) are cheap enough to leave
on, and since `722938a` one rank may hold them without touching the wire.

## A prefill pass starved the decoders

Five sessions decoding and one request prefilling a cold 128K prompt: the five
fell from ~28 to 2.3 tokens/s each and stayed there for the whole prefill. The
engine's runner declares `incremental_prefill`, but with
`max_layer_groups = 1` the scheduler had no way to park inside a pass, so it
handed the runner a 4096-row budget and the pass held the device for four
seconds at a time.

Parking between layer groups is not available to a TP2 model: the yield round
would send a decode instruction while rank 1 is still inside the prefill
instruction, and both ranks would wait on each other. What works without
touching the protocol is a shorter pass. `Policy::Next` now caps the budget
while decoders are runnable (`/tmp/hy4-prefill-slice` overrides it live):

| Pass budget | Five decoders | Cold 128K prefill | Arrival wait |
| --- | --- | --- | --- |
| 4096 (before) | 7.9 tokens/s in total | 917 tokens/s | 4.4 s, then 7.1 s |
| 2048 | — | 971 | 2.2 s, then 4.2 s |
| 1024 (default) | 14.5 | 872-876 | 1.3-1.8 s |
| 512 | 19.3 | 731-838 | 0.8-1.0 s |

The fourth column is a 54-token request arriving six seconds into a cold 128K
prefill: it used to sit in the queue for 4.4 s and the next one for 7.1 s,
because the front request took every 4096-row pass and a waiting prompt was
never chosen. `Policy::Next` now serves the shortest waiting prompt first, and
slices every pass while an arrival is possible
(`WorkQueues::admission_open`), so both the wait and the queueing behind it
collapse to about a pass of 1024 rows.

1024 is the knee: 2 s of arrival latency for 14% of prefill. 512 triples the
collectives per token and costs 28%; 2048 keeps 95% of the prefill but the wait
is back to 2.2 s and the second arrival to 4.2 s. /tmp/hy4-prefill-slice
overrides the value live (0 restores the pass-sized budget for a bulk load).

### Mixed prefill/decode passes (the batch path was the wall, and the wall was worth 5x)

Built the whole mechanism — a `kPrefillBesideDecode` instruction, one
`PrefillBatchRows` carrying prompt rows plus one row per greedy decoder, per-rank
digests, a scheduler that prefers the pass while a decoder is due — and it was
2.7x slower on both sides: one pass of 1024 + 5 rows took 6.5 s against 1.0 s
for a plain pass, 183 prompt rows/s. The cause was not the mixing: the engine's
multi-state (`batch_mode`) path was written for a handful of decode rows, so it
ran the indexer selection and the fused attention per token where the plain path
runs them per chunk — ~100k launches for 1024 rows.

A run of eight rows or more of one state now takes the plain path's shape at its
own positions (one store, one pool launch, one `hy4_indexer_select_batch` per
run, one fused attention per contiguous region, cells per row); short runs keep
the old per-token code untouched. That took the pass to **1.03x** a plain pass
and the hash stayed `6f6094b2c58153a6`, including from a prompt whose prefill
rode five mixed passes beside a live decoder.

What it buys (128K, five decoders): 738.5 tok/s / 14.75 decoders → **710.4 /
19.8** — +33 % decode for −3.5 % prefill. What it cannot buy: 20 tok/s per
stream with 800 tok/s prefill. A decoder advances once per pass by ~4 tokens, a
pass costs 68 ms plus ~1.2 ms per prompt row, so the two targets pull the same
knob (rows per pass) in opposite directions; the measured frontier is in
`results/frontier-b40-mixed.md`.

## Two wins worth keeping

**Locking the Engram cache.** At 511K context, `/proc/$PID/smaps` showed 95-98%
of the 834 MiB anonymous Engram cache swapped out, and every lookup cost 7-13 ms
(`il=1`). Sizing the cache to 512 MiB and `mlock`ing it brought lookups to
0.3 ms, with `Swap=0M` on those VMAs afterwards.

**Polling for the disk checkpoint.** The harness used to sleep 2.5 s and expect a
prefix hit. Publication is asynchronous, so on a freshly cleared cache that
failed. It now polls for up to 40 s; the same request restores 3,818 of 3,823
tokens within a couple of seconds once the checkpoint lands.
