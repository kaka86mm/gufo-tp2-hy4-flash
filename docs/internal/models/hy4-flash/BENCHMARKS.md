# Hy4-Flash benchmarks

All numbers here were measured by us; none are quoted from elsewhere. Read the
conditions before comparing anything.

## Conditions

- Two Ryzen AI Max+ 395 (`gfx1151`, 128 GB each), ROCm 7.2.4, USB4 RDMA
  (`active_speed 10.0 Gbps`, 4X).
- Build `b17-fe993e31`; Q4_K_M GGUF; `--sessions 6 --context 524288`;
  `--cache-ram-bytes off`, 64 GiB disk cache per rank.
- Greedy (`temperature 0`), `HY4_THINK=off`, so no reasoning tokens.
- `hy4bench.py` on rank 0, streaming, timings taken from the stream.
- `decode 512` means a 54-token prompt and 512 generated tokens; `conc 6` means
  six such requests at once; `prefill 32000` is a cold 32K prompt.

The client and the frozen benchmark are in
[hy4flash-tp2-Gufo-ops](http://192.168.110.228:3030/go/gitea/matri/hy4flash-tp2-Gufo-ops)
(`hy4bench.py`, `baseline.py`). Seven runs of `baseline.py` with this
configuration gave the spread below, which is the noise floor for any
comparison: about 1% for concurrency and prefill, up to 5% for decode. One more
run used 12 x 256K instead and is quoted separately.

## Decode

| Run | 512 tokens, code | 512 tokens, story |
| --- | --- | --- |
| baseline-b17-before | 42.7 | 25.8 |
| baseline-b17-before2 | 42.3 | 25.7 |
| baseline-b17-restored | 42.0 | 25.9 |
| baseline-after-sweep | 40.6 | 25.8 |
| baseline-b18-router-q8 | 42.5 | 25.9 |
| baseline-prod-restored | 42.5 | 25.9 |
| baseline-verify-again | 41.1 | 25.9 |

Six concurrent sessions, 512 tokens each: 135.8-137.3 tokens/s in total, 22.6-25.3
per stream.

## Prefill

Cold, one request, no cache hit:

| Prompt | Tokens | Runs | Time | Rate |
| --- | --- | --- | --- | --- |
| 32K | 35,714 | 7 | 34.9-35.4 s | 1016-1024 tokens/s |
| 128K | 136,450 | 3 | 138.9 / 143.1 / 175.2 s | 779-982 tokens/s |
| 510K | 509,950 | 2 | 599.6 / 606.7 s | 840-850 tokens/s |

The 128K spread is not noise from the client: the three runs used different
seeds (so each was a real prefill, `cached_tokens=0`) and the same build. The
slow one came after the box had been idle, with 4 GB of page cache left for a
660-million-row Engram table read at random; the fast ones followed other long
prompts. Treat the fast end as what a warm page cache gives you and the slow end
as a cold one.

At 510K, prefill runs at 83% of the 32K rate: 17% decay across half the
million-token context.

## Coding-agent shaped runs (`b47-af6478d9`)

The prose rows above (54-token prompt, 256 generated) are regression anchors, not
what a coding agent does. `agent-bench.py` in the ops repo sends a system prompt
with tools plus a generated repository of 16K-128K tokens and then six turns per
session, each turn a fresh request that re-sends the whole conversation
(`cache_prompt: true`), replying with a patch or a tool call.

| scenario | cold join | first warm turn | warm TTFT p50 / p95 | ITL p95 | decode per stream |
|---|---|---|---|---|---|
| 1 agent, 48K repo | 63.0 s | 11.24 s | 1.13 / 1.48 s | 0.106 s | 47.0 |
| 1 agent, 128K repo | 171.9 s | 2.11 s | 1.73 / 1.73 s | 0.109 s | 40.8 |
| 6 agents, 16K shared | 20-95 s | 2.32 s | 2.35 / 4.13 s | 1.247 s | 12.0 |
| 6 agents, 48K shared | 164-406 s | 4.16 s | 2.53 / 7.72 s | 1.264 s | 7.8 |
| 1 agent, 48K, json_schema tool call | 63.3 s | 1.02 s | 1.02 / 1.02 s | 0.059 s | 17.9 |

So the 40 tok/s single-stream and 132-134 aggregate figures overstate agent-side
decode by 1.5-4x once six agents share a deep context, the cold join dominates
the first turn, the first warm turn after a cold one spikes while its checkpoint
is written, and a constrained tool call costs about 2.4x the free-form rate.
`results/agent-scenarios-b47.md` in the ops repo has the method, the caveats and
the two scheduler items this points at (dedup identical in-flight prefills;
keep the checkpoint publish out of the next turn's restore).

## Keeping restored pages: warm agent turns stop rereading the disk (`b49`, 2026-12-03)

`DiskStore::ReadPayload` advised `DONTNEED` on every chunk after a restore, so six
sessions that share a repository prefix re-read the same 1 GB from disk on every
turn. Measured on the cache directory (1.15 GB over 6599 files): serial reads run
at 1.07 GB/s, eight lanes at 9.23 GB/s. With the advice gone:

| same boot, 6x48K, `--long` | drop pages (old) | keep pages (new) |
| --- | --- | --- |
| `disk_restore` `filesystem_ms` | 126 / 880 | **83 / 105** |
| `cache_restore_ms` | 380 | **63-70** |
| `queue_ms` | 700-2500 | **143-365** |
| TTFT p50 / p95 | 3.09-3.54 / 5.21-6.46 s | **1.89-2.20 / 2.30-2.69 s** |
| turn p50 (300-token turns) | 33.8-36.1 s | 33.1-34.1 s |
| decode median | 8.8-9.7 | 9.4-9.6 |

The turn clock is unchanged at 300 output tokens because it is decode-bound; the
whole TTFT tail is gone. Guards: 49/49 harness, greedy hash `6f6094b2c58153a6`,
single stream 40.1 t/s, cold fleet join 63.5 s.

## Why warm agent turns still read the disk (`b48`, 2026-12-02)

Six agents on one 48K repository warm up at `warm_p50` 2.8-3.2 s, and the
server's own accounting says the wait is admission, not decode:

| field | value (6 turns, 48K) |
| --- | --- |
| `cache_restore_ms` | 390 / 482 / 390 / 482 / 301 / 293 |
| `queue_ms` | 738 / 1271 / 1619 / 1969 / 2215 / 2470 |
| `decode_tps` | 10.6-12.3 |

Every one of those restores is `reuse=disk`. One session alone restores the
same 48K conversation from RAM in 0.19 s (`reuse=ram`, warm TTFT 0.19 s), so
the RAM path works; six sessions churn it. The capture log names the reason:

```
event=capture_refused reason=byte_capacity tokens=53137
  bytes=1006265780 budget=17179869184 ledger_total=13089665615
event=snapshot_skipped reason=1 tokens=53137
```

The newest frontier - the one the next turn continues - does not fit in RAM.
The host grants the cache 14.5 GB of its 124 GB (`event=ram_admission
host_ceiling_bytes=14540019976 borrowable_bytes=39747438328`): the 6x512K
state promise takes the rest, while this traffic uses 48K. Captures then land
on disk (`CaptureDurable`) and every warm turn pays a ~1 GB disk restore,
serialised on the scheduler thread (one Acquire at a time).

Deferred admission (`/tmp/hy4-async-restore`, `f4f22ce3`) splits
`ComponentTextCache::Acquire` into selection+submit and finish so those
copies could overlap; runner calls stay on the scheduler thread, so TP2 keeps
its instruction order. With the flag on the warm numbers did not move,
because the deferred path covers RAM checkpoints and these restores are disk
restores. Two ways forward:

- Make the state promise adaptive (charge what sessions use, not 5x512K), so
  the host can lend the cache the ~6 GB six frontiers need. Warm turns then
  become 0.2-0.4 s restores, and the deferred path overlaps them.
- Or overlap disk restores: `StreamedStore::Restore` is synchronous today;
  six 1 GB restores at ~2.5 GB/s each serialise to ~2.4 s.

## RAM checkpoints for agent traffic (`b47-af6478d9`, 2026-12-02)

The launcher now keeps **16 GiB of RAM checkpoints** beside the 64 GiB disk
cache (`--cache-ram-bytes ${HY4_CACHE_RAM_BYTES:-17179869184}`; `off` restores
the disk-only behaviour). Same build, same boot, same clients:

| what | disk only | + 16 GiB RAM |
|---|---|---|
| conc 6 × 512 (54-token prompts) | 132.7-134.3 | **164.9-167.8** |
| short arrivals during a 128K prefill | 1.73 / 1.41 / 1.43 s | 2.77 / **0.25 / 0.27** s (the first is cold) |
| single stream decode | 40.3-40.9 | 38.1-40.6 |
| 5 decoders + cold 128K (mixed pass) | 727 / 18.1 | 729 / **20.1** |
| 6 agents on one 48K repo, cold fleet join | followers 85-91 s each | **62-65 s**, and 328 s -> 65-71 s when repeated |
| 6 agents on one 48K repo, warm turn TTFT p50 | 3.4-6.3 s | 3.0-4.1 s |
| 6 agents on one 48K repo, decode per stream | 8.3 | 8.8-10.9 |

Disk publishing still runs (120 publishes and 20 disk restores in the same
boot), so restart-safe prefixes keep working; `disk_backing_bytes` reads 0
because the disk tier stages through the RAM budget. State capacity is
unchanged: 5 full-context sessions at 512K. Two things this does not fix: a cold
fleet join is still bounded by one cold prefill (~64 s for 48K), and the suite's
trailing decode line stays an artifact of running right after the 128K fixture
(36.9 there against 40.6 standalone).

## Prefill beside decode (`b47-af6478d9`)

One pass carries a prompt slice and one row per greedy decoder, so neither side
waits for the other. Five greedy decoders on 54-token prompts, cold prompts,
`HY4_THINK=off`, 6 × 512K, mixing on by default (`/tmp/hy4-no-mixed` disables
it). Client: `mixed-bench.py` in the ops repo, both sides taken over the
prefill's own window from per-token timestamps.

| prompt (seed) | prefill | decoders total | per stream | 3 × 54-token TTFT (seed 7601) |
|---|---|---|---|---|
| 128K, 142,679 tokens (seed 9311) | 727.0 | 18.13 | 3.56–3.88 | 2.19 / 1.40 / 1.42 s |
| 32K, 35,711 tokens (seed 9501) | 765.1 | 16.73 | 3.24–3.79 | — |
| 128K with the pass off (seed 9311) | 738.5 | 14.75 | 2.8–3.5 | 1.50 / 1.41 / 0.27 s |

Both rows are one fresh boot running `verify-harness-b7.py` (49/49) and then
`mixed-bench.py suite`; the same boot measured single-stream decode 40.3 (40.9
and 41.3 standalone after a cooldown) and conc 6 × 512 134.9, and re-ran the
greedy hash cold (`cached_tokens=0`, `6f6094b2c58153a6`). Over five suite runs of b41 (the same code path, before the
clean rebuild at `a0822b0b`) the 128K totals were 18.12–18.79 and the 32K ones
16.76–18.09 (±4 % run to run), so the acceptance floors are 700 / 3.4 / 17.5 for
128K and 730 / 3.1 / 16 for 32K. The mixed pass itself, b47's log: 173 passes of
1024 prompt + 5 decode rows, min 1087 ms, median 1230 ms, max 1322 ms, against
1161 ms for a plain 1024-row pass on the same build (its solo 32K prefill at
slice 1024 ran 35,714 tokens in 40.481 s = 882.2 tok/s), 1.06x.

So the pass costs 1.6 % of prefill and buys 23 % more decode in this run
(3.5 % / 33 % in the cooler b41 run before it). The slice still
trades one side for the other (cold 32K, mixing on; short TTFT from the same
run):

| slice | prefill | decoders total | per stream | short TTFT |
|---|---|---|---|---|
| 4096 | 927.0 | 8.51 | 1.5–2.4 | up to 7.3 s |
| 2048 | 866.7 | 9.25 | 1.7–2.5 | up to 3.3 s |
| 1024 | 749.1 | 18.00 | 3.5–4.1 | ≤2.0 s |
| 512 | 565.6 | 28.08 | 5.5–6.3 | ≤1.3 s |
| 256 | 390.8 | 40.54 | 8.0–8.5 | ≤0.8 s |

Cold 128K at slice 4096 reaches 885.3 tok/s (13 % off the 1009–1024 solo width)
but only 9.57 decoders, and a short request can wait 7.3 s behind one pass.

## Long context with the disk cache

A passcode is planted halfway into the haystack and asked for; the same request
is then repeated so it restores from disk.

| Prompt | Cold | Restored |
| --- | --- | --- |
| 136,450 tokens | 138.9 s, pass | 1.34 s, 136,450 restored |
| 136,450 tokens | 175.2 s, pass | 29.0 s, 114,688 restored |
| 136,450 tokens | 143.1 s, pass | 1.74 s, 136,450 restored |
| 509,950 tokens | 599.6 s, pass | 28.8 s, 507,904 restored |
| 509,950 tokens | 606.7 s, pass | 11.1 s, 507,904 restored |

The restore time is dominated by reading 564 MB (128K) or 2.0 GB (510K) of
checkpoint payload from NVMe and writing it into the pair's state.

## Sessions

Total throughput against stream count, 256 generated tokens each (512 for the
last two rows):

| Streams | Total | Per stream |
| --- | --- | --- |
| 1 | 39.9 | 39.9 |
| 2 | 67.8 | 33.9 |
| 4 | 98.6 | 26.8 |
| 6 | 125.1 | 24.8 |
| 8 | 125.6 | 17.7 |
| 10 | 144.4 | 14.7 |
| 12 | 149.4 | 13.2 |

Twelve streams need 12 x 256K rather than 6 x 512K; both are 40 GB of state. The
knee is at four to six: past that, total throughput crawls and per-stream
latency drops.

## Speculative decoding

Draft width for one stream (`HY4_SPEC_K`, live via `/tmp/hy4-spec-k`), then the
same width applied to six concurrent sessions:

| Width | 1 stream | 6 streams total | Per stream |
| --- | --- | --- | --- |
| 0 (off) | 19.7 | 153.4 | 25.6 |
| 2 | 36.0 | 124.6 | 20.8 |
| 4 | 39.7 | 126.1 | 21.0 |
| 6 | 40.8 | 127.9 | 21.3 |
| 8 | 40.2 | 126.1 | 21.0 |

The batch path has its own width (`HY4_BATCH_SPEC_K`). At six sessions:
0 → 94.3, 2 → 122.9, 4 → 128.9, 7 → 128.1 tokens/s, so the default 7 is fine.

Why off is faster in a batch: counting `[prefill] T=` lines over 1536 generated
tokens, both settings move about the same rows per token (1.53 with drafts, 1.49
without), but the draft setting does it in 100 passes instead of 79. A pass
carries ~84 collectives and the fixed launch cost, so fewer fuller passes win.

## Images

One token per 32 x 32 pixels, `--vision-max-pixels 16777216`:

| Image | Prompt tokens | End to end |
| --- | --- | --- |
| 1024², `detail: low` | 304 | — |
| 1024², `detail: high` | 1088 | — |
| 2048² | 4,193 | 11.9 s |
| 3072² | 9,345 | 38.5 s |
| 4096² | 16,545 | 98.0 s |
| 8 x 1024², one request | 8,527 | — |
| 8 x 2048², one request | 33,348 | 96 s |

The 4096² row is where the tower interpolates its position grid over 256 x 256
patches; the cost grows faster than the token count because attention in the
tower is quadratic in patches.

## What the TP link does

`ibv_devinfo -d usb4_rdma0 -v` reports `active_speed 10.0 Gbps` and
`active_width 4X`, i.e. about 1.25 GB/s each way.

The engine's exchange profile (`/tmp/hy4-ar-profile`) over 4000 collectives
during decode and 900 during prefill:

| Pass | Per exchange: stage / wait | Wait share of wall time |
| --- | --- | --- |
| Decode, 6 streams | 11.5 / 60.1 us | ~3% |
| Prefill, 4096-token chunk | 87 / 764 us | ~3.6% (single waits up to 18 ms) |

A 4096-token prefill chunk pushes about 2.1 GB through the link (attention
output and MoE latent, both ways), which is 40-60% of the wire during prefill.
The wait is small because the exchange overlaps the next layers' projections, so
a faster link buys headroom for wider passes rather than immediate speed.
