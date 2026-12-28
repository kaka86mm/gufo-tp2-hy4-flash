# Changelog

Notable user-facing changes for **`gufo-tp2-hy4-flash`** are recorded below, followed by upstream Gufo history.

## [gufo-tp2-hy4-flash v1.0.2](https://github.com/kaka86mm/gufo-tp2-hy4-flash/compare/v1.0.1...v1.0.2) (2026-12-28) — b103-step45

Step 45 scheduling and prefix-cache work on **`Hy4.1-Flash` + `DFly2.1`** with **zero kernel or weight changes** and the default pool unchanged at **`16 × 512K`** (`--sessions 16 --context 524288`) lossless FP16 `layout 7`, `--served-model-name hy4.1-flash`, `VmSwap: 0 kB` on both nodes, and `860` zero-spill kernels. Opt-in `1M` remains available via `HY4_CONTEXT=1048576` (with optional `HY4_KV_Q8=auto` -> `-q8kv`).

* **Step 45A — fast-lane scheduling & small-disk skip (default ON):**
  * **True SJF among short peers (`decoding.empty()`)** and **elastic tail absorption** (`769..960` tok beside active decoders): warm ABBA **`852.6 ms` vs `1,152.4 ms`** (**`-299.8 ms` / `1.35×` faster TTFT**).
  * **Wider pure-prefill bursts:** `kMultiPrefillMaxRequests = 16` and `PrefillBatch` cap `12 -> 16` (`14`-way burst `requests=14 rows=1036 ms=905.0`).
  * **Short-request fast lane:** `<=128`-tok `prefer_decode_rounds == 1` bypass with a `>=256K` solo guard.
  * **`WarmDisk` small-checkpoint skip:** no longer parks `<=64 MiB` disk checkpoints behind cold prefills, and a `500 ms` TTL cache covers `/tmp/hy4-no-step45*` sentinel checks.
* **Step 45B — smart prefix cache + explicit `cache_control` (default ON):**
  * **Automatic `system+tools` in-pass capture:** **`229.7 ms` vs `621.7 ms`** (**`2.9×` faster**).
  * **Explicit `cache_control` validation** on Anthropic `/v1/messages` and OpenAI `/v1/chat/completions`: invalid requests return **`HTTP 400`**, including recursive `tool_result.content` validation.
  * **`kSharedBranchMinTokens` `192 -> 128`:** **`191.0 ms` vs `444.4–469.8 ms`** (**`2.3×–2.5×` faster**).
  * **Long-prefix `PersistGrid`/`kContinuation` fix:** preserves `64K`/`128K`/`256K`/near-tail grids and `purpose=2`.
  * **ViT image-prefix skip:** prevents double-encoding when an image prefix is already cached.
* **Honest Track 45C revert:** `min_op_rows=256` NPU (`-8%` / `+45 ms` at `T=512` plus XRT spikes), `T=65..255` coalesced MoE (neutral plus a 1-token flip at `T=111`), and `T=128..159` short SP2 (neutral plus a `ProjTiled >= 64` constraint) were all falsified by same-boot ABBA and reverted (see `OPERATOR_OPTIMIZATION_GUIDE.md` #26–#28).
* **Verified `lcdb-v1.3` (`b103-step45`, `--aligned --max-ctx 524288 --concurrency 1,4,8,16 --require-vision`, seed `20261221`, production `:8080`, `0` fairness warnings / leaks / violations):**
  * `C1` Think OFF: **`40.85 tok/s`** med (`34.67–50.98`, E2E `40.24`, `TPOT 24.49 ms`, `TTFT 222.84 ms`, `ITL p50/p95/p99 0.03 / 67.96 / 73.80 ms`; `prose 35.86`, `code 43.82`, `json 48.40`, `chinese 38.98`).
  * `C1` Think ON: **`42.04 tok/s`** med (`TTFT 216.44 ms`, `TTFAT 24,542.9 ms`, `ITL p99 75.14 ms`).
  * Distinct Cold Concurrency: `C1 41.20`, `C4 79.17` (`ovl 85.78`), `C8 115.54` (`ovl 129.37`, `med 16.34`, `p10 15.49`, **`SLO max_streams=8`**), **`C16 158.08 agg · 172.21 ovl · 10.86 med · TTFT p95 1,262 ms`**.
  * Shared Prefix Concurrency: `C1 39.04`, `C4 80.19` (`ovl 87.01`), `C8 124.18` (`ovl 134.25`, `med 16.81`, `712 ms`, **`SLO max_streams=8`**), `C16 163.58 agg · 173.56 ovl · 10.57 med · TTFT p95 832 ms` (`avg hit 99.57%`).
  * Cold Prefill / Warm Cache / Depth Decode (`4K..512K`, `1M = SKIPPED_MAX_CTX`): `4K 1,072.1` (`0.324 s / 96.9%`, dec `33.1`), `8K 936.6` (`0.483 s / 97.2%`, dec `33.1`), `16K 1,184.8` (`0.187 s / 99.8%`, dec `33.4`), **`32K 1,278.6`** (`0.330 s / 99.7%`, dec `30.2`; fixes `b102` transient `702.9`), **`64K 1,375.3`** (`0.523 s / 99.7%`, dec `36.5`), `128K 1,012.0` (`1.046 s / 99.8%`, external `batched-w2` overlap), `256K 998.8` (`0.979 s / 99.9%`, external traffic overlap, dec `31.4`), **`512K 1,277.3`** (`2.492 s / 99.8%`, dec `29.9`).
  * Agent 6-turn (`16K+5×3K`): avg hit **`85.31%`**, avg TTFT **`2,993.4 ms`**.
  * **Hard-20**: Think OFF **`20/20 (100%)`**, **`avg TTFT 99.2 ms`** (vs `b102` `297.0 ms`, **`3.0×` faster**), `med 68.08 tok/s`; Think ON **`18/20 (90%)`** (`h17, h19`; `h20 PASS` vs `b100/b101/b102` `17/20`), **`avg TTFT 58.4 ms`** (vs `b102` `244.5 ms`, **`4.2×` faster**), `med 55.09 tok/s`.
  * RULER `16K..256K`: **`75.0%`** all 5 depths (`4/4` NIAH, `q2_hit 98.4%..99.9%`).
  * Structured: **`100.0%`** all 4 regimes; `4K long_degen`: **`0/3`** degenerate (`line_rep=1`).
  * Logprobs KL vs `b102`: **`Top-1 100.00%`**, `First-tok KL 0.000015`, `mean_kl 0.000955` (`1,767` prefix; excluding `long16k_03` overlapped by external `batched-w4`: **`0.000181`** across `1,666` matched), `mean_nll 0.1015`, `PPL 1.107`.
  * Vision: **`6/6 (100%)`**, `med_ttft 578 ms`, `med_decode 55.85 tok/s`, `corrupt_400=True`, `text_iso=True`.
  * Memory/health: **`VmSwap: 0 kB`** on both nodes, zero HIP/NPU/RDMA errors, live production cache hits (`mem_hits=87, disk_hits=71`).
  * Honest caveats: `128K` (`1,046 ms`) and `256K` (`979 ms`) warm-cache samples overlapped external traffic (`batched-w2` / external load), so their cold-prefill throughput (`1,012.0` / `998.8 tok/s`) is the conservative reading; `1M` stays `SKIPPED_MAX_CTX` in the default `512K` run.
* **Runtime kill switches (all default ON):** `HY4_NO_STEP45=1` (`/tmp/hy4-no-step45`), `HY4_NO_STEP45_SCHED=1` (`/tmp/hy4-no-step45-sched`), and `HY4_NO_STEP45_CACHE=1` (`/tmp/hy4-no-step45-cache`).
* **Ops & docs (`ops/env.example.sh`, `ops/hy4-tp2.sh`, `ops/hy4-watchdog.sh`, `ops/start-pair.sh`, `README.md`, `README.zh-CN.md`, `assets/hy4/*.svg`):** bump version headers to `v1.0.2` / `b103-step45`, document the Step 45 kill switches, and refresh badges, release tables, and benchmark SVGs with the verified Step 45 numbers.

## [gufo-tp2-hy4-flash v1.0.1](https://github.com/kaka86mm/gufo-tp2-hy4-flash/compare/v1.0.0...v1.0.1) (2026-12-26) — b102-step44-512k

Step 44.1 targeted fixes on **`Hy4.1-Flash` + `DFly2.1`** with the default pool moving to **`16 × 512K` (`16 × 524,288`) lossless FP16 `layout 7`** (`full_context_sessions=2`, `shared_state_bytes=13,771,530,640` / `12.83 GiB`, freeing `~16.2 GiB/rank` vs `4×512K` and `-54.9%` vs `16×1M`'s `30.57 GB`, **`VmSwap: 0 kB` on both nodes**). `HY4_CONTEXT=1048576` remains supported as an explicit opt-in `1M` override (with optional `HY4_KV_Q8=auto`).

* **Step 44.1 — four targeted fixes (all default-ON lossless unless noted):**
  * **`16 × 512K` default pool + `Step44StateCapEnabled()`:** reserves `16 GiB` of L1-cache/Rank 1 headroom in `StateCapacityBytes()`, keeping `full_context_sessions=2` instead of `4` and **`VmSwap: 0 kB` on both nodes**; `HY4_NO_STEP44_STATE_CAP=1` opts out and `HY4_STATE_CAPACITY_GIB` overrides the capacity target.
  * **`>=256K` solo tree isolation extended to `StepPrefillBesideDecode`:** `512K` depth decode **`2.5 -> 30.9 tok/s`** (`12.4×`); live `338K + 4×short` mixed load kept `plan=serial-fallback`, `batch_width=1`, `70.7 tok/s`.
  * **`C=5..8` `verify_budget` capped at `T <= 32`:** `ema >= 460` row-cap promotion is restricted to `C <= 4`, plus an isolated bench port -> **Distinct Cold `C8` `102.3 -> 120.4 agg`** (`16.7 med`, `TTFT p95 765 ms`, **`SLO max_streams 4 -> 8`**).
  * **`Step44AutoKvQ8Enabled` default `min_ctx` raised `524288 -> 1048576`:** `512K` stays lossless FP16 `layout 7`; opt-in `HY4_CONTEXT=1048576` still supports `HY4_KV_Q8=auto` -> `-q8kv`.
* **Verified `lcdb-v1.3` (`b102-step44-512k`, `--aligned --max-ctx 524288 --concurrency 1,4,8,16 --require-vision`, seed `20261221`, `0` fairness warnings):**
  * `C1` Think OFF: **`41.39 tok/s`** med (`33.27–51.27`), E2E `40.74`, `TPOT 24.16 ms`, `TTFT 224.46 ms`, `ITL p50/p95/p99 0.03 / 69.30 / 75.71 ms` (`prose 34.63`, `code 43.75`, `json 50.12`, `chinese 38.47`).
  * `C1` Think ON: `41.17 tok/s` med, `TTFT 212.41 ms`, `ITL p99 75.35 ms`.
  * Distinct Cold Concurrency: `C1 37.8`, `C4 84.1` (`TTFTp95 465 ms`), **`C8 120.4 agg · 130.7 ovl · 16.7 med · TTFTp95 765 ms` (`SLO max_streams=8`)**, `C16 154.6 agg · 169.6 ovl · 10.4 med · TTFTp95 1,636 ms`.
  * Shared Prefix Concurrency: `C1 38.1`, `C4 87.2`, **`C8 127.0 agg · 138.6 ovl · 17.2 med · TTFTp95 691 ms` (`SLO max_streams=8`)**, **`C16 167.6 agg · 179.6 ovl · 11.0 med · TTFTp95 1,064 ms`** (`99.27%` avg hit).
  * Prefill / Warm Cache / Depth Decode (`4K..512K`, `1M = SKIPPED_MAX_CTX`): `4K` (`3998`) `923.8 tok/s` · warm `0.315 s (96.9%)` · decode `32.7 tok/s`; `8K` (`8202`) `989.2 tok/s` · warm `0.437 s (97.2%)` · decode `32.6 tok/s`; `16K` (`16196`) `1,115.9 tok/s` · warm `0.172 s (99.8%)` · decode `33.6 tok/s`; `32K` (`32376`) `702.9 tok/s` (post-reboot transient dip; Engram warming) · warm `0.317 s (99.7%)` · decode `36.0 tok/s`; `64K` (`65286`) `1,358.9 tok/s` · warm `0.517 s (99.7%)` · decode `32.1 tok/s`; `128K` (`129329`) `1,412.1 tok/s` · warm `0.671 s (99.8%)` · decode `32.1 tok/s`; `256K` (`258505`) `1,313.1 tok/s` · warm `0.844 s (99.9%)` · decode `33.6 tok/s`; `512K` (`517255`) **`1,283.9 tok/s`** · warm **`2.188 s (99.8%)`** (`restore 507.4 ms`, `9.9×` vs `b101` `21.75 s`, `201×` vs `b100` `440.79 s`) · decode **`30.9 tok/s`** (`12.4×` vs `b101` `2.5 tok/s`).
  * Agent (`16K+5×3K`): avg hit **`85.31%`**, avg TTFT **`2,990.8 ms`**.
  * Quality: `Hard-20` Think OFF **`20/20 (100%)`**, Think ON **`17/20 (85%)`** (`h17, h19, h20`, same as `b100`/`b101`), `RULER 16K..256K` **`75.0%`** (`4/4` NIAH at every depth), `Structured` **`100.0%`** (all 4 regimes), `4K long_degen` `0` degenerate, **`KL vs b100 = 0.00025 nats`** (`First-tok 0.00000`, `Top-1 99.94%`, Lossless/Near-Exact), `Vision 6/6 (100%)`, `med_ttft 509.4 ms`.
  * Remaining honest notes: `1M` context (`1048576`) is now opt-in via `HY4_CONTEXT=1048576` (and optional `HY4_KV_Q8=auto`); `32K` cold prefill had one transient `702.9 tok/s` post-reboot sample (`64K..512K` ran `1,283.9–1,412.1 tok/s`); `Hard-20` Think ON stays `17/20` and `RULER agg_count` stays `False` (identical to `b100`/`b101`).
* **Ops & docs (`ops/hy4-tp2.sh`, `ops/hy4-watchdog.sh`, `ops/env.example.sh`, `ops/start-pair.sh`, `README.md`, `README.zh-CN.md`, `assets/hy4/*.svg`):**
  * `ops/hy4-tp2.sh` defaults `hy4.1` to `DEFAULT_CONTEXT=524288`, raises `Q8_MIN_CTX` to `1048576`, forwards `HY4_STATE_CAPACITY_GIB` when set, and keeps `status` on `http://127.0.0.1:${PORT}/v1/models`.
  * `ops/hy4-watchdog.sh` forwards `HY4_CONTEXT=${HY4_CONTEXT:-524288}` alongside `HY4_SESSIONS=${HY4_SESSIONS:-16}` on restart.
  * `ops/env.example.sh` and `ops/start-pair.sh` document the `16 × 512K` default, optional `HY4_STATE_CAPACITY_GIB`, `HY4_NO_STEP44_STATE_CAP`, and the opt-in `HY4_CONTEXT=1048576` `1M` recipe.

## [gufo-tp2-hy4-flash v1.0.0](https://github.com/kaka86mm/gufo-tp2-hy4-flash/compare/v0.9.0...v1.0.0) (2026-12-26) — b101-step44

Steps 36–44 (`b90..b101`). **`Hy4.1-Flash` + `DFly2.1` on a default `16 × 1M` (`16 × 1,048,576`) lossless FP16 TP2 pool, with `lcdb-v1.3` (`b97 -> b100 -> b101`) reporting `C1` Think OFF `43.29 tok/s` (`TPOT 23.18 ms`, `TTFT 219.90 ms`, `ITL p95 68.32 ms`, `ITL p99 74.12 ms`), `C16 Shared` `162.8 agg · 176.3 ovl · 10.7 med · TTFT p95 1,150 ms` (`+28.0%` agg and `17.3×` lower TTFT p95 vs `b100`), `C16 Distinct` `150.1 agg · 170.2 ovl · 10.5 med · TTFT p95 1,568 ms` (`+21.5%` agg and `13.1×` lower TTFT p95 vs `b100`), `256K` cold prefill `1,348.4 tok/s` (`199.41 s`), `1M` cold prefill `1,098.2 tok/s` (`944.18 s`, `1,036,858` ptok), `256K`/`512K` warm cache `2.0497 s / 100.0%` and `21.7537 s / 100.0%`, sub-8K `256`-tok warm turns `11.0×` faster (`4.612 s / 0.0% -> 0.420 s / 98.5%` at `pt=5975`), and `860` active kernels `PRIV=0`.** The default production mode stays **100% lossless FP16 (`layout 7`)** with `0` warnings / `0` leaks / `0` violations, `Hard-20` Think OFF **`20/20 (100.0%)`** (`med 67.34 tok/s`), `Structured` **`100.0%`** (`JSON 5/5`, `Tool 5/5`, `Refusal OK`), `Vision` **`6/6 (100.0%)`** (`med TTFT 569.1 ms`, `med Decode 58.00 tok/s`, `corrupt_400=OK`, `text_iso=OK`), `4K Long Degen` **`0/3`** (`lineRep=1`), and `Logprobs KL` vs `b97` (`1,430` tok) `✅ Lossless/Near-Exact` (`First-tok KL=0.00000`, `Forward KL=0.00082`, `JSD=0.00020`, `Top-1=99.44%`, `PPL=1.111`, `mean_nll=0.1056`).

* **Step 36 (`b90`/`b91`, zero-DFly2 PLD pre-bypass + opt-in DFly2 `hipGraph` replay):**
  * Zero-DFly2 PLD pre-bypass ships a 19-float TP2 packet, an env-symmetric self-PLD gate, and `O(1)` newest-first lookup so single-stream PLD no longer waits on the DFly2 drafter.
  * Opt-in DFly2 `hipGraph` replay adds a 96-entry graph cache, buffer invalidation, and an atomic ready flag.
* **Step 37 (`b92`/`b93`, `Hy4.1-Flash` + `DFly2.1` drafter via `tools/convert_dfly2_1.py`):**
  * Causal block-8 MLA (`attn_causal`), `fuse012`, low-rank-128 Q8/BF16 `logit_correction` + `scale_and_conf` (3200-dim), and compact batch `base_logits`; `HY4_VARIANT=hy4` rolls back to `Hy4-flash` + `DFly2` under `/data/hy4`.
* **Step 38 (`b94`, `DflyDraftBatch` `hipGraph` + auto-scaled Engram RAM cache + Q8 LC mirror):**
  * `DflyDraftBatch` `B1/B2/B3` `hipGraph` (512-entry cache), auto-scaled mlocked Engram RAM cache (`6,672 MiB` / `67.1M` rows on `>= 96 GiB` hosts, `HY4_ENGRAM_CACHE_MB` override), and the default-ON DFly2.1 Q8 LC mirror.
* **Step 39 (`b95`, default-ON lazy `SessionSam`):**
  * 64-probe-overflow online Suffix Automaton (`2 × 32,768 = 65,536`-token double-buffered, `5,735` oracle checks, `~8.7 MiB` active / `0 B` idle, `+19.75%` audit-log speedup); Rank-0-only DFly / MoE-prune / SAM-graft stay opt-in OFF.
* **Step 40 (`b97`, native `1M` context + zero-`userptr` VMM `state_pages` L1 pool):**
  * Native `1,048,576`-token context, lendable `2 MiB` VMM `state_pages` L1 pool with zero `userptr` (`long_term_pinned_bytes=0`), and the `>512K` `PrefillBesideDecode` lookahead fix.
* **Step 41 (`b98`, 2-bit dithered output-head screen + XOR-swizzled F16 MLA LDS):**
  * `2-bit s^2/27` dithered output-head screen (`56.0 MiB` sketch), XOR-swizzled F16 MLA LDS (`+1.43%` 8K prefill), `InstantiateGraph` fence fix, and cache tail trim / `returns_memory` / `grid_reach`; Track 41A RDMA IRQ/BlockingSync stays opt-in OFF after `-9.0%` falsification.
* **Step 42 (`b99`, anti-jitter FP32 verify AR + deterministic Greedy tree):**
  * FP32 `T <= 16` verify AR alignment, session-slot isolation, `shared_corpus_` isolated OFF by default, `mode=3` `5+2` dual-branch Y-tree PLD + soft cooldown, and the calibrated `N7_F3` Greedy DFly2.1 tree.
* **Step 43 (`b100`, token-healing byte PLD + asymmetric `k_s` + fused Indexer remap):**
  * Byte-aligned token-healing `SessionByteIndex` PLD (`byte_pld.hpp`), asymmetric `C=2..12` `k_s` batch scheduling, RDMA `spin=511/inline=256`, and fused Indexer top-k remap; `AllReduceHostSpan` (`0.00%` neutral) and `>3`-tok GEMV stay opt-in OFF.
* **Step 44 (`b101`, zero-copy `BorrowRowsView`, `C=16` single-pass `batched-w16` & thread-safe `Reset`/`Invalidate`):**
  * Zero-copy `BorrowRowsView` + `512 MiB` unlent floor + idle long-slot reclaim + near-tail `PersistGrid` (`378K` request persisted both `376,832`/`5.91 GB` and `378,180`/`5.94 GB` in `30 ms` chunk-shared, `0` `capture_refused`).
  * Sub-8K `256`-tok in-pass grids (`pt=5975` warm turn `0.0% / 4.612 s -> 98.5% / 0.420 s`, **`11.0×` faster**), `C=16` single-pass `batched-w16` (`16×1M`, `860` kernels `PRIV=0`), `>=128K/256K` depth isolation (`1×378K` + `4×685` coalesced at `32.8–35.2 t/s` in `9.86–10.21 s` vs `37–58 s`), `T=160..287` short-tail SP2 (`-30.1 ms` / `-6.1%` TTFT), opt-in `HY4_KV_Q8=auto` (`>=512K`, `-41.7%` MLA KV) with automatic `-q8kv` cache-dir isolation, and thread-safe `Reset`/`Invalidate` (`current_` clobber removed, `reset_stream_`, `shared_corpus_mu_`, `STRESS_OK 11/11`, `0` errors).
* **`lcdb-v1.3` full 8-section snapshot (`b97 -> b100 -> b101`, default lossless FP16 `16×1M`, seed `20261221`, `0` warnings / `0` leaks / `0` violations):**
  * `C1` Think OFF: `40.61 -> 42.59 ->` **`43.29 tok/s`** (`TPOT 23.18 ms`, `TTFT 219.90 ms`, `ITL p95 68.32 ms`, `ITL p99 115.20 -> 86.60 -> 74.12 ms`; `prose 35.02`, `code 46.56`, `json 48.55`, `chinese 40.73`).
  * `C1` Think ON: `45.68 -> 41.81 -> 40.82 tok/s` (`TTFT 213.63 ms`, `TTFAT 25,290.6 ms`).
  * `Concurrency` `Distinct C16`: **`150.1 agg · 170.2 ovl · 10.5 med · TTFTp95 1,568 ms`** (vs `b100` `123.5 agg · 0.0 ovl · 20,549 ms`; `+21.5%` agg, `13.1×` lower TTFT p95; Distinct `SLO max_streams=4`, `C8=13.8 med` slightly under `15 tok/s`).
  * `Concurrency` `Shared C16`: **`162.8 agg · 176.3 ovl · 10.7 med · TTFTp95 1,150 ms`** (vs `b100` `127.2 agg · 0.0 ovl · 19,899 ms`; `+28.0%` agg, `17.3×` lower TTFT p95; `Shared avg hit = 99.44%` vs `74.13%`; Shared `SLO max_streams=8`).
  * `Cold Prefill 4K..1M`: `4K 1,164.3`, `8K 1,151.1`, `16K 1,329.5`, `32K 1,344.5`, `64K 1,204.0`, `128K 1,303.0`, **`256K 1,348.4` (`199.41 s`)**, `512K 1,164.1` (`462.35 s`), **`1M 1,098.2 tok/s` (`944.18 s`, `1,036,858` ptok)**.
  * `Warm Cache 4K..1M`: **`4K 0.4549 s / 93.4%`** (vs `b100` `2.8744 s / 0.0%`), `8K 0.4878 s / 96.8%`, `16K 0.5468 s / 97.8%`, `32K 0.9364 s / 97.4%`, `64K 2.0221 s / 96.6%`, `128K 2.9170 s / 97.5%`, **`256K 2.0497 s / 100.0%`** (vs `80.4953 s / 73.1%`), **`512K 21.7537 s / 100.0%`** (vs `440.7867 s / 0.0%`), `1M 1,039.38 s / 0.0%` (honest caveat: `1M` warm cache was not retained).
  * `Depth Decode`: `4K..128K` `28.4–37.4 tok/s`, **`256K 30.7 tok/s`** (vs `b100` `11.2`), `512K 2.5` / `1M 5.2` (honest caveat: measured under concurrent external traffic).
  * `Agent 6-turn`: `avg hit=85.32%` (`80.4% -> 89.0%`), `avg follow-up TTFT 3,012.3 ms`, `turn 6 46.5 tok/s`.
  * `Hard-20`: Think OFF **`20/20 (100.0%)`**, `med 67.34 tok/s`; Think ON `17/20 (85.0%)` (`h17, h19, h20`).
  * `RULER 16K..256K`: `75.0%` all 5 depths (`niah4 4/4`, `var True`, `agg False`, `multihop True`, `q2_hit 98.4% -> 99.9%`).
  * `Structured`: `100.0%` all 4 groups (`JSON 5/5`, `Tool 5/5`, `Refusal OK`); `4K Long Degen`: `0/3` degenerate (`lineRep=1`).
  * `Logprobs KL` vs `b97` (`1,430` tok): `✅ Lossless/Near-Exact`, `First-tok KL=0.00000`, `Forward KL=0.00082`, `JSD=0.00020`, `Top-1=99.44%`, `PPL=1.111` (`mean_nll=0.1056`).
  * `Vision`: **`6/6 (100.0%)`**, `med TTFT 569.1 ms`, `med Decode 58.00 tok/s`, `corrupt_400=OK`, `text_iso=OK`.
  * `4x-DGX-Spark-lossless` reference (4× GB10 Pure-FP8, 200G CX-7): `C1 103.35`, `C16 distinct 308.1 (350 ms)`, `1M` cold prefill `16,643.8 tok/s (59.98 s)`.
* **`HY4_KV_Q8` trade-off (opt-in, default lossless FP16 `layout 7`):**
  * `HY4_KV_Q8=1` (`layout 6`, `672 B/row`, `-41.7%` MLA KV) measured `KL=0.00222` / `Top-1=99.51%` vs `b100`, `Hard-20 OFF 18/20 (90.0%)` / `ON 18/20 (90.0%)`, `RULER 75.0%`, `Structured 100.0%`, and `0/3` degenerate, so it stays **opt-in** (`HY4_KV_Q8=auto` enables it only at `>= 512K` via `HY4_KV_Q8_AUTO_MIN_CTX=524288`, and `ops/hy4-tp2.sh` appends `-q8kv` to the cache dir so `layout 6` and `layout 7` never share checkpoints).
* **Verification & live escape hatches (`v1.0.0` · `b101-step44`):**
  * `860` active kernels `PRIV=0`, thread-safety stress `STRESS_OK 11/11` (`0` errors), `0` warnings / `0` leaks / `0` violations, and default `16 × 1M` lossless FP16 with `Hy4.1-Flash` + `DFly2.1`.
  * Master opt-outs `HY4_NO_STEP36`..`HY4_NO_STEP44` (plus the matching `HY4_NO_STEP3x_*` / `HY4_NO_STEP44_*` sub-toggles and `/tmp/hy4-no-step36`..`/tmp/hy4-no-step44` sentinels); opt-in experiments (`HY4_KV_Q8=auto|1`, `HY4_STEP41_*`, `HY4_STEP43_DFLY=1`, `HY4_STEP43_HOST_AR=1`, `HY4_STEP39_*`, `HY4_STEP30_NPU_ARENA2=1`, `HY4_DFLY_Q4K=1`) remain explicit.

## [`gufo-tp2-hy4-flash` v0.9.0](https://github.com/kaka86mm/gufo-tp2-hy4-flash/compare/v0.8.1...v0.9.0) (2026-12-16) — `b89-step35`

Steps 31–35 (`b85..b89`). **Zero-page-cache `O_DIRECT + io_uring` L2 NVMe I/O with 8-lane pipelined Rank 1 disk restore (`2.55×` faster / `-60.8%`, `0.00 MiB` post-restore page cache, `4.49 GB/s` aggregate), post-image multimodal Tree + image-masked PLD decode (`+79.5%` corpus-warm, `39.5 -> 70.9 tok/s`) with a prefix-aware `<= 64`-token ViT slice beside active text decoders (`41.8 -> 51.7 tok/s`, `+23.7%`), unsplit in-pass prefix checkpoints (`+17.1%` `~1.4K` prefill, `+13.3%` `~2.94K`), and zero-spill mid-`T`/indexer/router/ViT stitch kernels (100% active kernels `PRIV=0/VSP=0/SSP=0`).** The default production mode stays **100% mathematically lossless**: canonical greedy hashes **`4K-64` `6f6094b2c58153a6`** (`55.9 tok/s`) and **`4K-256` `bde5b43a5e7985b2`** (`78.0 tok/s`, `ttft = 2.837 s`) are **bit-exact**, `16K` cold prefill sustains **`1,519.4–1,533.8 tok/s`** (`18,318` tok; `b87` peak `1,566.6 tok/s`), `16K` prefix restore (`b387779a789c37fb`) is `0`-bit diff at `31 ms` TTFT, `verify-harness-b7.py` reports **`48/49 PASS` in `60.0 s`** (`19/19` multimodal PASS), all **`8/8`** cache/platform/TP2 unit suites PASS, both ranks report `VmLck = 721,932 kB` and `VmSwap = 0 kB`, and both rank logs carry `0` server exceptions.

* **Step 35 (`b89`, L2 NVMe zero-page-cache `O_DIRECT + io_uring` & 8-lane pipelined Rank 1 disk restore — `src/core/platform`/`src/cache`/`tp_peer_store`/`tp_executor`):**
  * **Platform `DirectIoRing`:** `IORING_REGISTER_BUFFERS` `READ_FIXED`/`WRITE_FIXED` into `hipHostMallocCoherent` pinned staging, a two-step `O_CREAT|O_EXCL` + `fcntl(F_SETFL, O_DIRECT)` `OpenAtDirect`, SQ/CQ error resync, `EINTR`-safe `Truncate`, and a runtime `EINVAL` fallback to buffered I/O so unsupported filesystems never fail boot or restore.
  * **Rank 0 (`DiskStore` + `StreamedStore`):** tail zero-pad + `ftruncate` preserves `100%` backward/forward `.bin` compatibility with zero cache wipe, row+LBA alignment at `lcm(576, 4096) = 36,864 B` (`1,032,192 B` per `1 MiB` lane), the 16-thread `POSIX_FADV_WILLNEED` storm is skipped, and a persistent `RestoreReaderPool` keeps rings warm across turns.
  * **Rank 1 (`TpPeerStore` + `TpExecutor`):** single-DMA `[64B Header | Payload]` `.tps` `O_DIRECT + io_uring` + `ftruncate` recovers `208,670` entries / `67.38 GB` in `1.85 s` (`discarded=0`), upgrading Rank 1 from a 1-thread `QD=1` serial restore to **`8 × 4 MiB` parallel `DirectIoRing` prefetch + 4-deep pipelined SDMA `CopyRowsIn`** (`noexcept` fallback + 1-stream livelock guard).
  * **Same-boot L2 NVMe cold-flash ABBA (`--cache-ram-bytes off`, 12 slots flushed, `40,960` tok = `628.55 MiB`/rank = `1.32 GB` cluster, `0` pre-restore resident pages):** `cache_restore_ms` **`749.29 ms` (`775.65`, `722.92`) -> `293.48 ms` (`268.51`, `318.45`)** (**`2.55×` faster / `-60.8%`**, `4.49 GB/s` vs `1.76 GB/s` cluster aggregate; `24.6K` restore `169.24 ms`), post-restore OS page-cache pollution (`mincore`) **`1,250.11 MiB` -> `0.00 MiB` (`0` pages, `0.0%` on both ranks)**, `0`-bit greedy parity.
* **Step 34 (`b88`, Post-image multimodal Tree + PLD `+79.5%`, ViT 64-row yield `+23.7%`, TP2 half-vocab stitch + subset verify logits & queue/L1 lending):**
  * **Post-image 16-node Tree + image-masked PLD + `rope_delta` commit pooling (`PostImageTreeSafe`):** `MM_CODE` (`image + 256`-tok greedy code) **`85.4 -> 90.9 tok/s`** (`+6.4%`, `0`-bit diff), `MM_TREE` cold **`39.5 -> 43.6 tok/s`** (`+10.4%`), corpus-warm **`39.5 -> 70.9 tok/s`** (**`+79.5%` / `1.79×`**), and 4-stream `MM_BATCH_C4` **`101.1 -> 107.7 tok/s`** (`+6.5%`).
  * **Prefix-aware `<= 64`-token ViT slice yield (`FirstUnencodedImageOffsetInSpan`) beside active decoders:** cuts `worst_itl` **`862.1 -> 771.2 ms`** (`-10.5%`) and lifts active text decode **`41.8 -> 51.7 tok/s`** (**`+23.7%`**).
  * **Zero-spill `hy4_{gather,scatter}_rows_f32` & `hy4_stitch_tp2_vocab_f32` (`VGPR 9..20`, `PRIV=0`):** `M <= 4` half-vocab `197.2 MB` GEMM + `StartSliced` stitch, `M > 4` single `394.4 MB` head + pinned subset D2H (`-83%` D2H; `6×` strict `json_schema` **`123.1 -> 124.8 tok/s`** `+1.4%`, `10G+2JSON` **`240.6 -> 241.6 tok/s`**); batched `OutputHeadBatch` and stack zero-alloc `CollectLogprobs` hold **`49.6 tok/s`** at `top_logprobs=20`.
  * **`--sessions > 8` queue auto-scaling** (`max_pending=24`, `max_connections=44`, `36/36` & `48/48` bursts with **`0` HTTP `503`**) + symmetric L1 RAM lending up to **`24.0 GiB/rank` (`+50%`)** across Rank 0 and Rank 1 (`TpPeerStore::Shed` + `set_shed`).
* **Step 33 (`b87`, Sampled/constrained mixed riders, disk-to-RAM promotion & zero-spill indexer/router):**
  * Sampled & constrained decoders ride `PrefillBesideDecode[Through]` (`0% -> 100%` mixed eligibility; sampled `k=0` active decode **`34.1 -> 36.0 tok/s`** `+5.6%`, `max_itl` **`706 -> 662 ms`** `-6.2%`); hot disk checkpoints promote into L1 RAM (`0.79–1.7 ms`, repeat turns `35–125 ms -> 7.7–11.8 ms` RAM hit); `T <= 128` fused MoE prep (`-1.79%`).
  * Zero-spill `prune_exact_occ_kernel` (`VGPR 254 -> 189`, `LDS 32 -> 16 KiB`, `69/69` `PRIV=0`) and 33-stride `router_topk_lds_kernel` (`PRIV 144 -> 0`, `5/5` `PRIV=0`); `16K` cold prefill peak **`1,566.6 tok/s`**.
* **Step 32 (`b86`, Zero-split in-pass checkpoints & full zero-spill `MlaPrefillFastKernel`):**
  * `kPrefillThrough` / `kBeginInPassCapture` / `kEndInPassCapture` unsplit in-pass prefix capture cuts TTFT **`-14.7%` (`+17.1%` prefill: `1,100.8 -> 1,288.6 tok/s`)** at `~1.4K` and **`-12.0%` TTFT (`+13.3%`: `1,260.2 -> 1,427.8 tok/s`)** at `~2.94K`.
  * `MlaPrefillFastKernel` closes the `heads=16` MLA and `kMulti` `heads=32` SWA (`T >= 65`) dispatch holes (`42/42` `PRIV=0`): `pf=72` sparse MLA **`-30.7%`**, `conc 12` `T=84` **`-28.0%`** MLA / `-4.72 ms/step`.
* **Step 31 (`b85`, Mid-`T` lossless dispatch cliffs & fused ViT `kQkvSplitBf16`):**
  * FP16 heads + WMMA `wv_b` `T <= 127` (**`+4.0%`** at `conc 12` `T=84`), fused iHC `T <= 96` (`+1.4%`), `dense_f16_kernel` `m3/w3` triple `T <= 96` (`24/24` `PRIV=0`); `Bf16GemmWmmaHy4V2<kQkvSplitBf16>` (`VGPR=205`, `PRIV=0`, `0`-bit diff) eliminates `54` `QkvSplitHy4` launches (**`-70.8 ms`** live TP2 `2048²`, `-5.4%` `rocprofv3` GEMM+QKV).
* **review hardenings & Honesty Gate:** every Step 31–35 win shipped default-ON only after same-boot ABBA + `0`-bit parity; `DirectIoRing` adds SQ/CQ error resync, `EINTR`-safe `Truncate`, runtime `EINVAL` fallback and `noexcept` 1-stream livelock guards; `PostImageTreeSafe` keeps multimodal speculation image-masked with `rope_delta` commit pooling; symmetric L1 lending (`TpPeerStore::Shed` / `set_shed`) stays lockstep across TP2 ranks; zero unverified opt-ins were promoted (all unmeasured or environment-specific paths remain opt-in/opt-out under `HY4_NO_STEP31..35*`).
* **verification (`v0.9.0` · `b89-step35`, `--sessions 12`, production lossless FP16 `layout 7`, zero enabled `/tmp/hy4-no-*` toggles):**
  * **Gate 1 — parity:** `4K-64` `6f6094b2c58153a6` (`55.9 tok/s`) and `4K-256` `bde5b43a5e7985b2` (`78.0 tok/s`, `ttft = 2.837 s`) **BIT-EXACT**; `16K` prefix restore `b387779a789c37fb` `0`-bit diff, `31 ms` TTFT.
  * **Gate 2 — harness:** `verify-harness-b7.py` **`48/49 PASS` in `60.0 s`** (`19/19` multimodal PASS).
  * **Gate 3 — cold prefill:** `16K` cold prefill **`1,519.4–1,533.8 tok/s`** (`18,318` tok; `b87` peak `1,566.6 tok/s`).
  * **Gate 4 — decode & L2 restore:** `1×4K` greedy **`78.0 tok/s`** (`bde5b43a5e7985b2`); `40K` cold L2 NVMe restore **`293.5 ms`** (`2.55×` faster, `0.0 MiB` page cache on both ranks).
  * **Gate 5 — kernels, suites, memory & stability:** **`100%`** active kernels zero-spill (`PRIV=0 / VSP=0 / SSP=0`), `8/8` cache/platform/TP2 unit suites PASS, `VmLck = 721,932 kB` and `VmSwap = 0 kB` on both ranks, `0` server exceptions on both rank logs.
* **live escape hatches:** `HY4_NO_STEP31`, `HY4_NO_STEP32`, `HY4_NO_STEP33`, `HY4_NO_STEP34`, `HY4_NO_STEP35` (and the matching `HY4_NO_STEP3x_*` sub-toggles plus `/tmp/hy4-no-step3x` / `/tmp/hy4-no-step3x-*` sentinels), including `HY4_NO_STEP35=1` to revert to buffered L2 NVMe I/O and serial Rank 1 restore; Step 34 lending can be disabled per rank with `HY4_NO_STEP34_L1_LEND=1`, or avoided operationally with `--cache-ram-bytes off` for disk-only L2 runs.

## [`gufo-tp2-hy4-flash` v0.8.1](https://github.com/kaka86mm/gufo-tp2-hy4-flash/compare/v0.8.0...v0.8.1) (2026-12-14) — `b84-step30-fixes`

Post-review boundary hardening for Step 30 (**100% mathematically lossless**, zero throughput regression).

* **graceful-shutdown double-free fix (`src/models/hy4_flash/engine.cpp`):** removed the redundant explicit `hipFree` calls in `Hy4Engine::Impl::~Impl()` for `NewDevice<T>()`-owned tree scratch buffers (`tree_idx_*`, `batch_tree_*`, `tree_top2_*`, `tree_top4_*`), which are already owned and freed by `buffers_`.
* **TP2 lockstep sync for `/tmp/hy4-sampled-root-gap` (`src/models/hy4_flash/engine.cpp`):** appended `root_max_gap` to both the fused (`k1_extra = 27 / 8`) and fallback (`8`-float) `k == 1` control packets so editing `/tmp/hy4-sampled-root-gap` on rank 0 alone can never cause asymmetric `k == 1` frontier sizes or a collective length mismatch at `k == 2`.
* **sampled root priority consistency (`src/models/hy4_flash/engine.cpp`):** gated `t3`/`t4` sampled root fanout on `sv.accept >= branch_min_accept` (matching `t2`), preventing an inversion where custom `/tmp/hy4-sampled-min-accept < 0.22` drops `t2` while retaining `t3`/`t4`.
* **Arena-2 opt-in hygiene & band alignment (`src/models/hy4_flash/npu_offload.cpp`):** `Hy4NpuOffload::Open()` now computes `BuildArena2Layout()` and counts Arena-2 ops only when `HY4_STEP30_NPU_ARENA2=1` (logging `est_arena2_mib=0.00 arena2_ops=0` and keeping `m.loaded = false` on default boots), `EnsureArenaUploaded()` clears Arena-2 `loaded` flags when not opted in, and `Enqueue()` re-rounds `max_rows_override` down to `512`-row bands for Arena-2 ops.
* **cleanup & doc polarity fix (`src/models/hy4_flash/runner.cpp`, `src/models/hy4_flash/engine.cpp`, `docs/models/hy4-flash.md`):** removed unused default-true Step 30 toggle stubs in `runner.cpp` and dead `Step30NpuTier2Enabled()` in `engine.cpp`, refreshed stale `0.15`/`T=8` comments, and corrected the inverted Arena-2 RAM-savings sentence in `docs/models/hy4-flash.md`.

## [`gufo-tp2-hy4-flash` v0.8.0](https://github.com/kaka86mm/gufo-tp2-hy4-flash/compare/v0.7.0...v0.8.0) (2026-12-14) — `b83-step30`

Step 30 (`b83`). **96-row FP16 AR verify cap (Track 1A, `+8.1%` on `conc 12`), register K-prefetch `Bf16GemmWmmaHy4V2` plus 6 fused ViT epilogues (Track 4, `-25.7%` GEMM+EPI and `-8.4%` `2048²` total), and a physics-tightened sampled Top-4 tree on the new zero-spill `hy4_head_top4` (Track 2, `+1.7%` / `+1.0%`), alongside two honest Honesty-Gate rollbacks (Track 1B `DFly2 Q4_K` backbone, Track 3 XDNA2 NPU Arena-2).** The default production mode stays **100% mathematically lossless**: the same canonical `4K-64` (`6f6094b2c58153a6`) and `4K-256` (`bde5b43a5e7985b2`, `76.4 tok/s`, `ttft = 2.823 s`) greedy hashes are **bit-exact**, `hy4_vision_check` reports a **`0`-bit diff at `cos = 1.000000000`** across `992²` / `1024²` / `2048²`, `verify-harness-b7.py` runs **`48/49 PASS` in `55.5 s`** (`19/19` multimodal, `essay decode 164.07 tok/s`, `0` regressions, the same pre-existing `1/49` thinking-length truncation as `v0.7.0`), and all **`19/19`** new kernels are **`PRIV=0 / VSP=0 / SSP=0`**.

* **FP16 AR `96`-row verify cap (`UseArF16`, Track 1A, default ON — `src/models/hy4_flash/engine.cpp`):** raises the `kArAttnOut` / `kArLatent` FP16 all-reduce packet cap **`64 -> 96`** rows so it matches `kMaxVerifyRows = 96`, while preserving the FP32 prefill tails for `T = 97..255` (so `4K-256`'s `T = 254` tail stays on FP32 and bit-exact). Clean no-corpus same-boot ABBA on `conc 12` (`12×0`, `256`-token code): **`253.6 -> 274.2 tok/s`** (**`+8.1%`**); live Gate 3 `conc 12` reaches **`299.3 tok/s`** (`25.2 tok/s` per stream, `ttft_max = 0.64 s`).
* **`Bf16GemmWmmaHy4V2` + 6 fused ViT epilogues (Track 4, default ON — `src/models/hy4_flash/vision_encoder.hip`):** the ViT GEMM gains a register K-prefetch and a peeled last tile (`LDS = 20,480 B`, `VGPR = 156/180`, `PRIV = 0`), and the previously separate elementwise passes collapse into fused `kBiasGeluBf16`, `kBiasResidualF32`, `kInt8Group64` (a width-16 butterfly that writes the `1,232`-byte TP2 INT8 packets directly) and `kBiasErfGeluBf16`. Single-GPU `rocprofv3` at `2048²`: GEMM+EPI **`673.70 -> 500.66 ms`** (**`-25.7%`**) and full ViT total **`2,179.18 -> 1,995.21 ms`** (**`-8.4%`**), both `0`-bit diff. Live TP2 same-boot ABBA: `2048²` **`-72.7 ms`** (`4,215.7 -> 4,143.0 ms`) and `3072²` **`-89.4 ms`** (`11,563.8 -> 11,474.4 ms`), with Gate 1 cold `3072²` at **`11,309.8 ms`** / **`831.2 tok/s`** (vs `v0.7.0`'s `11,778.0 ms`).
* **`hy4_head_top4` + physics-tightened sampled Top-4 tree (Track 2, default ON for sampled single-stream — `src/models/hy4_flash/kernels/rocm/hy4_ops.hpp`, `hy4_f16_mm.hip.cpp`, `src/models/hy4_flash/engine.{hpp,cpp}`, `src/models/hy4_flash/runner.cpp`):** a new zero-spill `hy4_head_top4` head feeds a compact `TIGHT_1.0` sampled tree (`max_nodes = 5`, `k = 3`, `root_gap = 1.0`, `branch_gap = 1.2`, `min_accept = 0.32`) that is selected strictly for `uses_random_sampling() && !constraint`, so greedy and grammar-constrained traffic is untouched. Because a `512`-expert MoE verify row costs roughly **`+1.22 GB`** of expert reads and **`+5.5 ms`**, tight pruning beats wide `N = 16` trees: same-boot no-corpus ABBA gives `temp = 0.7` **`31.82 -> 32.35 tok/s`** (**`+1.7%`**) and `temp = 0.9` **`30.94 -> 31.24 tok/s`** (**`+1.0%`**).
* **Honesty Gate rollbacks (default OFF, opt-in preserved):**
  * **Track 1B — `DFly2 Q4_K` backbone (opt-in `HY4_DFLY_Q4K=1`):** a `Q4_K` drafter backbone lifted `code` **`+0.9%`** but regressed `story` **`-1.7%`**, `4K code` **`-3.9%`** and `conc 12` **`-3.1%`** against Track 1A while adding **`434.5 MiB/rank`** of VRAM, so it stays **OFF** by default.
  * **Track 3 — XDNA2 NPU Arena-2 (opt-in `HY4_STEP30_NPU_ARENA2=1`, `207` ops / `1,296 MiB`):** under `SHEXP_ONLY` thermal steady state the second arena measured **`0.0%..+0.8%`** because the GPU already overlaps `shexp` under `kArLatent` inside the shared `120 W` PPT, while `ROUTED_UP` slipped **`-15.9%`**, `WQA` **`-9.8%`** (it also shifts `4K` hashes) and `WQB` **`-6.7%`**. Default **OFF** saves **`2.53 GiB`** of host RAM and **`~290 ms`** of upload time while keeping the production Arena-0 (`2,045 MiB`, `88` ops) intact.
* **verification (`b83-step30`, `--sessions 12`, production lossless FP16 `layout 7`, zero enabled `/tmp/hy4-no-*` toggles):**
  * **Gate 1 — deterministic parity:** canonical greedy hashes **BIT-EXACT** — `4K-64` `6f6094b2c58153a6`, `4K-256` `bde5b43a5e7985b2` (`76.4 tok/s`, `ttft = 2.823 s`); `hy4_ops_test` `HY4_OPS_OK` and `hy4_vision_check` `0`-bit diff at `cos = 1.000000000` across `992²` / `1024²` / `2048²`; `19/19` new kernels `PRIV=0 / VSP=0 / SSP=0`.
  * **Gate 2 — regression harness:** `verify-harness-b7.py` **`48/49 PASS` in `55.5 s`** (`19/19` multimodal PASS, `essay decode 164.07 tok/s`, `0` regressions; the single remaining item is the same pre-existing thinking-length truncation that `v0.7.0` already carried).
  * **Gate 3 — cold prefill & concurrency:** `16K` cold prefill (`17,882` tok) **`1,534.3 tok/s`** (`11.655 s`, up from `v0.7.0`'s `1,498.7 tok/s`); `conc 12` (`12×0`, `256`-token code) **`299.3 tok/s`** (`25.2 tok/s` per stream).
  * **Gate 4 — single-stream decode:** `1×0 code 512` **`59.9 tok/s`**, `1×0 story 512` **`31.6 tok/s`**.
  * **Gate 5 — cache, memory & stability:** the existing `layout 7` disk checkpoints are reused with **zero invalidation** (`11,430 tok` restored in `48.7 ms`, `TTFT = 52.0 ms`), both ranks report `Locked: 147456 kB × 2`, and both rank logs are clean with `0` errors.
* **live escape hatches:** `HY4_NO_STEP30`, `HY4_NO_STEP30_AR_F16`, `HY4_NO_STEP30_SAMPLED_TREE`, `HY4_NO_STEP30_VIT_GEMM` (or the matching `/tmp/hy4-no-step30*` sentinels), the live sampled-tree knobs `/tmp/hy4-sampled-max-nodes`, `/tmp/hy4-sampled-max-frontier`, `/tmp/hy4-sampled-k`, `/tmp/hy4-sampled-root-gap`, `/tmp/hy4-sampled-branch-gap`, `/tmp/hy4-sampled-min-accept`, and the two opt-in experiments `HY4_DFLY_Q4K=1` / `HY4_STEP30_NPU_ARENA2=1`.

## [`gufo-tp2-hy4-flash` v0.7.0](https://github.com/kaka86mm/gufo-tp2-hy4-flash/compare/v0.6.5...v0.7.0) (2026-12-14) — `b82-step29`

Mixed-load speculative riders with adaptive fairness (default ON), lossless FP16 `512`-row SWA checkpoint trim (`layout 7`) plus `15 s` persistence de-jitter, the `FusedAttentionHy4WmmaV5` ViT attention kernel, and a grammar-constrained speculative-corpus isolation fix (**100% mathematically lossless**). The fused multi-session batch-tree verify ships opt-in and default **OFF** under the Honesty Gate.

* **mixed-load speculation & adaptive fairness (Track 1, default ON — `src/cli/serve/text_generation_scheduler.cpp`, `src/cli/serve/text_model_runner.{hpp,cpp}`, `src/cli/serve/tp_executor.cpp`, `src/ext/text.hpp`, `src/models/hy4_flash/engine.{hpp,cpp}`, `src/models/hy4_flash/runner.cpp`): speculative riders beside an in-flight prefill pass.**
  * Pack `TextMixedDecode::max_tokens` into `TpInstruction::BatchMember::token`, so every active decoder carries its own token budget into a mixed prefill-beside-decode pass instead of idling behind it. PLD + DFly2 drafting now emits `1 + k_i` rows per rider inside the `96`-row verify budget with a live per-rider cap (`/tmp/hy4-mixed-rider-k`, default `5`), `BesideDecodersSlice` is widened `512 -> 768` rows, and `prefer_decode_rounds` adapts to the mixed pass cost (`step_ms >= 350 ms ? 2 : 1`) so a slow pass buys two decode rounds per rider.
  * Same-boot ABBA (`mixed-bench.py parallel 4 1024 16384`): concurrent prefill **`684–697 -> 782–805 tok/s`** (**`+14.9%`**, Gate 3 `831.5 tok/s`) **and** 4-stream interactive decode **`18.7–25.3 -> 38.5–41.0 tok/s`** (**`9.6–10.2 tok/s` per stream, `+57%..+81%`**), carrying `16–24` verified rider tokens per `~750 ms` mixed pass — both directions improve at once, so the fairness win is not traded against cold-prefill throughput.
* **lossless FP16 `512`-row SWA checkpoint trim (`layout 7`, Track 2, default ON) + `15 s` persistence de-jitter (`src/models/hy4_flash/cache_adapter.{hpp,cpp}`, `src/models/hy4_flash/engine.{hpp,cpp}`):**
  * SWA window components are trimmed `4,607 -> 512` rows while every full-attention MLA row stays `100%` lossless FP16 (`1,152 B/row`); the `-swatrim` `state_abi` parity suffix keeps trimmed checkpoints from ever being restored as untrimmed ones (and vice versa) across ranks. `4K` checkpoints shrink **`221.7 -> 88.0 MB`** (**`-60.3%`**, `-133.7 MB`), `8K` to `154.9 MB` (`-47.5%`), `16K` to `318.5 MB` (`-30.6%`) and `48K` to `824.8 MB` (`-14.6%`).
  * Persistence yield widens `2 s -> 15 s` (`87.5%` of the RAM break-out window), removing mid-prefill fsync dips: `51.9K` cold prefill ABBA **`1,472.3 -> 1,512.6 tok/s`** (`-1.02 s`, `0.3%` run variance, `max_yield=15,001 ms`).
* **ViT attention V5 (`FusedAttentionHy4WmmaV5`, Track 4, default ON — `src/models/hy4_flash/vision_encoder.hip`):** adds an 8-VGPR global K/V prefetch, `seg`-major `sVt` staging that eliminates the 9-way LDS bank conflicts, and an unconditional loop-bottom barrier, landing at **`VGPR=234, SGPR=17, LDS=38,144 B, PRIV=0, VSP=0, SSP=0`** with **0-bit diff vs V4** across `992²`/`1024²`/`2048²` parity captures. Uncontaminated live TP2 ABBA (`8/8` `clean=True`): `2048×2048` cold TTFT **`4,205.0 -> 4,074.3 ms`** (**`-130.7 ms` / `-3.11%`**; `-62.4%` vs `v0.4.0`, `-12.5%` vs `v0.6.5`; LRU hit `2,686 ms`), `3072×3072` cold TTFT **`12,295.8 -> 11,778.0 ms`** (`-517.8 ms` / `-4.21%`), and `1024²` `1,216–1,270 ms` cold / `917 ms` LRU hit.
* **fused multi-session batch-tree verify & commit (Track 3, opt-in `HY4_STEP28_BATCH_TREE=1`, default OFF — Honesty Gate — `src/models/hy4_flash/kernels/rocm/hy4_mla_fused.hip.cpp`, `hy4_layer.hip.cpp`, `hy4_indexer.hip.cpp`, `hy4_ops.hpp`, `tests/models/hy4_flash/hy4_ops_test.hip`):** three new zero-spill kernels (`hy4_mla_prefill_tree_multi_f16[_out_half]`, `hy4_compact_tree_kv_batch_f16`, `hy4_indexer_commit_tree_batch`, `hy4_ops_test` `HY4_OPS_OK` `0`-bit diff) batch the per-session tree MLA + KV compact + indexer commit that Step 28 launched serially, beating Step 28 by **`+1.4%..+5.2%`** (`C=6 4K greedy` `116.5` vs `115.7` Linear, `+0.75%`). The `T=30 -> 54` verify-row doubling still trails Linear **`-3.1%..-5.1%`** on `C=6` sampled stories (`79.9–80.8` vs `83.4`, `74.9` vs `78.9`), so the default remains **OFF**.
* **constrained-decode speculative corpus isolation (`src/models/hy4_flash/runner.cpp`, `src/models/hy4_flash/engine.{hpp,cpp}`):** `DflyDraftTree(..., allow_pld = !has_grammar)` stops cross-session `SharedNgramCorpus` tokens from grafting (`sync_pld_mode=1`) into grammar-constrained (`json_schema` / `tools`) draft trees over long server uptime, dropping the `strict json_schema` harness failure.
* **verification (`b82-step29`, `--sessions 12`, production FP16 `layout 7`, zero enabled `/tmp/hy4-no-*` toggles):**
  * **Gate 1 — deterministic parity:** `4/4` canonical greedy hashes **BIT-EXACT** (`6f6094b2c58153a6` cold `58.0 tok/s` / `layout 7` cached `152.9 tok/s`, `16 ms` TTFT; `bde5b43a5e7985b2` cold `76.6 tok/s` / `layout 7` cached `140.5 tok/s`, `19 ms` TTFT).
  * **Gate 2 — regression harness:** `verify-harness-b7.py` **`48/49 PASS` in `68.8 s`** (`strict json_schema` passes cleanly after the `!has_grammar` fix; the single remaining item, `tools multi-turn roundtrip`, is proven byte-identical between `default` and `HY4_NO_STEP29=1` — it hits the `max_tokens=512` cap 4 tokens short under `reasoning_effort=high` and finishes cleanly at `555` tokens with `24 °C / Sunny` under `max_tokens=600`).
  * **Gate 3 — cold prefill:** `4K` `1,459.6 tok/s`, `16K` `1,498.7 tok/s`, `48K` (`50,115` tok) **`1,515.7 tok/s`**.
  * **Gate 4 — decode & concurrency:** `1×4K code 256` `64.1 tok/s`, `1×48K code 256` **`50.8 tok/s`** (new all-time high), `1×48K story 256` `28.7 tok/s`, warm `12×0` `301.0 tok/s` (`ttft_max=0.16 s`, `25.1 tok/s` per stream, zero jitter), warm `12×48K` `220.4 tok/s` (`ttft_max=0.65 s`, `19.0–22.0 tok/s` per stream), mixed `4×1024 + 16K` `782–832 tok/s` prefill / `38.5–41.0 tok/s` 4-stream decode (`9.6–10.2 tok/s` per stream).
  * **Gate 5 — stability & power:** cold boot `READY 65–70 s` (`R0` weights `16.10 s` / `2,991 MiB/s`), `Locked: 147456 kB × 2 (lo dc)` on both ranks, `0` errors on both rank logs, settled idle power `13.08 W` / `16.02 W`.
* **live escape hatches:** `HY4_NO_STEP29` plus `HY4_NO_STEP29_MIXED_SPEC`, `_MIXED_SCHED`, `_SWA_TRIM`, `_PERSIST`, `_FUSED_TREE`, `_VIT_V5` (or the matching `/tmp/hy4-no-step29*` sentinels) and the live tuning files `/tmp/hy4-mixed-rider-k`, `/tmp/hy4-mixed-decode-rounds`, `/tmp/hy4-persist-yield-ms`, `/tmp/hy4-prefill-slice`.

## [`gufo-tp2-hy4-flash` v0.6.5](https://github.com/kaka86mm/gufo-tp2-hy4-flash/compare/v0.6.4...v0.6.5) (2026-12-13) — `b81-step28-fixes`

Post-review boundary hardening, memory/CPU polish, `RDMA_DEV=auto` hardening, and Step 27–28 documentation alignment on top of `v0.6.4` (**100% mathematically lossless**).

* **community GGUF compatibility (`src/models/hy4_flash/kernels/rocm/hy4_dense.hip.cpp`, `src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp`, `src/models/hy4_flash/engine.cpp`): native `F16` `output.weight` / `draft_head` support, safe TP2 fallback guard, and `Q5_K`/`Q6_K`/`Q8_0` routed MoE fallback.**
  * Fix `hy4_head_top2 tp failed` collective abort on community GGUFs (e.g., `F16` `output.weight`) by adding zero-spill `hy4_f16_to_q8_0` (`VSP=0/SSP=0/PRIV=0`) so `MakeQ8Mirror` (`HY4_DRAFT_Q8=1`) converts `F16` heads into `Q8_0` + `dfly=Q4_K` at full speed, and fixing `MakeQ4KFromQ8Mirror` to return empty on non-`Q8_0` inputs with accurate `(dfly=Q4_K)` startup logging.
  * Add zero-spill native `F16Stage` WMMA support to both `hy4_head_argmax` (`tok=1..96`, `VSP=0/SSP=0/PRIV=0`) and `hy4_head_top2` (`single` + `TP2`, `VSP=0/SSP=0`) so `HY4_DRAFT_Q8=0` with `F16` heads also runs at native WMMA speed, and guard TP2 `HeadTop2Rows` / `DflyDraftTree` / `DflyDraftBatchTree` with `HeadTop2Supports(head.type, hidden)` so even exotic head dtypes fall back cleanly to `DenseMatmulN` instead of aborting the TP collective; route `F16` MTP `gate_exps` into `MoeBf16`.
  * Wire `qfn_mmq_{q4_K,q5_K,q6_K,q8_0}_moe_raw` (`MmqMoeRaw`) into `PrefillChunk` and `MoE()` so community `Q5_K_M` / `Q4_K_S` / `Q8_0` GGUFs (whose routed experts use `Q5_K` alongside `F8_E4M3` Engram) run cleanly without modifying the `Q4_K`/`Q6_K` fast path.
* **memory (`src/models/hy4_flash/engine.cpp`): tight per-run `EnsureIndexerScores` pre-allocation in `batch_mode` SP2 + `HY4_CHUNK_TOKENS` bound fix.**
  * Replace the coarse `T * max_existing_pools` upper bound in `batch_mode` SP2 pre-allocation with the exact max across `state_runs` (`run_rows * align8(existing + new_pools + 8) * 4`), preventing up to `2.10 GiB` of permanent VRAM over-allocation when a `512K` warm continuation batches alongside a short cold prompt.
  * Make `scratch_chunk_tokens()` return `chunk_tokens_` whenever `HY4_CHUNK_TOKENS < 4096` so explicitly lowered chunk sizes honor their own memory bound instead of silently widening to `4,608`.
* **opt-in batched mini-tree (`src/models/hy4_flash/engine.{hpp,cpp}`, `src/models/hy4_flash/runner.cpp`): TP2 collective sync & 16-node path hardening.**
  * Widen `BatchTreeDecision::path_nodes[8 -> 16]` and `SyncBatchTreeDecisions` (`kWordsPerSess = 3 + kMaxTreeNodes`, `acc <= 15`, compile-time `static_assert`), cap `apply_partial_pld` to `min(15, 64 / draft_states.size() - 1)`, and fold `engine_->CanDflyBatchTree()` into `SyncRank0Flag(...)` so an asymmetric toggle can never desync ranks before the collective barrier (opt-in `HY4_STEP28_BATCH_TREE=1` remains default OFF).
* **vision (`src/models/hy4_flash/vision_prompt.cpp`): 48 KiB fast compressibility probe for Format V2.**
  * Probe three `16 KiB` slices (top/middle/bottom) before running full-image `Z_BEST_SPEED` DEFLATE on images `>= 256 KiB`, skipping full compression in `< 1 ms` (instead of `~166 ms` CPU) on genuinely incompressible high-entropy payloads before emitting raw `codec = 0`.
* **scheduler (`src/cli/serve/text_generation_scheduler.cpp`):** remove unreachable dead branch after `PollRestoring()` (which already drains `restoring`).
* **ops (`ops/hy4-tp2.sh`, `tools/hy4/hy4-tp2.sh`): harden `RDMA_DEV=auto` paired-rail selector.**
  * Numerically sort `usb4_rdma*` via `sort -V` with `[[ "$idx" =~ ^[0-9]+$ ]]` validation, verify both rail ports report `ACTIVE` in `/sys/class/infiniband/*/ports/1/state`, and check matching PCI device + GUID prefix with consecutive rail-pair suffix (`0x${g1##*:} == 0x${g0##*:} + 1`).
* **docs & visuals:** backfill Steps 27–28 (`v0.6.1`–`v0.6.5`, including Verified Negative #13) into `docs/hy4-flash/OPTIMIZATION*.md`, `docs/hy4-flash/OPERATOR_OPTIMIZATION_GUIDE*.md`, `docs/models/hy4-flash.md`, and re-badge `assets/hy4/hero-banner.svg` to `v0.6.5 · b81-step28`.
* **verification (`b81-step28-fixes`):**
  * **Unit tests & single-host `gfx1151` GPU parity:** `hy4_flash_vision_prompt_test`, `cache_retention_test` (`43/43`), `mem_ledger_test`, and `tp_control_test` all PASS; standalone `gfx1151` GPU `F16` head parity suite (`hy4_f16_to_q8_0` max err `2.19e-3`, `hy4_head_argmax(F16)` `tok=1/6/17/65/96`, `hy4_head_top2(F16)` single+TP2 `tok=1/6/16`, `VSP=0/SSP=0`) and `Q5_K` MoE parity suite (`qfn_mmq_q5_K_moe_raw` `gate`/`down` `T=1/7/32` + `qfn_mmq_moe_vec(Q5_K)` `T=1`, `cos >= 0.9999906`, `rel_l2 = 4.0e-4..4.4e-3`, `0` NaN) all PASS.
  * **Dual-host live verification:** `b81` Step 28 boundary-hardening build verified dual-host cold boot `READY 65 s` (`R0 64.4 s` / `R1 59.8 s`, `event_leases=217`, `Locked: 147456 kB × 2 (lo dc)`, L2 recovery `351 ms` / `138,631` entries / `discarded=0`), **`verify-harness-b7.py` `49/49 PASS` in `65.5 s`** (`essay decode=41.55 tok/s`), opt-in `HY4_STEP28_BATCH_TREE=1` `C=2` greedy & sampled `T=0.7` smoke (`0` errors), `2048²` smooth + `1024²` incompressible noise (`3.14 MiB`) clean raw fallback, zero errors on both ranks, and settled idle power **`13.01 W` / `15.09 W`** (`4/4` canonical greedy hashes `6f6094b2c58153a6`, `bde5b43a5e7985b2` verified on `b80`; the additive `F16` head + `Q5_K` MoE branches leave the `BF16`-head / `Q4_K`/`Q6_K` fast paths untouched).

## [`gufo-tp2-hy4-flash` v0.6.4](https://github.com/kaka86mm/gufo-tp2-hy4-flash/compare/v0.6.3...v0.6.4) (2026-12-13) — `b80-step28`

Batch-mode SP2 RDMA/compute overlap, 4K multi-prefill burst coalescing, burst-aware parallel async L1 RAM restore (with upstream TP2 transfer-lease & Step 27 96-row indexer bug fixes), lossless ZLIB V2 vision wire compression + elastic `<= 4,607` single-chunk 2048² vision prefill, and zero-spill `routed_f16_64`/`routed_f16_wide` MoE kernels (**100% mathematically lossless**).

* **`batch_mode` SP2 pipeline & 4K pure-burst multi-prefill coalescing (`src/models/hy4_flash/engine.cpp`, `src/cli/serve/text_generation_scheduler.cpp`, `tests/cli/text_generation_scheduler_test.cpp`):**
  * Extend `use_sp2_pipe` (`T >= 256`, overlapped RDMA AllReduce + compute) to `batch_mode` (`PrefillBatchMulti` and `PrefillBesideDecode`), synchronized via `SyncRank0Flag`, reusing `b_rope_pos_`, linear `sp2_kv_all_` with per-run SWA/MLA scatter, per-run sparse/dense `_out_half` attention + DFly2 taps, and final `b_hc_state_` tail/verify row gather.
  * Widen `StepPrefillBatch` pure-prefill burst budget (`decoding.empty()`) from `1,024 / 2,048` to `2,048` tokens/req and `4,096` total rows/pass (retaining `2,048` rows beside active decoders), covered by `TestBatchedPrefillWidensForPurePrefillBurst`.
* **burst-aware parallel async L1 RAM restore & TP2 transfer-lease fix (`src/cli/serve/text_generation_scheduler.cpp`, `src/cli/serve/tp_executor.{hpp,cpp}`):**
  * Automatically enable `AcquireDeferred` + `PollRestoring` parallel SDMA RAM restore on idle multi-request bursts (`!running && (QueuedCount() >= 1 || !restoring.empty())`).
  * Fix missing `CreateComponentCacheResourcesForSessions` override in `TpMirroredRunner` and missing `state_count` forwarding in `TpExecutor`: previously both TP2 ranks dropped `sessions=12` and defaulted to `event_leases=64` (exhausting `TransferBatch(16)` after 4–5 concurrent deferred restores and falsely quarantining healthy checkpoints); both ranks now allocate `PlanComponentTransfers(12)` = **`217` event leases** (`0` restore failures or quarantines).
* **Step 27 96-row indexer guard fix (`src/models/hy4_flash/kernels/rocm/hy4_indexer.hip.cpp`):**
  * Fix `SelectBatchMultiImpl` rejecting `T = 65..96` (`n_tokens > kPruneMaxRuns` where `kPruneMaxRuns = 64`) after Step 27 widened `Hy4IdxMultiMeta::tok_*` and `kBatchMetaMaxTokens` to `96`; add `kPruneMaxMultiTokens = 96` with `static_assert`s against `Hy4IdxMultiMeta` (`65/65` kernels `PRIV=0/VSP=0/SSP=0`).
* **lossless ZLIB vision wire Format V2 & elastic `<= 4,607` single-chunk prefill (`src/models/hy4_flash/vision_prompt.cpp`, `src/models/hy4_flash/extension.cmake`, `tests/models/hy4_flash/vision_prompt_test.cpp`, `src/models/hy4_flash/engine.{hpp,cpp}`, `src/models/hy4_flash/runner.cpp`):**
  * Add `kHy4ImageContextFormatV2 = 2` (`Z_BEST_SPEED` DEFLATE for payloads `>= 4,096 B`, clean `codec=0` raw fallback if incompressible, `kMaxImagePixels` 64 MP check, backward-compatible V1/V2 decode) cutting control-link image wire traffic **35.8×** at `2048×2048` (`12.58 MB -> 351 KB`) and **36.0×** at `3072×3072` (`28.31 MB -> 786 KB`).
  * Preserve `ChunkTokens() == 4096` (100% bit-identical L2 cache identity `;chunk=4096`), enlarge prefill scratch to `4,608` (`ar_chunk_floats_ = 2304 × 3072`), and cap `ElasticChunkTokens()` to `min(4608, SwaRows() = 4607)` so cold `2048×2048` (`4,189–4,201` tokens) executes in a single pass instead of `4,096 + ~100`.
* **zero-spill `routed_f16_64_kernel` & scratch-free `routed_f16_wide_kernel` (`src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp`):**
  * Add `KLoop<..., kLazyWeight=true>` eliminating all `VSP=43..85` spills across all `6` production Q4K/Q6K `routed_f16_64_kernel` variants (`1.23×–1.81×` faster microbench, bit-exact), and uniform `if (t < live)` eliminating `PRIV=416` (`410` scratch ops) and all `6` `-Wpass-failed=transform-warning` diagnostics across all `9` `routed_f16_wide_kernel` variants (`PRIV=0/VSP=0/SSP=0`). Keep `kind=128` (`hy4_f16_routed_coalesced`, 2 WGs/CU) as production dispatch because `kind=128` stays faster on `gfx1151`.
* **Honesty Gate — `C=2..6` batched mini-tree speculative decoding defaulted OFF (Verified Negative #13):**
  * Shared DFly2 5-layer backbone + `hy4_head_top2` batched mini-tree improved acceptance/round by `+10%..+26.5%` (4/4 exact parity), but serial per-session tree MLA + KV compact + indexer tree commit overhead yielded `-0.9%..-3.9%` greedy (`-5.8%` sampled) net tok/s. Retained behind opt-in `HY4_STEP28_BATCH_TREE=1` / `/tmp/hy4-step28-batch-tree`, defaulted **OFF**.
* **ops hardening (`ops/hy4-tp2.sh`, `tools/hy4/hy4-tp2.sh`):**
  * Add paired-rail (`rail=0+1`, same PCI device & GUID prefix) `auto` USB4 RDMA device selection so Rank 1 automatically binds to the live USB4 RDMA link if an orphaned `usb4_rdma0` remains after a peer hard reset.
* **same-boot ABBA & five-gate verification (`HY4_SESSIONS=12`, corpus/PLD isolated for ABBA, zero errors on both ranks):**
  * **32K Warm Agent `C=12` (4-way ABBA)**: TTFT P50/P95 **`1,724.0 / 1,728.1 ms -> 1,372.7 / 1,376.0 ms`** (**`-20.4%` / `-351.3 ms`**; Track 5 alone `-9.5%`, Track 1 alone `-5.6%`).
  * **1K Cold Burst `C=12`**: TTFT P50 **`5,481.5 -> 5,039.5 ms`** (`-8.1%`), **P95 `11,306.8 -> 8,244.2 ms`** (**`-27.1%` / `-3.06 s`**), AggOut **`56.2 -> 64.2 tok/s`** (**`+14.2%`**).
  * **Mixed `4× Interactive + 1× 16K Cold`**: 16K TTFT **`20,793.7 -> 18,834.9 ms`** (**`-9.4%` / `-1.96 s`**), interactive TTFT P50 **`373.9 -> 336.2 ms`** (`-10.1%`), **ITL P95 `682.9 -> 619.0 ms`** (**`-9.4%`**).
  * **Steady `12×0` Decode**: **`152.1 -> 157.6 tok/s`** (`+3.6%`, zero regression).
  * **Cold Vision `2048×2048`**: **`4,381.8 -> 4,257.1 ms`** (`-124.7 ms`, `-2.8%`; `3072×3072` non-prompt wire overhead `-74.5 ms`).
  * **Gates**: `verify-harness-b7.py` **`49/49 PASS` in `61.8 s`** (`0` failures); cold text greedy **`4/4` bit-exact** + `2048×2048` vision **`match=True`**; `16K` cold prefill **`1,495.0 tok/s`**, `48K` **`1,478.9 tok/s`**, `12×0` (`256` tok, `HY4_THINK=off`) **`311.4 tok/s`**; `hy4_flash_vision_prompt_test` / `cache_retention_test` (`43/43`) / `mem_ledger_test` / `tp_control_test` all PASS; idle power **`14.02 W` / `15.04 W`**.
  * Live escape hatches: `HY4_NO_STEP28`, `HY4_NO_STEP28_BATCH_SP2`, `HY4_NO_STEP28_ELASTIC_CHUNK`, `HY4_NO_STEP28_VIS_COMP`, `HY4_NO_STEP28_ASYNC_RESTORE` (and matching `/tmp/hy4-no-step28*` sentinels); opt-in `HY4_STEP28_BATCH_TREE=1`.

## [`gufo-tp2-hy4-flash` v0.6.3](https://github.com/kaka86mm/gufo-tp2-hy4-flash/compare/v0.6.2...v0.6.3) (2026-12-13) — `b79-step27-conc-ttft`

Concurrent TTFT, multi-prefill coalescing, 96-row adaptive speculative verification, and long-context batched DFly2 tap preservation release (**100% mathematically lossless**, zero regressions across all sub-feature ablations).

* **multi-request batched prefill (`src/ext/text.hpp`, `src/cli/serve/tp_control.{hpp,cpp}`, `src/cli/serve/tp_executor.{hpp,cpp}`, `src/cli/serve/text_model_runner.{hpp,cpp}`, `src/cli/serve/text_generation_scheduler.cpp`, `src/models/hy4_flash/engine.{hpp,cpp}`, `src/models/hy4_flash/runner.cpp`):**
  * Add `TpInstructionOp::kPrefillBatch = 23` (bumping TP control protocol `kVersion` `24 -> 25` to wire-encode `TpBatchMember::position`), `TpMirroredRunner::PrefillBatch`, `TpExecutor::ExecutePrefillBatch`, `TextRunnerPool::PrefillBatch` (read-only pre-validation before any state mutation), `StepPrefillBatch` coalescing up to `12` waiting short/medium prompts (`<= 1,024` tokens/req, `<= 2,048` rows/pass), and `Hy4Engine::PrefillBatchMulti` running per-finished-slice `OutputHead` logits in the same pass.
* **immediate first-token SSE preview, lone-token/SRPT priority & final-token mixed pass (`src/sched/policy.cpp`, `src/cli/serve/text_generation_scheduler.cpp`, `src/cli/serve/text_model_runner.cpp`, `src/cli/serve/tp_executor.cpp`, `src/models/hy4_flash/engine.cpp`, `src/models/hy4_flash/runner.cpp`):**
  * Add `PublishImmediateFirstTokenPreview` right when any request finishes prefill (cache hit, `StepPrefill`, `StepPrefillBatch`, or `StepPrefillBesideDecode`) while explicitly excluding preview-holding requests from riding `StepPrefillBesideDecode` until their first decode advance.
  * Update `Policy::Next` to prioritize `remaining_tokens <= 1` (`lone_token`) and shortest-fit single-pass prompts over FIFO, and add `mixed_prefill_final_token` / `want_prefill_logits` so `PrefillBesideDecode` can finish a prompt's final token and capture its logits in-place (with `SyncRank0Flag` across ranks on all Step 27 runner switches to prevent asymmetric-toggle deadlocks).
* **96-row batched verify + adaptive per-session draft width & `T>=128` batch FP16 heads (`src/models/hy4_flash/kernels/rocm/hy4_ops.hpp`, `hy4_f16_mm.hip.cpp`, `engine.{hpp,cpp}`, `runner.cpp`):**
  * Raise `kMaxVerifyRows`, `kMaxBatchVerifyRows`, `kBatchMetaMaxTokens`, and `HeadArgmaxScratch::kMaxTokens` from `64` to `96` (looping `hy4_head_argmax` in `<= 64`-row chunks; gfx1151 ELF audit confirms **`PRIV=0 / VSP=0 / SSP=0`** across every `head_argmax_*` kernel) with a per-session rolling acceptance EMA (`batch_acc_milli_`) dynamically sizing `K in {2, 3, 4, 6}` for `C >= 6`.
  * Enable `_out_half` FP16 attention heads and `use_half_pipe` `heads_is_half` in `batch_mode` for `T >= 128`, lowering the batch-mode XDNA2 NPU offload threshold from `512` to `256` rows.
* **long-context batched DFly2 sparse-tap bugfix (`src/models/hy4_flash/engine.cpp`):**
  * Fix a pre-existing bug in `PrefillBatchRows` that unconditionally clobbered `state->dfly_tap_rows = 1` before `PrefillChunk`, causing `CommitBatchSpecState` to zero `dfly_tap_rows` whenever a batched session at `pos >= 2048` accepted `>= 1` draft token (degrading next-cycle DFly2 attention to `[0..2047]`); preserve per-session verify tap counts (`<= 16`) and capture only the final row tap on multi-row prefill slices.
* **live escape hatches:** `HY4_NO_STEP27` (`/tmp/hy4-no-step27`), `HY4_NO_STEP27_TTFT`, `HY4_NO_STEP27_MULTIPREFILL`, `HY4_NO_STEP27_BATCH_PREFILL`, `HY4_NO_STEP27_MIXED_FINAL`, `HY4_NO_STEP27_VERIFY96`, `HY4_NO_STEP27_BATCH_HALF`.
* **verification (`b79-step27-conc-ttft`, `HY4_SESSIONS=12`, same-boot ABBA `OFF -> ON -> ON -> OFF` + corpus-isolated ablation):**
  * **Steady `C=12` (`~62 in / 256 out`):** TTFT P50/P95 **`3,331/3,334 -> 811/813 ms`** (**`-75.7%` / `4.11x`**), AggOut **`129.5 -> 141.5 tok/s`** (**`+9.3%`**; ABBA mean `+13.0%`).
  * **32K Warm Agent `C=12` (`99.9%` hit):** TTFT P50/P95 **`3,960/3,967 -> 1,322/1,327 ms`** (**`-66.6%` / `3.00x`** vs warm-corpus OFF; **`-84.3%`** vs cold-corpus OFF), AggOut **`109.2 -> 120.8 tok/s`** (**`+10.6%`**; ABBA mean `+23.7%`).
  * **1K Cold Burst `C=12` (`256 out`):** TTFT P50/P95 **`16,836/16,839 -> 6,296/10,852 ms`** (**`-62.6%` / `2.67x`** P50), AggOut **`77.7 -> 89.2 tok/s`** (**`+14.8%`**; ABBA mean `+21.1%`).
  * **Mixed `4x Interactive + 1x 16K Cold`:** Interactive TTFT P50 **`1,044 -> 433 ms`** (**`-58.5%` / `2.41x`**), 16K cold TTFT **`25,625 -> 25,008 ms`** (`-2.4%`).
  * **Single-stream & gates:** cold `16K` **`1,498.6 tok/s`**, cold `48K` **`1,480.4 tok/s`**, `12x0` **`298.3 tok/s`** (`TTFT P50 631 ms`), concurrent `2x 2048x2048 + 2x text` **`4/4 ok` & `2/2` visual PASS**, isolated cold greedy parity **`4/4` bit-exact**, **`verify-harness-b7.py` `49/49 PASS` in `64.9 s`**, all Linux & macOS unit tests green (`sched_policy_test`, `cache_retention_test` 43/43, `mem_ledger_test`, `tp_control_test`, `tp_executor_test`).

## [`gufo-tp2-hy4-flash` v0.6.2](https://github.com/kaka86mm/gufo-tp2-hy4-flash/compare/v0.6.1...v0.6.2) (2026-12-12) — `b78-step26-tp2-2048fix`

Targeted TP2 multimodal reliability & concurrency bugfix release on top of `v0.6.1`. Fixes the real `2048x2048` Rank 0 -> Rank 1 TCP control-channel deadlock, prevents concurrent mixed-prefill from skipping vision embedding injection, and restores the RDMA worker spin window after TP2 ViT encoding.

* **TP2 control (`src/cli/serve/tp_control.cpp`, `src/cli/serve/inference_backend.cpp`, `tests/cli/tp_control_test.cpp`): eliminate `2048x2048` (`12 MiB` raw RGB) Rank 0 -> Rank 1 deadlock.**
  * Previously, `ClearReceiveTimeout` cleared only `SO_RCVTIMEO` after the handshake while leaving `SO_SNDTIMEO = 30 s` armed forever, and Rank 1's single sequential `ReceiveCommand() -> Execute()` loop stopped reading TCP during long prefills/vision passes. A `12 MiB` image frame exceeding Linux's `4 MiB` `wmem_max` could block Rank 0's `SendAll` past `30 s`, fail with `EAGAIN` after writing a partial `~4-6 MiB` prefix without tearing down the socket, and cause the next `TPC1` header to land inside the half-written pixel payload — permanently deadlocking Rank 1 in `RecvAll` and Rank 0 in RDMA.
  * `SetStartupSocketOptions` now requests `16 MiB` `SO_SNDBUF`/`SO_RCVBUF`; `ClearIoTimeouts` clears **both** `SO_RCVTIMEO` and `SO_SNDTIMEO` post-handshake (relying on TCP keepalive for dead-peer detection); `SendAll`/`RecvAll` capture `errno` first and call `Interrupt()` on any partial-frame failure (`sent > 0` / `received > 0`) so a desynchronized framing stream can never stay open.
  * Rank 1 (`InferenceBackend::run_worker`) now drains `TpControlChannel` on a dedicated reader thread into a bounded FIFO (`64` commands / `256 MiB` payload, always admitting into an empty queue, with an RAII `ReaderGuard` that interrupts and joins cleanly on every exit path), keeping `12-27 MiB` image frames off the executor thread.
  * Added a `12 MiB` delayed-worker (`2x` startup timeout) + follow-up frame integrity regression test to `tp_control_test` (confirmed to reproduce the deadlock against the pre-fix code and pass cleanly on both macOS and Linux).
* **multimodal scheduling (`src/models/hy4_flash/engine.{hpp,cpp}`, `src/models/hy4_flash/runner.cpp`): guard `PrefillBesideDecode` against vision prompts.** Add `Hy4Engine::HasVisionPrompt(const State&)` (`vision_prompt != nullptr || HasVisionRope()`) and have `Hy4TextRunner::PrefillBesideDecode` return `{.supported = false}` symmetrically on both ranks whenever the incoming prefill carries a vision prompt, so concurrent `2048x2048` requests beside active decoding always execute `InjectImageEmbeddings` + M-RoPE on plain `Prefill` instead of skipping vision embeddings in `batch_mode` while already-decoding vision sessions continue to batch cleanly beside text prefills.
* **RDMA worker (`src/models/qwen38_flash_next/kernels/rocm/verbs.cpp`): fix `jobs_pending_` underflow in `Ibrverbs::StartPartial`.** Increment `jobs_pending_` when pushing a started exchange (mirroring `QueuePartial`), matching `Work()`'s unconditional `fetch_sub(1)` so overlapped TP2 ViT `EncodeTp2` calls (108 `StartPartial` exchanges per `2048x2048` image) no longer underflow `jobs_pending_` to `UINT64_MAX` and bypass the 2 ms RDMA spin window on subsequent decode collectives.
* **verification (`b78-step26-tp2-2048fix`):** all 5 C++ test binaries PASS on Linux (`tp_control_test` incl. 12 MiB delayed-worker test, `tp_executor_test`, `tp_instruction_latency_test`, `cache_retention_test`, `mem_ledger_test`); dual-host cold boot `62.88 s` (R0) / `59.05 s` (R1), L2 recovery `93,005` entries / `67.35 GB` (`discarded=0`, `328 ms`), `Locked: 147456 kB x 2` (`lo dc`) on both ranks; live 4-way concurrency stress test (`19.5K` cold text prefill + active `220`-tok greedy decode + two concurrent `2048x2048` `12 MiB` images under `active_decode_prefill_chunks=9`) completed with **0 deadlocks** and 100% pixel-accurate visual descriptions on both images; isolated cold `2048x2048` TTFT `4,230.2 ms`; post-ViT single-stream greedy decode `99.9 tok/s` (`218/218` accepted); **`verify-harness-b7.py` `49/49 PASS` in `62.5 s`** (`essay decode 40.57 tok/s`).

## [`gufo-tp2-hy4-flash` v0.6.1](https://github.com/kaka86mm/gufo-tp2-hy4-flash/compare/v0.6.0...v0.6.1) (2026-12-12) — `b77-step26-hardening`

Boundary-hardening maintenance release on top of Step 26 (`v0.6.0`). Closes all three asymmetric-toggle / boot-parity TP2 boundary cases, fixes speculative acceptance telemetry above `100%`, aligns single-stream grammar constraints with batch PLD, and eliminates multi-session fence fragmentation in the cross-session suffix corpus.

* **vision (`vision_encoder.{hpp,hip}`, `engine.cpp`): lockstep 12-byte `use_int8_ar` vote + small-window guard.** Extend `SyncTpVitDecision` from 2 to 3 floats (`enable`, `cache_hit`, `use_int8_ar`) so an asymmetric `/tmp/hy4-no-step26-vitar` or `HY4_NO_STEP26_VITAR=1` on one rank forces both ranks onto lockstep BF16 `EncodeTp2` (invalidating any one-sided INT8 cache hit when the ranks disagree) instead of diverging RDMA packet sizes; also throw explicitly if `MaxPartialBytes() < 1,232 B`. Live two-host test (`2048x2048` with `/tmp/hy4-no-step26-vitar` on Rank 1 only): `2/2` `200 OK` (`4.81 s`, `5.22 s`) with zero RDMA hangs; symmetric INT8 cold `4,312.3 ms` -> LRU hit `86.2 ms`.
* **speculation (`engine.{hpp,cpp}`, `runner.cpp`): asymmetric PLD verify safety, real drafted telemetry, grammar parity, buffered batch corpus.**
  * Trust Rank 0's broadcast chain length unconditionally on `pld_bypass_used` (`linear_cap = pld_bypass_used ? kMaxPldChain : k`) so an asymmetric `/tmp/hy4-no-step26-pld` on Rank 1 never mismatches the verify row count (`T = 16` vs `T = 7`). Live test with `/tmp/hy4-no-step26-pld` on Rank 1 only: `200 OK` at `96.1 tok/s` (`avg_draft_w = 9.35`, `360` tokens in `3.77 s`).
  * Return the real drafted width from `Hy4Engine::SpeculativeDecode` to `runner.cpp` so 15-token PLD cycles report true `draft_tokens` and feed accurate rates into Step 21's acceptance EMA (`65/65` logged cycles `max_acceptance_pct = 100.00%`, `0` entries `> 100%`, down from `193.3%` in `v0.6.0`).
  * Exclude `has_grammar` from single-stream `can_pld_bypass` to match batch PLD (`HasConstraint()`), keeping JSON-schema and tool-call streams on Step 20 grammar fast-forward + DFly2 tree repair.
  * Add per-`State` `corpus_buf` staging (`>= 32`-token flushes on Rank 0, flushed on `Reset` / single-stream transition, trimmed on `ReconcilePosition`, cleared on `BeginRowRestore`) plus `PrefillBesideDecode` prompt-slice ingestion so concurrent `2..12`-session batches build contiguous runs in `SharedNgramCorpus` instead of fencing every 2–5 tokens.
  * Replace the hardcoded `dfly_batch_pinned_ + 64` staging offset with `kDflyBatchPinnedWords` / `kDflyBatchMetaPinOff` and compile-time `static_assert`s; refresh stale `1..8` comments in `hy4_ops.hpp` and `engine.cpp` to `1..12`.
* **TP2 control (`tp_control.{hpp,cpp}`, `inference_backend.cpp`, `runner.cpp`, `tests/cli/tp_control_test.cpp`): boot-time `state_abi` parity handshake.** Suffix `Hy4TextRunner::Descriptor().state_abi` with `-q8kv` when `HY4_KV_Q8=1` is active and verify `state_abi` equality during `TpControlChannel::Handshake` (bounded to `256 B`), failing fast before `/ready` if only one rank boots in `Q8_0` KV mode.
* **verification (`b77-step26-hardening`):** all 5 C++ test binaries PASS (`tp_control_test` incl. `state_abi` mismatch/match, `tp_executor_test`, `tp_instruction_latency_test`, `cache_retention_test`, `mem_ledger_test`), ELF audit `VSP=0, SSP=0, SCR=0` across all ViT kernels, `verify-harness-b7.py` **`49/49 PASS` in `61.5 s`**, `mixed-bench parallel 16K` `17` mixed passes OK, `12`-way concurrency `12/12` OK, `288 MiB` RDMA `mlock` (`lo dc`) verified on both ranks.

## [`gufo-tp2-hy4-flash` v0.6.0](https://github.com/kaka86mm/gufo-tp2-hy4-flash/compare/v0.5.3...v0.6.0) (2026-12-12) — `b76-step26`

Step 26 (`b76`). **12-session fused pool (`385.9 tok/s` short burst / `257.1 tok/s` `12x48K` warm agent fleet, `+66%`), 100% lossless 15-token PLD + cross-session suffix corpus + wide-tree (`16/6`) speculation, ViT INT8 overlapped TP2 AllReduce + `FusedAttentionHy4WmmaV4` (`320x64`), and opt-in `Q8_0` MLA KV (`HY4_KV_Q8=1`).** The default production mode stays **100% mathematically lossless** (FP16 KV, `layout 5`, `--sessions 12`): the same `4/4` bit-exact greedy hashes (`6f6094b2c58153a6`, `bde5b43a5e7985b2`, `b5b55958bb9d84e9`, `f666668cbdeaa821`), `49/49` API + multimodal gates in `62.4-64.4 s`, and zero `/tmp/hy4-no-*` toggles. Every A/B row below is same-boot ABBA on the final binary (`12 x 512K` sessions, `16 GiB` L1 RAM + `64 GiB` L2 NVMe per rank).

* **pool (`tp_control.cpp`): 12-session fused concurrency pool (`sessions 6 -> 12`).** Raise `kMaxBatchMembers` (`8 -> 16`), `kMaxBatchSessions` / `kDflyMaxSessions` (`6 -> 12`), the `Hy4DflyMlaMeta` / `Hy4DflySlotMeta` session tables (`8 -> 12`), `SupportedPlans` (`2..12`) and `max_yield_decode_width = 12`, so both `hy4_dfly_mla_f16` and `hy4_dfly_slot_prep_batch` execute fused across all 12 sessions (`VSP=0, SSP=0, SCR=0`). `conc 12` (`256 0 code`, 100% lossless) **`385.9 / 384.6 tok/s`** (`32.2 tok/s` per stream, `ttft_max = 0.09-0.11 s`, `3,072` tokens in `7.93 s`, **`+66.5%` / `1.66x`** vs `v0.5.3`'s `conc 6` ceiling of `231.8 tok/s`); `conc 6` **`240.5 tok/s`** (`40.1 tok/s x 6`, `ttft_max = 0.05 s`, **`+3.8%`**). Warm shared-repo agent fleet: `12x48K` (`turns=3, out=96`) **`257.1 tok/s`** (`decode_med = 27.3-27.4 tok/s`, `warm_p50 = 0.77 s`, `itl_p95 = 109 ms`, `turn_p50 = 3.6 s`, `wall = 10 s`, `100%` cached, **`+65.7%` / `1.66x`**) and `6x48K` **`190.1 tok/s`** (`decode_med = 41.6 tok/s`, `warm_p50 = 0.39 s`, `itl_p95 = 84 ms`, `turn_p50 = 2.2 s`, `wall = 7 s`, **`+22.5%`**).
* **speculation (`runner.cpp`): 100% lossless 15-token PLD + cross-session suffix corpus + wide-tree + hybrid batch PLD.** Fix the dead-code `mlen < 8` cap in `LookupPromptNgram` (`-> 24`), expand the zero-DFly2 PLD bypass chain to `15` tokens (`k1_extra = 26` fixed RDMA packet), unlock lossless PLD on sampled (`temperature > 0`) single-stream traffic through `SampleVerifier`, add a Rank-0 `SharedNgramCorpus` (262,144-token circular ring, `~4.3 MiB`, zero RDMA, `IngestContinuation` seamless streaming), widen the tree defaults (`max_tree_nodes 12 -> 16`, `max_frontier 4 -> 6`), and add Hybrid Batch PLD inside `RunDecodeBatch` (guarded by `HasConstraint()` plus a single 4-byte `SyncRank0Int`). Same-boot ABBA (100% lossless): fresh prose `OFF` vs `ON` `35.6` vs `35.5 tok/s` with **100% character-identical** output; cold `4K 256` **`63.9 -> 77.0 tok/s`** (**`+20.5%`**, exact hash `bde5b43a5e7985b2`) with corpus-warm **`120.1 tok/s`** (**`2.00x`**, exact hash); `4K 64` cold `55.6 tok/s` / corpus-warm **`146.2-149.0 tok/s`** (**`2.71x-2.76x`**, exact hash `6f6094b2c58153a6`); single-stream code-edit greedy `83.3 -> 103.0 tok/s` (**`+23.6%`**) and sampled `74.9 -> 103.2 tok/s` (**`+37.8%`**, cold corpus `83.0 tok/s`), both 100% character-identical; `6x` concurrent code-edit `130.3-132.5 -> 136.3-138.0 tok/s` (**`+4.5%`**).
* **vision (`vision_encoder.hip`): ViT INT8 per-group-64 overlapped TP2 AllReduce + `FusedAttentionHy4WmmaV4` (`320x64`).** `EncodeTp2` now exchanges `1,232 B/patch` symmetric per-group-64 INT8 partials (**`-46.5%`** vs `2,304 B` BF16, `MaterializeFp32` verified Rank 0 == Rank 1 bit-identical) through a 2-half `StartPartial`/`FinishPartial` overlapped pipeline that prefetches the next layer's LN1+QKV under the final transfer (with an exception drain guard and a chunked fallback). The new `FusedAttentionHy4WmmaV4<kOutStride, 320>` (`20` waves / `640` threads, `VGPR=217, SGPR=17, LDS=38,144 B, SCR=0`) is bit-identical to V3 (`cos=0.9999971` vs scalar, `0 NaN`) and `7.9-8.1%` faster attention in `rocprofv3` ABBA. Live 2-host RDMA same-boot ABBA (cold ViT, LRU OFF, `cache_prompt=false`): single `2048x2048` **`4,715.0 -> 4,445.8 ms`** (**`-269.2 ms` / `-5.7%`** end-to-end, **`-15.3%`** ViT encode+RDMA, **`-59.0%`** cumulative vs `v0.4.0`'s `10.84 s`), single `3072x3072` **`13,506.6 -> 12,319.3 ms`** (**`-1,187.3 ms` / `-8.8%`**, **`-16.7%`** ViT encode+RDMA), and a real `2048x2048` invoice OCR check extracts shapes, colors, invoice ID, total, line items and unit prices 100% exactly.
* **cache (`hy4_mla_q8kv.hip.cpp`): opt-in `Q8_0` MLA KV (`672 B/row`) + `512`-row SWA trim (`HY4_KV_Q8=1`, `layout 6`).** A full 40-kernel zero-spill Q8 KV suite (`Hy4Q8KvRow = 672 B`: `512` int8 `c_kv` + `16` FP16 scales + `64` exact FP16 `k_pe`, **`-41.7%`**; `hy4_q8kv_test` `HY4_Q8KV_OK`, `cos = 0.999986-0.999993`, `40/40` `SCR=0`), a full SP2+Q8 prefill (`1,539.9 tok/s` cold 48K) and a `512`-row bit-exact SWA checkpoint trim cut 50K checkpoints by **`-47.0%`** (`999 -> 529.3 MB`), raise `512K` full-context concurrent slots **`3 -> 5`** (**`+67%`**), reach `183 ms` 50K disk-restore TTFT (`172.6 ms` restore) and `259.6 tok/s` on `12x48K`, and pass `3/3` 37K deep needle-in-a-haystack (`10%` / `50%` / `90%`) plus the exact `4K 64` hash `6f6094b2c58153a6`.
* **honest opt-in rationale (graduation gate):** per-32 symmetric `Q8_0` quantization of `c_kv` drifted `3/49` on `verify-harness-b7.py` (the BMP/GIF burnt-orange `RGB(200,60,20)` flipped `'Red' -> 'Rust'`, and strict `json_schema` reasoning lengthened `673 -> 978..1,130` chars) and lost **`-20%`** on the non-SP2 `mixed-bench` (`939` vs `1,169 tok/s`). `FP16` (`layout 5`) therefore stays the production default (`49/49 PASS`, zero `64 GiB` L2 cache invalidation), and `HY4_KV_Q8=1` (`layout 6`, `"-q8kv"` cache identity) ships as an opt-in for ultra-long `5x512K` and compact-disk deployments only.
* **results (`v0.6.0` · `b76-step26`, five-gate verification, `--sessions 12`, zero `/tmp/hy4-no-*` flags):** cold boot `READY 64 s` (`R0 63.85 s` / `R1 59.91 s`), `4.00 GiB` boot reserve (`733 / 716 ms`), `67.49 GB` / `92,581` L2 entries recovered in `283 ms` (`discarded=0`), `Locked: 147456 kB x 2` (`lo dc`). Gate 1: `4K 64` `6f6094b2c58153a6` (`55.6 tok/s`), `4K 256` `bde5b43a5e7985b2` (`77.0 tok/s`), 50K disk-hit TTFT `338 / 233 ms`. Gate 2: `verify-harness-b7.py` **`49/49 PASS`** (`62.4-64.4 s`). Gate 3: cold `16K` **`1,520.9 tok/s`** (`prefill_tps = 1,523.5`), cold `48K` **`1,514.3 tok/s`** (`prefill_tps = 1,515.7`, `decode = 63.6 tok/s`). Gate 4: `conc 12` **`385.9 tok/s`**, `conc 6` **`240.5 tok/s`**, `12x48K` **`257.1 tok/s`**, `6x48K` **`190.1 tok/s`**, `mixed-bench` `1,095.3-1,169.3 tok/s`. Gate 5: `/health` ok, `/ready` ready, watchdog active, idle PPT `14.26 W` (min `12.10 W`) / `15.15 W` (min `14.04 W`), 0 GPU faults, `tp_control_test` + `cache_retention_test` (`43/43`) + `mem_ledger_test` + `hy4_q8kv_test` all PASS, and `65/65` audited Step 26 kernels at `VSP=0, SSP=0, SCR=0`.
* **escape hatches:** `HY4_KV_Q8=1` (opt-in Q8 KV, `layout 6`) plus the `HY4_NO_STEP26` master switch and `HY4_NO_STEP26_PLD`, `_CORPUS`, `_WIDETREE`, `_BATCH_PLD`, `_VITAR`, `_VITV4`, `_KVQ8` — or the equivalent `/tmp/hy4-no-step26`, `/tmp/hy4-no-step26-pld`, `/tmp/hy4-no-step26-corpus`, `/tmp/hy4-no-step26-widetree`, `/tmp/hy4-no-step26-batch-pld`, `/tmp/hy4-no-step26-vitar`, `/tmp/hy4-no-step26-vitv4`, `/tmp/hy4-no-step26-kvq8` files.

## [`gufo-tp2-hy4-flash` v0.5.3](https://github.com/kaka86mm/gufo-tp2-hy4-flash/compare/v0.5.2...v0.5.3) (2026-12-12) — `b75-step25-ttft-tpvit`

Step 25 (`b75`). Still **100% lossless**: the same `4/4` bit-exact greedy hashes (`6f6094b2c58153a6`, `bde5b43a5e7985b2`, `b5b55958bb9d84e9`, `f666668cbdeaa821`), `49/49` API + multimodal gates in an all-time-fastest **`64.0 s`**, `24/24` Hy4 LLM `.hip.cpp` sources untouched, and zero `/tmp/hy4-no-*` toggles. Every A/B row below is same-boot ABBA on the final binary (`6 × 512K` sessions, `16 GiB` L1 RAM + `64 GiB` L2 NVMe per rank).

* **ttft (`engine.cpp` / `runner.cpp`): `Hy4TextRunner::PreviewFirstToken()` — zero-capture-blocking first token (Track 1A).** Rank 0 now publishes token #1 straight from its own per-session host logits (zero RDMA) **before** the synchronous L1 `Capture()` runs, guarded by `hy4.pending() < 0` so first-token parity with `DecodeStepPlanned` / `RunDecodeBatch` stays bit-exact. `50K` NVMe **disk-hit** TTFT collapses: `48K code` (50,137 tok) **`3,605.2 -> 329.8 ms`** (**`-3.28 s` / `10.9×`**, `cache_restore_ms=317.7`, `ttft - queue = 0.0 ms`), `48K story` (50,125 tok) **`5,209.3 -> 222.1 ms`** (**`-4.99 s` / `23.5×`**, `cache_restore_ms=208.7`, `ttft - queue = 0.1 ms`), and the `6×52K` Pass 1 disk-hit leader (52,830 tok) **`8,746.5 -> 430.5 ms`** (**`20.3×`** faster TTFT, **`2.8×`** faster wall: `duration` `15.34 -> 5.47 s`). Warm / concurrent paths improve too: `48K code` RAM-hit TTFT `124 -> 70 ms` (**`-43.5%`**, identical exact hash `b5b55958bb9d84e9`), cold `8K` prefill `ttft - prefill` `74.1 -> 42.7 ms` (**`-42.4%`**, ABBA OFF/ON/ON/OFF), `6×48K` full-warm `warm_p50 / warm_p95` `0.48 / 0.48 -> 0.38 / 0.39 s` (**`-20.8%`**), and `conc 6 256 0 code` `ttft_max` `0.16 -> 0.05 s` (**`3.2×`**).
* **boot (`src/core/hip/component_cache_resources.cpp`): `4.00 GiB` backing pre-commit (Track 1B).** Hy4's non-zero `DiskCaptureStepBytes()` made `--cache-ram-bytes 16G` runs pre-commit only `512 MiB` at boot; the resource layer now pre-commits `min(4 GiB, budget / 2)` (`4.00 GiB` on both ranks in **`743 / 730 ms`** before `StartServing()`, on clean unfragmented RAM) while preserving the `512 MiB` staging reserve for genuine `--cache-ram-bytes off` disk-only runs.
* **vision (`vision_encoder.{hpp,hip}`, `engine.cpp`): single high-res image TP2 parallel ViT (`patches >= 8192`, Track 3).** A single/odd large image (`>= 1536² / 2048² / 3072²`) now splits all `27` SigLIP ViT layers across Rank 0 and Rank 1: `8` attention heads per rank (`kHalfHidden=576`, `FusedAttentionHy4WmmaV3<576>` at `VGPR=242, LDS=35,072 B, SCR=0, VSP=0, SSP=0`), a `16`-aligned FFN split (`2160 / 2144` rows so `Bf16GemmWmmaHy4` still runs at 100% WMMA with `SCR=0`), a commutative chunked **BF16 AllReduce + fused BiasResidual** (full FP32 exponent range, bit-identical `hidden` across ranks), and an `8`-byte `SyncTpVitDecision` AllReduce that guarantees lockstep LRU hits and asymmetric-toggle deadlock immunity. Same-boot ABBA (cold ViT, LRU OFF, `cache_prompt=false`): single `2048×2048` (`16,384` patches) **`5,514.6 -> 4,769.1 ms`** (**`-745.5 ms` / `-13.5%`** end-to-end TTFT, pure ViT **`-28.1%` / `1.39×`**; Gate 2 cold `2048²` measured **`4,672.8 ms`**, **`-56.9%`** cumulative vs `b69`'s `10,835 ms`), single `3072×3072` (`36,864` patches, 2-chunk `81 MiB` BF16 RDMA) **`16,933.5 -> 13,351.4 ms`** (**`-3.58 s` / `-21.2%`**, Gate 2 `13,641.5 ms`), and single `1024×1024` (`4,096` patches, below the `8192` gate) `1,231.9` vs `1,233.9 ms` (**`0.0%`** RDMA overhead). Lockstep LRU hit on `2048²` drops `4,766.6 -> 2,911.0 ms`; the asymmetric toggle (`Rank 0 = OFF, Rank 1 = ON`) returns `200 OK` at `5,412.2 ms` with `0` deadlocks; multi-image pairs keep Step 24's lockstep data-parallel ViT (`2×2048²` `-23.5%`).
* **tests (`tests/cache/retention_test.cpp`): upstream `#1938` retention suite aligned (Track 4).** The cache retention test is extended to full `#1938` coverage (turn-reuse / frontier-reuse ordering and the 6-tuple `PressureOrder` under RAM pressure): `cache_retention_test` **`43/43 PASS`** plus `mem_ledger_test` **PASS** on Linux / `gfx1151`.
* **honest negative results (reverted):** a greedy adaptive `Spec-K` controller (`K = 6 -> 2` on the low-acceptance `48K story` prompt) measured **`-1.0%`** slower (`28.63` vs `28.91 tok/s`) because `T = 3` and `T = 7` share the same `T <= 8` weight-bandwidth verify floor, and it changed the greedy hash across the verify T-regime boundary — reverted. Runtime `prepare_prefill` concurrent `GrowAhead(2 GiB)` during a Hy4 `48K` GPU prefill measured **`-34%` / `+17.0 s`** slower (`1,515.6 -> 1,000.0 tok/s`) from Strix Halo KFD/VMM UTCL2 shootdowns and queue preemption — reverted, keeping only the boot-time `4.00 GiB` pre-commit.
* **results (`v0.5.3` · `b75-step25-ttft-tpvit`, five-gate verification):** cold boot `load_completed` **`61.71 s`** (`READY` in `64.61 s`; Rank 0 `15.75 s` / `3,058 MiB/s`, Rank 1 `52.52 s` / `917 MiB/s`), `backing_prepared = 4.00 GiB` (`743 / 730 ms`), L2 NVMe recovery **`0.375 s`** (`91,284` entries / `67.35 GB`, `discarded=0`), `288 MiB` RDMA `mlock`ed (`VmFlags: lo dc`) on both ranks. Gate 1: `4/4` bit-exact greedy hashes — `4K 64` `6f6094b2c58153a6`, `4K 256` `bde5b43a5e7985b2` (**`63.9 tok/s`**, new record), `48K code` `b5b55958bb9d84e9` (`46.8–47.2 tok/s`, disk TTFT **`329.8 ms`**), `48K story` `f666668cbdeaa821` (`28.4–28.6 tok/s`, disk TTFT **`222.1 ms`**), with the ViT ELF at `SCR=0, VSP=0, SSP=0`. Gate 2: **`49/49 PASS` in `64.0 s`** (all-time fastest, **`-11.9 s` / `-15.7%`** vs `v0.5.2`'s `75.9 s`, `essay decode=40.99 tok/s`). Gate 3 (cold prefill): `16K` **`1,433.8 tok/s`** (`prefill_tps=1,448.1`) / `48K` **`1,431.1 tok/s`** (`prefill_tps=1,467.5`, single-run peak `1,515.6 tok/s`). Gate 4 (concurrent & mixed): `6×48K` full-warm **`155.2 tok/s`** (all-time record, `warm_p50/p95=0.38/0.39 s`, `turn_p50/p95=2.9/3.1 s`, `decode_med=31.2`, `itl_p95=86 ms`, `wall=9 s`, `cached=100%`), `conc 6 256 0 code` **`231.8 tok/s`** (`38.6`/stream, **`ttft_max=0.05 s`**), `mixed-bench` **`1,176.4 tok/s`** (`15.2 s`, `mixed_passes=7`). Gate 5: settled idle PPT **`15.65 W`** (min `13.08 W`) / **`13.64 W`** (min `13.00 W`), `0` new GPU faults, `0` `/tmp/hy4-no-*` toggles.
* **escape hatches:** `HY4_NO_STEP25` (master switch), `HY4_NO_STEP25_PREVIEW` (disable `PreviewFirstToken`), `HY4_NO_STEP25_BOOTRES` (revert the boot reserve from `4 GiB` to `512 MiB`), `HY4_NO_STEP25_TPVIT` (disable single high-res TP2 parallel ViT) — or the equivalent `/tmp/hy4-no-step25`, `/tmp/hy4-no-step25-preview`, `/tmp/hy4-no-step25-bootres`, `/tmp/hy4-no-step25-tpvit` files — plus `HY4_VIT_TP_MIN_PATCHES` / `/tmp/hy4-vit-tp-min-patches` (default `8192`).

## [`gufo-tp2-hy4-flash` v0.5.2](https://github.com/kaka86mm/gufo-tp2-hy4-flash/compare/v0.5.1...v0.5.2) (2026-12-12) — `b74-step24-ux-vmm-vit`

Step 24 (`b74`). Still **100% lossless**: the same `4/4` bit-exact greedy hashes (`6f6094b2c58153a6`, `bde5b43a5e7985b2`, `b5b55958bb9d84e9`, `f666668cbdeaa821`), `49/49` API + multimodal gates, and every A/B row below is same-boot ABBA with `exact_match=True`.

* **chassis P0 (`verbs.cpp`, `MapFixedBuffer()`):** pre-fault the `288 MiB` fixed RDMA send/recv windows (`0x6000_0000_0000..0x6000_1200_0000`) with `memset`, mark them `MADV_DONTFORK`, and best-effort `mlock()` them (`munlock` on teardown) **before** `hipHostRegister(Mapped)` — so the registration never touches cold, migratable pages. Verified live on both ranks: `Locked: 147456 kB × 2` (`288 MiB`, `VmFlags: lo dc`) with **0 GPU page faults** even across `1.76 s` / `0.89 s` host memory compaction spikes.
* **upstream VMM & multi-turn cache UX (`#1363` + `#1894` + `#1938`):** `#1363` makes `PagePool` watch `/proc/vmstat` `workingset_refault_file`, braking reclaim for `60 s` and returning surplus pages above `kHighPages` when evicted file cache is refaulted, and require `2× HostFreeFloorBytes()` for warm-up pages above `kHighPages` (tailored for 128 GiB hosts); `#1894` adds a mutex-protected `HostReserve` with underflow-safe host reserve checks; `#1938` extends `RetentionPolicy` with `turn_reused` / `frontier_used` and a 6-tuple `PressureOrder`, so resumed deep multi-turn conversations and recently restored retry copies outrank newly admitted short checkpoints under RAM pressure (`sizeof(RetentionPolicy)` unchanged at `11,392 B`).
* **vision UX (`vision_encoder.{hpp,hip}`, `engine.cpp`): 256 MiB cross-request SHA-256 image-embedding LRU** decoupled from the KV prefix cache and keyed by `(width, height, pixel_bytes, output_width, kernel_flags)` — a hit costs `1.3–5.2 ms` with **0 GPU launches**. Same-boot ABBA with KV prefix cache **MISS** (`cache_prompt=false`, different text prompt): `1024×1024` **`1,260.3 -> 962.2 ms`** (**`-298.1 ms` / `-23.7%`**) and `2048×2048` **`5,395.7 -> 2,907.0 ms`** (**`-2,488.6 ms` / `-46.1%` / `1.86×`**), both `exact_match=True`.
* **vision UX (`engine.cpp`): lockstep multi-image TP2 data-parallel ViT** (`EncodeImagesDataParallel`) lets Rank 0 encode the even image of a pair and Rank 1 the odd one, exchanging embeddings with zero-padded chunked `comm_->ExchangePartial` and populating both ranks' LRU — covering cross-chunk `2×2048²` and asymmetric sizes. Cold same-boot ABBA (LRU OFF): `2 × 1024×1024` **`2,217.7 -> 1,894.5 ms`** (**`-323.2 ms` / `-14.6%`**), asymmetric `1024×1024 + 512×512` **`1,437.4 -> 1,391.3 ms`** (**`-46.1 ms` / `-3.2%`**), and `2 × 2048×2048` (**`8,320` tok** across 2 chunks) **`10,767.3 -> 8,240.4 ms`** (**`-2,526.9 ms` / `-23.5%`**), all `exact_match=True`.
* **vision workspace & scratch:** raise `kWorkspacePoolMaxPatches` `8192 -> 16384` (covering `2048×2048`), eliminating the `6×` `hipMalloc`/`hipFree` + `hipHostMalloc` + sync H2D per `2048²` image; give `FastUploadPool` a per-worker reusable scratch buffer, removing ~`7,200` per-chunk `2 MiB` `mmap`/`munmap` pairs in `UploadExpertCols`. Escape hatches: `HY4_NO_STEP24`, `HY4_NO_STEP24_VITPOOL`, `HY4_NO_STEP24_VITCACHE`, `HY4_NO_STEP24_IMGDP` (or `/tmp/hy4-no-step24*`).
* **honest negative results (reverted):** ViT V3.5 (`2× sP` double-buffer, LDS `47,616 B`, `SCR=0`) measured **6–9% slower** (`121.3–124.0 ms` vs V3 `113.9–115.5 ms`) and was rejected (the V3 kernel stays byte-identical); `POSIX_FADV_RANDOM` during `::pread()` cold boot disabled async kernel readahead overlap in `UploadExpertCols`, regressing cold boot **`+9 s`** (`70.1 s` vs `60.7 s`), and was rejected.
* **results (`v0.5.2` · `b74-step24-ux-vmm-vit`, five-gate verification):** cold boot **`60.73 s`** (`READY` in `65 s`; Rank 0 `15.87 s` / `3,035 MiB/s`, Rank 1 `53.07 s` / `907 MiB/s`, L2 recovery **`0.272 s`** for `67.52 GB` / `93,903` entries, `discarded=0`), `4/4` bit-exact greedy hashes, `4K 256` `63.2 tok/s`, `48K` **`code 49.1 tok/s`** and `story` **`28.8 tok/s`** (both all-time highs), `verify-harness.py` **`49/49 PASS` in `75.9 s`** (`essay decode 40.81 tok/s`, including 8-image DP, `2048²`, `3072²` and the same-size anti-stale check), cold prefill **`1,436.9 tok/s`** (`16K`) / **`1,481.1 tok/s`** (`48K`; peak `1,526.0` in `v0.5.1`), warm `6×48K` **`153.4 tok/s`** (`32.1`/stream, `turn_p50=2.9 s`, `itl_p95=85 ms`), `6×0` code **`232.1 tok/s`** (`38.7`/stream), `mixed-bench` **`1,249.2 tok/s`** (`14.3 s`), sustained idle power **`13.02 W` / `14.09 W`** (all-time low), `288 MiB` RDMA locked (`lo dc`) with **0 GPU page faults**.

## [`gufo-tp2-hy4-flash` v0.5.1](https://github.com/kaka86mm/gufo-tp2-hy4-flash/compare/v0.5.0...v0.5.1) (2026-12-12) — `b73-step23-ttft2`

Step 23 (`b73`). Still **100% lossless**: the same `4/4` bit-exact greedy hashes (`6f6094b2c58153a6`, `bde5b43a5e7985b2`, `b5b55958bb9d84e9`, `f666668cbdeaa821`), `49/49` API + multimodal gates, and ViT parity `cos=0.9999697` (`1024²`) / `cos=0.9999676` (`2048²`) / `cos=0.9999625` (partial tail `992²`) with `0` NaNs.

* **vision (`FusedAttentionHy4WmmaV3`, `256×64`):** replace the `64×64` `FusedAttentionHy4Wmma` (V2) with a `256×64` ViT attention tile (`512` threads / 16 waves) that holds QK scores in VGPRs (one 4-shuffle width-16 row-max butterfly per tile), uses `Exp2Fast` (`v_exp_f32`) + round-to-nearest-even `PackBf16Pair`, a wave-private `sP[16][16][24]` (`12,288 B`) guarded by `__builtin_amdgcn_wave_barrier()`, and reduces per-lane partial denominators once in the epilogue — eliminating `p_lds.f32`, the `stats` LDS traffic and 3 of the 5 `__syncthreads()` per K-tile. The `gfx1151` ELF audit stays spill-free at `VGPR=242, SGPR=23, LDS=35,072 B, SCR=0, VSP=0, SSP=0` (V2 fallback `179 / 28,928 / 0 / 0 / 0`, scalar retained `154 / 27,392 / 0 / 0 / 0`; all `24/24` Hy4 LLM `.hip.cpp` kernels untouched). `rocprofv3` offline kernels: `1024×1024` 27× ViT attention **`114.1–116.7 ms`** (`18.1 TFLOPS`) vs V2 `185.2–187.8 ms` (`11.2 TFLOPS`, **`1.61×`**) vs scalar `267.6–268.1 ms` (**`2.31×`**); `2048×2048` **`1,756.7–1,759.3 ms`** (`19.0 TFLOPS`) vs V2 `2,806.5 ms` (`11.7 TFLOPS`, **`1.60×` / `-1.05 s`**) vs scalar `4,117.9 ms` (**`2.34×`**), taking total `2048²` ViT GPU kernel time `7,774.2 ms` (`b71`) -> `3,716.3 ms` (`b72`) -> **`2,522 ms`** (**`3.08×`** vs `b71`, attention share `76.8% -> 69.6%`). End-to-end multimodal TTFT (same-boot ABBA, `cache_prompt=false`, `cache_capture=false`): `1024×1024` pure image (`1,085` tok) `2,214.6 ms` (OFF) -> `1,376.9 ms` (V2) -> **`1,323.8 ms`** (**`-40.2%` / `1.67×`** vs OFF, `-3.9%` / `-53 ms` vs V2); `1024×1024 + 2K` text `3,687.8 -> 3,578.1 ms` (**`-109.7 ms` / `-3.0%`**); `2048×2048` (`4,189` tok) `10,835.2 ms` (OFF) -> `6,637.1 ms` (V2) -> **`5,604.4 ms`** (**`-48.3%` / `-5,231 ms` / `1.93×`** vs OFF, `-15.6%` / `-1,033 ms` vs V2).
* **cold boot (`FastUploadPool` 16-thread direct `::pread`):** resolve `[ptr, ptr + bytes)` by binary search over `GgufReader::GetMappedRegions()` (`GgufMappedRegion::file_descriptor`) and upload from 15 worker threads (16 total) straight into the double-buffered `pinned[slot]` staging buffers (SVM invariant preserved at `100%`, automatic `std::memcpy` fallback on any short read): `1 MiB` stripes in `UploadMapped`, per-expert direct `::pread()` in `UploadExpertRows`, `~2 MiB` batched source-row `::pread()` + L2-cache column slicing in `UploadExpertCols`, and `posix_fadvise(POSIX_FADV_DONTNEED)` eviction after upload — sidestepping `mmap_lock`, 128 KiB readahead and `MADV_DONTNEED` TLB shootdowns entirely. Verified across 3 consecutive dual-host cold boots: `load_completed` `339.6 s` (`b69`) -> `94.6–98.3 s` (`b72`) -> **`59.3–61.7 s`** (`59.26 / 61.52 / 61.74 s`, `READY` in `63–65 s`, **`-37% ~ -40%`** vs `v0.5.0`, **`5.5×–5.7×`** vs `v0.4.0`); Rank 0 weight upload `15.78–16.33 s` (peak **`3,052 MiB/s`** vs `2,557 MiB/s`), Rank 1 weight upload `51.63–54.25 s` (peak **`933 MiB/s`** vs `569 MiB/s`, `+56% ~ +64%` effective = `~1.8–1.9 GB/s` raw NVMe), L2 NVMe cache recovery `0.285 s` (`67.62 GB` / `92,943` entries, `discarded=0`).
* **honest negative result (reverted):** a mid-`T` small-tile (`16`/`32`-slot) MoE for `T = 65..512` was implemented and benchmarked, then **rejected and rolled back**: same-boot ABBA regressed `+2.1%..+12.3%` because MoE in `T = 72..504` is LPDDR5X expert-weight bandwidth bound, so splitting hot experts across more tiles only re-reads weights. No residual code path shipped.
* **results (`v0.5.1` · `b73-step23-ttft2`, five-gate verification):** `verify-harness.py` **`49/49 PASS` in `70.6 s`** (new all-time record — `-9.5%` faster than `v0.5.0`'s `78.0 s`, `2.14×` faster than `b48`'s `150.9 s`), `4/4` bit-exact greedy hashes, cold prefill **`1,462.9 tok/s`** (`16K`) / **`1,526.0 tok/s`** (`48K`, `prefill_tps=1,539.9`, new all-time record), mixed `4 dec + 16K` `1,230.1 tok/s` (`14.5 s`; peak `1,283.8 tok/s` in `v0.5.0`), `1×4K` greedy code `63.1 tok/s` (`48K` `code` `48.0` / `story` `28.6`), `6×48K` shared-repo agents `153.4 tok/s` (`31.4`/stream, `turn_p50=2.9 s`, `turn_p95=3.1 s`, `itl_p95=89 ms`, `warm_p50=0.46 s`), `6×0` code `228.4 tok/s` (`38.1`/stream), settled idle power `14.08 W` / `14.09 W` across both hosts with zero GPU page faults. Escape hatches: `HY4_NO_STEP23`, `HY4_NO_STEP23_VITV3`, `HY4_NO_STEP23_PREAD` (or `/tmp/hy4-no-step23`, `/tmp/hy4-no-step23-vitv3`, `/tmp/hy4-no-step23-pread`).

## [`gufo-tp2-hy4-flash` v0.5.0](https://github.com/kaka86mm/gufo-tp2-hy4-flash/compare/v0.4.0...v0.5.0) (2026-12-12) — `b72-step22-ttft`

Steps 16–22 (`b65..b72`). Every optimization below is **100% lossless**: greedy decoding stays bit-exact (`sha256=6f6094b2c58153a6`), sampled/constrained speculation is mathematically lossless (`SampleVerifier`), and multimodal outputs are byte-identical.

* **vision (ViT full WMMA):** replace the ROCm 7.2.4 `hipblasGemmEx` BF16→F32 path (which silently fell back to a scalar FMA kernel, `Cijk_..._ISA000_..._FMA_MT64x32x8`) with the zero-spill `Bf16GemmWmmaHy4` (`128×128×32`, `VGPR=138`, `LDS=20480 B`, `SCR=VSP=SSP=0`) and a `64×64` `exp2f` WMMA `FusedAttentionHy4Wmma` (`VGPR=179`, `LDS=28928 B`, `SCR=VSP=SSP=0`), plus a ViT workspace pool and RAII `StreamSyncGuard` — `5.56×–6.09×` faster across 111 GEMMs and `1.45×–1.54×` faster attention, cutting ViT GPU kernel time `1,244.9 -> 389.3 ms` (`1024×1024`, `3.20×`) and `7,774.2 -> 3,716.3 ms` (`2048×2048`, `2.09×`) with `cos=0.999965–0.999967` / 0 NaNs, and end-to-end multimodal TTFT `2,099.3 -> 1,312.0 ms` (`-37.5%`), `3,358.8 -> 2,581.2 ms` (`1024×1024 + 2K`, `-23.2%`) and `10,692.7 -> 6,514.6 ms` (`2048×2048`, `-39.1%` / `-4.18 s`) at 100% identical outputs.
* **ttft (mid-`T` SP2 & async backing growth):** add `T >= 256` SP2 with a `16`-row balanced split, eliminating the `T = 256..1023` non-SP2 TTFT cliff (`312 tok` `508.8 -> 431.7 ms` `-15.2%`; `452 tok` `591.1 -> 483.8 ms` `-18.2%`; `592 tok` `709.7 -> 629.7 ms` `-11.3%`; `872 tok` `902.5 -> 755.4 ms` `-16.3%`); overlap `prepare_prefill` backing allocation on Rank 1 and Rank 0 disk restore (`await_capture` before `kStash`/`Capture` in `tp_executor.cpp` / `component_text_cache.cpp`), cutting warm `48K` disk-restore TTFT from `1.54–3.96 s` to `0.513–0.695 s`, and also unlock vision M-RoPE SP2 prefill (`1024 + 2K` `+26.2%`).
* **speculation (lossless sampled / batched / grammar):** make full-config batched decode and speculative decoding 100% mathematically lossless for sampled (`temperature > 0`, `top_p`), penalized, constrained (`tools` / `json_schema` + reasoning), `reasoning_budget` and `logprobs` requests — a Rank 0 authoritative `SampleVerifier` (+ temporary `SamplerState`) broadcasts 3 floats per session so Rank 1 skips the `394 MB` target head, removing the serial non-speculative fallback. Same-boot ABBA (`temp=0.7, top_p=0.95`): `1× code` `20.1 -> 36.1 tok/s` (`+80%`), `2× sampled` `20.3 -> 56.4 tok/s` (`+178%`), `2× mixed` `26.9 -> 57.2 tok/s` (`+113%`), `6× sampled` `20.3 -> 109.5 tok/s` (`+440%`), 30-trial distribution unbiased. Add grammar forced-prefix speculation (`JsonConstraint::ForcedPrefix` + Viterbi DP + `DraftGrammarTokens`, single & batched): strict `json_schema` ABBA `+5.0%` greedy (`75.6 vs 72.0 tok/s`), `+6.1%` sampled (`74.5 vs 70.2 tok/s`) and `+9.9%` `4×` batch (`176.0 vs 160.2 tok/s`); add an online EMA adaptive `Spec-K` controller for `uses_random_sampling()` (`34.89 -> 36.67 tok/s`, `+4.7–5.1%`, `-44.4%` wasted drafts; greedy untouched).
* **cache (compact L1, SDMA restore & `O(1)` stores):** shrink L1 RAM cache blocks to `64 KiB` (from `1.125 MiB`; `52K` checkpoint `2.93 GB -> 1.06 GB`), add lendable `backing=state_pages` (`15.86 GiB` usable/rank), in-flight prompt/frontier capture coalescing, `Persist` exact dedup + adaptive `2000 ms` yield, and a Rank 1 `TpPeerStore` with unlocked `Unlink`, batched `files.idx`, foreground `Load()` priority, `O(1)` dual-LRU, `sync_file_range` + deferred `DONTNEED` (`100%` L1 RAM hit under heavy churn, warm `1×48K` TTFT `<100–112 ms`); add hardware SDMA `restore_beside_decode` (`HsaCopyEngine`) + TP2 fully async `kLoadStashed`/`kValidate` + SWA dead-row trimming, cutting the concurrent `49K` NVMe restore max decode stall by `-58.3%` (`371.4 -> 155.0 ms`) and cold NVMe stall by `-96.6%` (`30×`, `4,951 -> 168.2 ms`).
* **cold boot & RDMA:** add `3.35×` fast parallel cold boot (`FastUploadPool`: transient 8-thread slicing + `2×32 MiB` pinned double-buffer async H2D + `MADV_WILLNEED`/`MADV_DONTNEED`), dropping dual-host cold boot from `339.6 s` to `101.3 s` (`94.6–98.3 s` with exact per-rank `MADV_WILLNEED` that advises strictly `[e * src_expert + ff_begin * src_row, +per_expert)` and skips ~`30 GiB` of peer-rank read amplification; `READY` in `102 s`, `67.5 GB` / `93,907` entries recovered in `0.239 s`, `discarded=0`); replace mutex-based RDMA CQ completion in `verbs.cpp` with atomic `poisoned_`/`queued_` plus `job_spin_us_=2000`, lifting warm `6×48K` (`--think auto`) by `+5.8%` (`132.4 -> 140.1 tok/s`) while cutting `attn-out` wait `-48.7%` and `latent` peak wait `-87.7%` at `0.0%` idle CPU / `15–16 W` idle PPT.
* **kernels (zero spill):** all `144` `split_gemv` variants reach `0` SGPR spill; `prune_thin` drops from `213` to `70/74` VGPR (saves 24 memsets); extend register-direct `MlaPrefillFastKernel` to all `12` MLA + `30` SWA layers with head-dimension `grid.y = 8/4/2` split; emit FP16 attention output for `T=2..64` feeding `wv_b`; fuse `hy4_kv_store_ring_f16_multi` with a single `BatchKvTables` upload (saves 210 launches & 30+ H2D copies/step); push `hy4_f16_dense_triple` down to `T >= 9`.
* **upstream stability (VMM P0 + API P2):** port `RemapBarrier` / `DeviceWorkScope` / `FlushTranslations`, eliminating the `gfx1151` + Linux 7.0 `PERMISSION_FAULTS: 0x5`, plus `ScratchArena::MapRun` and `PagePool::Run` fixes; add fast-lane `/health` & `/ready` (`p50=0.33 ms` under load), HTTP/WebSocket hardening, JSON Schema `$ref`/`anyOf`/`oneOf` memoization, SSE `AppendEscapedJson`, `cache_capture: false`, Anthropic tool delta & default model fallback, and a Rank 0 `DiskStore` `O(1)` lookup with `syncfs(2)`.
* **ops (production watchdog):** add `ops/hy4-watchdog.sh`, probing `/ready` (model id `"hy4-flash"`) plus wired Rank-1 liveness, with `/tmp/hy4-maintenance` pause and a `600 s` boot grace period.
* **results (`v0.5.0` · `b72-step22-ttft`):** cold prefill `1,447.9 tok/s` (`16K`) / `1,463.9 tok/s` (`48K`, peak `1,506.9 tok/s`), mixed `4 dec + 16K` `1,283.8 tok/s` (`+69%` vs `b48`, all-time high), `1×4K` greedy code `63.3 tok/s` (`+51%`, peak `64.9`), `6×short code` `231.1–236.8 tok/s`, `6×48K` shared-repo agents `157.0 tok/s` aggregate (`2.67×`) / `32.7 tok/s` per-stream (`2.66×`) at `turn_p50=2.8 s` and `itl_p95=87 ms`, warm `48K` RAM TTFT `0.10–0.11 s`, and `49/49 PASS` in `78.0 s` (`-35%` vs `v0.4.0`, `-48%` vs `b48`).

## [`gufo-tp2-hy4-flash` v0.4.0](https://github.com/kaka86mm/gufo-tp2-hy4-flash/compare/v0.3.0...v0.4.0) (2026-12-07) — `b64-step15-lossless`

* **kernels (GEMV & Split-K WMMA):** scale `split_gemv_kernel` `kSlices` (`1 / 2 / 4 / 8`) to eliminate 50–75% empty threadgroup slices on narrow-`K` MoE `routed_down`/`shared_down` (`0-bit-diff`, `0/0` spill); expand `Small3Sk2Scratch::kMaxBlocks = 160` for 1-launch `blk.0` SwiGLU and `96-WG` `routed_down` Split-K=2 (`T = 16..64`).
* **speculation (batched DFly2 + neuro-symbolic PLD):** collapse 6-session `DflyDraftBatch` feature prep from 18 launches to 2 (`9 VGPR` `hy4_dfly_fuse_prep/gate_batch` + pinned async H2D, `-87.5%` host stall -> **`195.1 tok/s`** `6×short code`, **`60.0 tok/s`** `1×4K code`); add Rank-0-authoritative lazy 3-gram neuro-symbolic prompt-lookup drafting piggybacked on `k = 1` `AllReduce` (**`65.3 tok/s`** `1×48K agent-bench --long` median).
* **heterogeneous mixed prefill (`T = 512..1023`):** raise `min_slice_out_rows = 1024` to eliminate 3× `wv_b + attn_gate + wo` weight re-reads on `T = 516` mixed chunks and offload the `512` prompt rows onto XDNA2 NPU (**`1,109.6 tok/s`** `mixed parallel 4 128 16000`, **`+46%`** vs `b62`); bundle `benchmarks/mixed-bench.py`.
* **multi-session cache & TP isolation:** isolate per-`State` `restored_logits` across concurrent cache restores, clear `pending_` / `logits_` in `ReconcileComponentState` on slot reuse, truncate unconsumed draft tokens on mid-block EOS, and fast-path Rank 1 `SelectNext` (`0.000 ms`).
* **docs:** add bilingual [Panoramic Operator & Kernel Engineering Guide](docs/hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.md) ([简体中文](docs/hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.zh-CN.md)).

## [`gufo-tp2-hy4-flash` v0.3.0](https://github.com/kaka86mm/gufo-tp2-hy4-flash/compare/v0.2.0...v0.3.0) (2026-12-07) — `b63-step14-lossless`

* **speculation (`Q4_K` draft head & online adaptive `Spec-K`):** mirror an on-device `Q4_K` DFly2 draft head (`-47%` head bandwidth, `49–76 VGPR` `head_q4k_gemv_kernel`, keeping `TargetHead()` `Q8_0` 100% untouched); add online deterministic integer EMA batch `Spec-K` controller (`4 / 3 / 2 / 0` + `1/16` probe -> **`78.9 tok/s`** on `6×48K story`, **`+41%`** vs `b62`).
* **kernels & overlap:** add 3-way (`wq_a + wkv_a + idx_k`) and 2-way (`wq_b + idx_q_b` `80-WG` Split-K=2) projection fusion (`-54` launches/step), persistent `EngramPrefetchPool`, and `BesideDecodersSlice = 512`.
* **cache startup (`sub-2s` L2 NVMe recovery):** persist checksummed `entries.meta` + 16-thread `OpenAt` fallback (`95.9K` `.tps` / `67.1 GB` recovered in **`1.42–2.09 s`**) and exact post-init `SendHello` handshake (`GUFO_TP_LOAD_GRACE_SECONDS=2`, **`5.4 s`** pair ready).

## [`gufo-tp2-hy4-flash` v0.2.0](https://github.com/kaka86mm/gufo-tp2-hy4-flash/compare/v0.1.2...v0.2.0) (2026-12-07) — `b62-step13-decode`

* **heterogeneous XDNA2 NPU prefill (`88` operators, `2.00 GiB` Tier-0 arena):** offload `42` `attn_gate` + `4` `engram_kv` + `42` `wo` onto each host's 50-TOPS XDNA2 NPU (`ops/npu-designs/bfpgemm`) with WB coherent 4-thread staging, input-space Engram FP16 Reduce-Scatter (`10×` less RDMA), 2-WG/WGP `DN160` MoE (`168 VGPR`), and `<128,128>` prefill GEMM — breaking the GPU-only `118 W` ceiling to **`1,458.3 tok/s`** (`16K`) and **`1,451.5 tok/s`** (`48K`).
* **decode kernels:** add 3-WG/WGP (`48` waves/WGP) `routed_f16_small512_kernel` (`98–124 VGPR`, `8.5 KiB` LDS), Top-2 DFly2 tree speculation, single-roundtrip slot fusion, zero-spill `kSplitD=8` SWA/MLA, register-resident `prune_exact_reg_kernel`, and self-clearing RDMA staging.

## [`gufo-tp2-hy4-flash` v0.1.0 – v0.1.2](https://github.com/kaka86mm/gufo-tp2-hy4-flash/releases/tag/v0.1.2) (2026-12-06) — `b56-step7`

* Initial open-source TP2 + SP2 dual-Strix-Halo port over USB4/TB4 RDMA (`usb4_rdma0`), `-O3 -g0` zero-spill `gfx1151` ROCm kernel suite, XRT auto-discovery, `ops/check-prereqs.sh`, and verified clean-clone reproduction (`49/49 PASS`, `sha256=6f6094b2c58153a6`).

---

## Upstream Gufo History

Gufo follows [Semantic Versioning](https://semver.org/) under the compatibility policy in
[the release guide](docs/internal/releasing.md).

## [0.35.0](https://github.com/gufo-org/gufo/compare/v0.34.0...v0.35.0) (2026-11-17)


### ⚠ BREAKING CHANGES

* **serve:** parse multipart/form-data bodies per RFC 7578 ([#1176](https://github.com/gufo-org/gufo/issues/1176))

### Features

* **ext:** trim the reasoning separator after a block the prompt closed ([#1210](https://github.com/gufo-org/gufo/issues/1210)) ([d69ceda](https://github.com/gufo-org/gufo/commit/d69ceda987d5d71e85f5878af1e987d98549dd19))
* **model:** download extension-provided model weights with gufo model ([#1203](https://github.com/gufo-org/gufo/issues/1203)) ([dec06b8](https://github.com/gufo-org/gufo/commit/dec06b8319c13ae6444fdce9be9853edfcf316b1))
* **npu:** run EmbeddingGemma 2, Qwen3-ASR and Qwen3-TTS on the XDNA NPU (--npu) ([#1216](https://github.com/gufo-org/gufo/issues/1216)) ([a27bbf9](https://github.com/gufo-org/gufo/commit/a27bbf9820d125ef1532fd7154f33415e677064f))
* **npu:** run XDNA NPU programs through XRT from core and extensions ([#1186](https://github.com/gufo-org/gufo/issues/1186)) ([e671f85](https://github.com/gufo-org/gufo/commit/e671f85e90f6e44b902375007aa9f5375e559b1f))
* **qwen-image:** true CFG, image to image, and multi-reference CFG edits that fit into GPU memory ([#1212](https://github.com/gufo-org/gufo/issues/1212)) ([cae8759](https://github.com/gufo-org/gufo/commit/cae8759ac3c8290c061500f5d2c9f043febf83ce))
* **sched:** require a text scheduling profile and remove the legacy prefill budget ([#1175](https://github.com/gufo-org/gufo/issues/1175)) ([0d238d4](https://github.com/gufo-org/gufo/commit/0d238d4f5fee49720d6be45c2c27795100922d5c))
* **serve:** add the A1111 (sdapi) image API ([#1214](https://github.com/gufo-org/gufo/issues/1214)) ([58ec079](https://github.com/gufo-org/gufo/commit/58ec0797abe2cde931e61e8283ed5d6fda4cc490))


### Bug Fixes

* **cache:** count recovered manifest storage once during startup ([#1194](https://github.com/gufo-org/gufo/issues/1194)) ([07e1191](https://github.com/gufo-org/gufo/commit/07e1191f36885c144b34566aac8eaa9777d8fa78))
* **cache:** retain generated frontiers and coordinate RAM and disk retention ([#1183](https://github.com/gufo-org/gufo/issues/1183)) ([48aeeee](https://github.com/gufo-org/gufo/commit/48aeeee992a754f06ccf6ffe93995e5de446c184))
* **cmake:** discover only XRT coreutil ([#1227](https://github.com/gufo-org/gufo/issues/1227)) ([91d3993](https://github.com/gufo-org/gufo/commit/91d3993a5a94c5a677b0e8cc723d716e9f0b7ccc))
* **core:** keep GPU-visible host buffers out of compaction ([#1249](https://github.com/gufo-org/gufo/issues/1249)) ([6ecfa50](https://github.com/gufo-org/gufo/commit/6ecfa504312c1b7ee428a6abaf685f43c3984e88))
* **hip:** match Clang 23 value-style WMMA builtin signatures on gfx1151 ([#945](https://github.com/gufo-org/gufo/issues/945)) ([fc26f52](https://github.com/gufo-org/gufo/commit/fc26f52c9b5d2047f917897a880d9e087f1078e5))
* **npu:** load XRT from a module on first NPU use on Linux ([#1229](https://github.com/gufo-org/gufo/issues/1229)) ([11e1cf3](https://github.com/gufo-org/gufo/commit/11e1cf38e6ae06dd93dd01e41338df29128d9a69))
* **qwen38-flash-next:** keep compacted MTP inject rows out of the norm buffer ([#1230](https://github.com/gufo-org/gufo/issues/1230)) ([800ce32](https://github.com/gufo-org/gufo/commit/800ce3280201e94104cfff9d310837ab6a6f3d95))
* **qwen:** add missing 0 return in benchmark lambdas ([#1222](https://github.com/gufo-org/gufo/issues/1222)) ([466d1bc](https://github.com/gufo-org/gufo/commit/466d1bc9cf54d2446f308d440d3a94447afbe014))
* **qwen:** define the SSM post-norm kernel in the shared kernels library ([#1190](https://github.com/gufo-org/gufo/issues/1190)) ([e74e16b](https://github.com/gufo-org/gufo/commit/e74e16b5d99efee52b9a08fc9574883ac1456846))
* **serve:** bind the listener exclusively on Windows so a second server fails at bind() ([#1191](https://github.com/gufo-org/gufo/issues/1191)) ([4f2ecf1](https://github.com/gufo-org/gufo/commit/4f2ecf12861347a6ec4b7e9451ba26f28242d9ec))
* **serve:** do not split prefill passes for runners without prefix reuse ([#1184](https://github.com/gufo-org/gufo/issues/1184)) ([bc35aa8](https://github.com/gufo-org/gufo/commit/bc35aa81fe851ced7d6ec96cc5c906d7bf1b3775))
* **serve:** let --max-pending 0 reject when every session is busy ([#1207](https://github.com/gufo-org/gufo/issues/1207)) ([6858788](https://github.com/gufo-org/gufo/commit/6858788b7cbd20519b5bb7ab16706f244f3fabbd))
* **serve:** parse multipart/form-data bodies per RFC 7578 ([#1176](https://github.com/gufo-org/gufo/issues/1176)) ([5ace393](https://github.com/gufo-org/gufo/commit/5ace393c42025cfe2e6f26642705d425aa2360be))
* **serve:** resume captured prefills before repeating peer work ([#1181](https://github.com/gufo-org/gufo/issues/1181)) ([77621b2](https://github.com/gufo-org/gufo/commit/77621b27db0e4518adeaed012873ffb6d46cc953))
* **windows:** pass GCC-style math and vectorizer flags through clang-cl ([#1215](https://github.com/gufo-org/gufo/issues/1215)) ([192f9ac](https://github.com/gufo-org/gufo/commit/192f9ac51a6d9db6bde571fd598597c9e75bd055))
* **windows:** use the NPU driver's XRT and Xilinx's XRT Windows SDK ([#1204](https://github.com/gufo-org/gufo/issues/1204)) ([eabda7a](https://github.com/gufo-org/gufo/commit/eabda7acffe94a9c07b9285a61e25a700f9ee997))


### Performance

* **cache:** reuse dependency metadata during disk recovery ([#1196](https://github.com/gufo-org/gufo/issues/1196)) ([e8f2fe0](https://github.com/gufo-org/gufo/commit/e8f2fe0e066faa658972b835ee53eaf8bcd23585))
* **cache:** share native transfer streams in Flash-Next ([#1195](https://github.com/gufo-org/gufo/issues/1195)) ([7674e71](https://github.com/gufo-org/gufo/commit/7674e71afbd3f23616d6890adf09a85a0a88ce62))
* **cache:** sync new disk checkpoint payloads concurrently ([#1205](https://github.com/gufo-org/gufo/issues/1205)) ([70bd0fd](https://github.com/gufo-org/gufo/commit/70bd0fdaf313de517c641d6698e38fc32ef0651c))
* **npu:** cut host overhead of EmbeddingGemma 2 on the NPU ([#1225](https://github.com/gufo-org/gufo/issues/1225)) ([e8e60cb](https://github.com/gufo-org/gufo/commit/e8e60cbf53edda24bb4050d0ae18a1652f14dd7c))
* **npu:** run each Q8Gemm matrix as one job and tile host attention ([#1237](https://github.com/gufo-org/gufo/issues/1237)) ([9a198f4](https://github.com/gufo-org/gufo/commit/9a198f46ca5391d0bad1e047f9adbb9c1e10f97a))
* **qwen27b:** capture prompt checkpoints inside the prefill step ([#1224](https://github.com/gufo-org/gufo/issues/1224)) ([a59df29](https://github.com/gufo-org/gufo/commit/a59df2913dd0b1c7765bef41ea251d84917077ca))
* **qwen27b:** share KV tiles across verification rows in split-K attention ([#1185](https://github.com/gufo-org/gufo/issues/1185)) ([e39a314](https://github.com/gufo-org/gufo/commit/e39a314e6fd60ee3d0ae849295a23cdddcb64e59))
* **qwen38-flash-next:** draft MTP proposals with a Q4_K copy of the head prefix ([#1209](https://github.com/gufo-org/gufo/issues/1209)) ([a33323f](https://github.com/gufo-org/gufo/commit/a33323f2581cb5db0f0922f108a20b070a4aa034))
* **qwen:** fuse the vision encoder attention into one WMMA kernel ([#1236](https://github.com/gufo-org/gufo/issues/1236)) ([6bd1051](https://github.com/gufo-org/gufo/commit/6bd1051f7850286a64acdc1fd64569fe4f3952a0))


### Documentation

* add a recipe for running third-party extensions ([#1163](https://github.com/gufo-org/gufo/issues/1163)) ([7b277d6](https://github.com/gufo-org/gufo/commit/7b277d6a0d0462c55749fdf6b4c0d36bd02f0613))
* **install:** keep the NPU out of runtime suspend ([#1226](https://github.com/gufo-org/gufo/issues/1226)) ([8541cd4](https://github.com/gufo-org/gufo/commit/8541cd43a5b2cec7d5d7c0b8ccc4e98ac072ddda))


### Code Refactoring

* **rust:** share ABI guards and run unit tests in CI ([#1182](https://github.com/gufo-org/gufo/issues/1182)) ([580d053](https://github.com/gufo-org/gufo/commit/580d053b92569755efda88f926aa119c15856825))

## [0.34.0](https://github.com/gufo-org/gufo/compare/v0.33.0...v0.34.0) (2026-11-11)


### ⚠ BREAKING CHANGES

* **audio:** decode EmbeddingGemma 2 audio in Rust and drop libsndfile and soxr ([#1118](https://github.com/gufo-org/gufo/issues/1118))

### Features

* **cli:** deprecate --draft-tokens, --min-draft-tokens and --draft-policy ([#1124](https://github.com/gufo-org/gufo/issues/1124)) ([f4bc1ad](https://github.com/gufo-org/gufo/commit/f4bc1adbba91a09788d71523c3212b4fdcb01c16))
* **extensions:** record the source revision of external extensions ([#1162](https://github.com/gufo-org/gufo/issues/1162)) ([5253acc](https://github.com/gufo-org/gufo/commit/5253acc43ddcd4c0bfe17843d6cb7841e7e10c6d))
* **h3:** add FL2VA first- and last-frame keyframe conditioning ([#998](https://github.com/gufo-org/gufo/issues/998)) ([92b3f1b](https://github.com/gufo-org/gufo/commit/92b3f1b9ddbaf3f247f6ceb8711198073b64d244))


### Bug Fixes

* **cache:** remove disk-only metadata admission limits ([#934](https://github.com/gufo-org/gufo/issues/934)) ([12e8b99](https://github.com/gufo-org/gufo/commit/12e8b99f1e01f336a00b1aef5db55ba4a1da18de))
* **cache:** size disk publication validation by the candidate, not the whole tier ([#1121](https://github.com/gufo-org/gufo/issues/1121)) ([b97f3b5](https://github.com/gufo-org/gufo/commit/b97f3b5cf5f507cbfa86a061b9dd380104e84547))
* **ext:** install extension sources that contain file symlinks ([#1151](https://github.com/gufo-org/gufo/issues/1151)) ([7c9328d](https://github.com/gufo-org/gufo/commit/7c9328dca8aa283154bafd547abd5c4be787f54e))
* **qwen38-flash-next:** recover stale MTP backoff after batch observations ([#912](https://github.com/gufo-org/gufo/issues/912)) ([49b5df1](https://github.com/gufo-org/gufo/commit/49b5df18923ad0445b9ff69b3cd9bda213715ff3))
* **serve:** continue the live frontier after a re-tokenized answer ([#1154](https://github.com/gufo-org/gufo/issues/1154)) ([#1158](https://github.com/gufo-org/gufo/issues/1158)) ([850b527](https://github.com/gufo-org/gufo/commit/850b5271258f050847b928d68ab4bbb7c8d83c96))
* **serve:** deprecate the unused shared-byte cache metric ([#1129](https://github.com/gufo-org/gufo/issues/1129)) ([b62b167](https://github.com/gufo-org/gufo/commit/b62b1674ca7f8134a5c1f6487d3dd7690565296c))
* **serve:** do not charge prompt state for preallocated session runners ([#1164](https://github.com/gufo-org/gufo/issues/1164)) ([be3a81a](https://github.com/gufo-org/gufo/commit/be3a81af6283b28641652d231c0e551db8343a97))
* **serve:** refuse prompts that exceed the host prompt-state budget ([#1083](https://github.com/gufo-org/gufo/issues/1083)) ([017e924](https://github.com/gufo-org/gufo/commit/017e92490899d4b5b28ded6eaeb2a25f4f597fee))
* **serve:** return tool-call numbers as the model wrote them ([#1146](https://github.com/gufo-org/gufo/issues/1146)) ([4e95aec](https://github.com/gufo-org/gufo/commit/4e95aecbaec2c61bd2c06900d35c6a51ee4b9f24))
* **tools:** cap JSON numbers at llama.cpp's 16 digits ([#1168](https://github.com/gufo-org/gufo/issues/1168)) ([5319381](https://github.com/gufo-org/gufo/commit/53193819c5fa7e8d01771a3a9e65e0a5f2520a4f))
* **tools:** match llama.cpp nested object defaults ([#1128](https://github.com/gufo-org/gufo/issues/1128)) ([bd6b0fd](https://github.com/gufo-org/gufo/commit/bd6b0fdd083568d5eb485a2f3ba37a118a0a15c4))


### Performance

* **core:** reduce CPU overhead in sampling and n-gram lookups ([#1127](https://github.com/gufo-org/gufo/issues/1127)) ([ca6955c](https://github.com/gufo-org/gufo/commit/ca6955c4c87bd7b2fe67ad3d878424812c0ef807))
* **qwen38:** reuse Q8 activations from batched HC mixing ([#958](https://github.com/gufo-org/gufo/issues/958)) ([5f12c75](https://github.com/gufo-org/gufo/commit/5f12c75390437253366229bfe269a3999b366d0b))
* **qwen:** fuse the batched target FFN HC pair ([#969](https://github.com/gufo-org/gufo/issues/969)) ([f01a457](https://github.com/gufo-org/gufo/commit/f01a457022a3abd180f5eb1bc4315f918b1bdc24))
* **qwen:** Windows table for the Qwen3.8-27B verification GEMM shapes ([#1122](https://github.com/gufo-org/gufo/issues/1122)) ([b1899cf](https://github.com/gufo-org/gufo/commit/b1899cfac066358fcbce2e09030ebd7bc6e9a96d))


### Documentation

* log the first HRX runtime experiments ([#1145](https://github.com/gufo-org/gufo/issues/1145)) ([2e8098f](https://github.com/gufo-org/gufo/commit/2e8098f0d65049e6b0f9a7255241bf363f9b266b))
* **qwen27b:** pin the Unsloth Dynamic 3.1 Q4_K_XL revision ([#1167](https://github.com/gufo-org/gufo/issues/1167)) ([dbfe834](https://github.com/gufo-org/gufo/commit/dbfe834daf92ddf002c9a6872f63bc8a371dce03))


### Code Refactoring

* **audio:** decode EmbeddingGemma 2 audio in Rust and drop libsndfile and soxr ([#1118](https://github.com/gufo-org/gufo/issues/1118)) ([77b6ccf](https://github.com/gufo-org/gufo/commit/77b6ccf6ebf9a5841b44bc4ba1ee914906a85e9d))
* **serve:** parse WebSocket frames and base64 in Rust ([#1149](https://github.com/gufo-org/gufo/issues/1149)) ([b50ef15](https://github.com/gufo-org/gufo/commit/b50ef15966d5ac73fbe63914f583daf80da73f09))

## [0.33.0](https://github.com/gufo-org/gufo/compare/v0.32.0...v0.33.0) (2026-11-09)


### Features

* **ext:** add image provider startup options and request capability validation ([#1050](https://github.com/gufo-org/gufo/issues/1050)) ([00d7ccb](https://github.com/gufo-org/gufo/commit/00d7ccb0939f415df151418cc03f7667e9ee5c7e))
* **ext:** let component caches set their transfer stream count ([#1108](https://github.com/gufo-org/gufo/issues/1108)) ([2fd9e46](https://github.com/gufo-org/gufo/commit/2fd9e460973399befa7da01eeba9ce3db7ededbf))


### Bug Fixes

* **cache:** keep snapshot copies inside one host registration ([#1117](https://github.com/gufo-org/gufo/issues/1117)) ([3016d65](https://github.com/gufo-org/gufo/commit/3016d6520585027916f844292aa1d019f9a04cc2))
* **cache:** let optional copies displace conversations unused for one record turnover ([#1104](https://github.com/gufo-org/gufo/issues/1104)) ([fe2694b](https://github.com/gufo-org/gufo/commit/fe2694bce83008910fe135d6f800846b5d5673cb))
* **ds4:** keep DSpark greedy output equal to plain decoding ([#1105](https://github.com/gufo-org/gufo/issues/1105)) ([8c332a0](https://github.com/gufo-org/gufo/commit/8c332a023d522f9c8ad9ad75717d66259deabdd7))
* **functional:** let the text suites run models without a Qwen or DeepSeek preset ([#1103](https://github.com/gufo-org/gufo/issues/1103)) ([718a388](https://github.com/gufo-org/gufo/commit/718a388d031364e5707f11fc21890b6b4f54c24a))
* **qwen38-flash-next:** measure the decode shared-expert overlap before using it ([#1107](https://github.com/gufo-org/gufo/issues/1107)) ([#1112](https://github.com/gufo-org/gufo/issues/1112)) ([365cc5a](https://github.com/gufo-org/gufo/commit/365cc5a5f8f16f8c83d585d7d794a5b2983be900))
* **serve:** read the DXGI budget for state capacity on Windows iGPUs ([#910](https://github.com/gufo-org/gufo/issues/910)) ([3a89a05](https://github.com/gufo-org/gufo/commit/3a89a056ba660aee54413443aa8e78b80b5992c6))


### Performance

* **ds4:** faster DeepSeek V4 Flash decode from two HC kernel changes ([#1106](https://github.com/gufo-org/gufo/issues/1106)) ([5f9612c](https://github.com/gufo-org/gufo/commit/5f9612c3b19ab6676b842095bc88bb9b32da5cf0))


### Documentation

* rewrite the README as a short front page ([#1115](https://github.com/gufo-org/gufo/issues/1115)) ([2dac5ee](https://github.com/gufo-org/gufo/commit/2dac5eeb470f5939243375674efab2ae70ec4b85))


### Code Refactoring

* **audio:** decode WAV with one Rust decoder for serve, Qwen3-ASR and Qwen3-TTS ([#1110](https://github.com/gufo-org/gufo/issues/1110)) ([768a482](https://github.com/gufo-org/gufo/commit/768a482f780bc17c08a740855d35de2de5846e09))

## [0.32.0](https://github.com/gufo-org/gufo/compare/v0.31.0...v0.32.0) (2026-11-08)


### Features

* **ds4:** split prompt passes by layers so other sessions keep decoding ([#1080](https://github.com/gufo-org/gufo/issues/1080)) ([cf68c63](https://github.com/gufo-org/gufo/commit/cf68c63f1e9e370dd6f799dc468ff5bd2b4c2516))
* **ext:** add optional text hidden-state encoding to text runners ([#1073](https://github.com/gufo-org/gufo/issues/1073)) ([aac3f84](https://github.com/gufo-org/gufo/commit/aac3f843f9348dcf474e8bc4c126dbcb3a0e9d75))
* **ext:** deliver declared provider options to text runners and commands ([#1046](https://github.com/gufo-org/gufo/issues/1046)) ([832ecdb](https://github.com/gufo-org/gufo/commit/832ecdbbd3d6f4886f25ae19cc2a8b157f5dece9))
* **ext:** experiment with extensions built as loadable modules ([#1077](https://github.com/gufo-org/gufo/issues/1077)) ([0fb50ce](https://github.com/gufo-org/gufo/commit/0fb50ce436044a9687c78635e7afbc2bb65fc6f4))
* **ext:** let text providers declare their speculation defaults ([#1047](https://github.com/gufo-org/gufo/issues/1047)) ([4938016](https://github.com/gufo-org/gufo/commit/49380168782f37d3967c3687ea07d7c78d86b3b9))
* **ext:** let text runners see the whole prompt end during prefill ([#1069](https://github.com/gufo-org/gufo/issues/1069)) ([fb619ba](https://github.com/gufo-org/gufo/commit/fb619ba141ae4fcf70c43e27de43662622c94ddf))
* **ext:** let text runners split prompt passes by layers so other sessions keep decoding ([#1039](https://github.com/gufo-org/gufo/issues/1039)) ([1e74ffa](https://github.com/gufo-org/gufo/commit/1e74ffa49188eee250e5ebd1a11b08975c0f1318))
* **ext:** open GGUF tensors core cannot size for providers that accept them ([#966](https://github.com/gufo-org/gufo/issues/966)) ([e120193](https://github.com/gufo-org/gufo/commit/e1201933cac8e243a92777515c340fcdffb3490a))
* **qwen27b:** split prompt passes by layers so other sessions keep decoding ([#1079](https://github.com/gufo-org/gufo/issues/1079)) ([90b9745](https://github.com/gufo-org/gufo/commit/90b9745fd6692b53eb3359458fc933cdb2037615))
* **qwen38-flash-next:** split prompt passes by layers so other sessions keep decoding ([#1042](https://github.com/gufo-org/gufo/issues/1042)) ([3888e22](https://github.com/gufo-org/gufo/commit/3888e22eff4f63851c46c51107a82ca892f494a9))
* **serve:** add llama-server's /tokenize ([#1082](https://github.com/gufo-org/gufo/issues/1082)) ([6d79381](https://github.com/gufo-org/gufo/commit/6d79381486b6213c726cd9f57ecedde75645b649))
* **server:** deprecate --prefill-chunk now that prompts beside decoders are split by layers ([#1095](https://github.com/gufo-org/gufo/issues/1095)) ([12f8d8a](https://github.com/gufo-org/gufo/commit/12f8d8ab9a944b2df3efe388b44246ec37923c53))


### Bug Fixes

* **bench:** let model-bench measure models without a speculative mode ([#1099](https://github.com/gufo-org/gufo/issues/1099)) ([17d6fa2](https://github.com/gufo-org/gufo/commit/17d6fa256158096b3452d31fd157b2e78134ff32))
* **ds4:** build the Q8 to F16 weight cache in one pass so output never depends on free memory ([#1045](https://github.com/gufo-org/gufo/issues/1045)) ([211dba4](https://github.com/gufo-org/gufo/commit/211dba49fa736466d55feb66870aeeff05bef38a))
* **ds4:** compare GGUF float metadata with a relative tolerance ([#1065](https://github.com/gufo-org/gufo/issues/1065)) ([800eb68](https://github.com/gufo-org/gufo/commit/800eb68d1245098553619df4ccc1ace3d71495d8))
* **json:** accept annotation keywords such as $schema in strict schemas ([#1059](https://github.com/gufo-org/gufo/issues/1059)) ([de29d6a](https://github.com/gufo-org/gufo/commit/de29d6a7b2f95ecb2fb756d8f8ad632e5569061a))
* **json:** accept general type unions in strict tool schemas ([#1052](https://github.com/gufo-org/gufo/issues/1052)) ([0f251d4](https://github.com/gufo-org/gufo/commit/0f251d4a850328b3e4e76eda4170e5cab730c014))
* **qwen38_flash_next:** decline checkpoints with unsupported expert formats in the probe ([#1041](https://github.com/gufo-org/gufo/issues/1041)) ([b7cf081](https://github.com/gufo-org/gufo/commit/b7cf081da29d8757de139399989ee6849c24b173))
* **sampling:** end a reasoning budget when the constraint grammar leaves reasoning ([#1064](https://github.com/gufo-org/gufo/issues/1064)) ([f07fd2f](https://github.com/gufo-org/gufo/commit/f07fd2fefcc72f538beed6bcd7c8f4d88b788f3e))
* **serve:** keep a tool opener's leading separator out of required structured replies ([#1043](https://github.com/gufo-org/gufo/issues/1043)) ([1175eeb](https://github.com/gufo-org/gufo/commit/1175eebeb8eb069809fd5fe2582d7bcb448adaa2))
* **serve:** refuse a RAM cache the host cannot hold with the remedies instead of bad_alloc ([#1063](https://github.com/gufo-org/gufo/issues/1063)) ([0d12f7b](https://github.com/gufo-org/gufo/commit/0d12f7b7f2e1518375d5b649026997f030b29cd6))


### Performance

* **ds4:** faster DeepSeek V4 Flash decode at long context ([#1062](https://github.com/gufo-org/gufo/issues/1062)) ([0e2cab6](https://github.com/gufo-org/gufo/commit/0e2cab6cc2e86a03082df4381662d66b4317384f))
* **image:** decode PNG with new Rust png crate ([#913](https://github.com/gufo-org/gufo/issues/913)) ([c229292](https://github.com/gufo-org/gufo/commit/c229292182781568ec10c769ef6315f064a0f21f))
* **qwen38-flash-next:** overlap the shared expert with routed experts on decode ([#1048](https://github.com/gufo-org/gufo/issues/1048)) ([80786f7](https://github.com/gufo-org/gufo/commit/80786f73d9287abc9a00a68207b387383242ef89))


### Documentation

* keep installed extensions in a container volume ([#1094](https://github.com/gufo-org/gufo/issues/1094)) ([53cc9a5](https://github.com/gufo-org/gufo/commit/53cc9a51bbd1a41bceb63ec3b4c5303c99f31877))
* rework documentation into public and internal pages ([#1090](https://github.com/gufo-org/gufo/issues/1090)) ([cf86cb2](https://github.com/gufo-org/gufo/commit/cf86cb2717ef1275ddbf1506ff3ab7a6df88785c))
* say where each documentation version is published ([#1093](https://github.com/gufo-org/gufo/issues/1093)) ([8d72025](https://github.com/gufo-org/gufo/commit/8d7202502ba816d14278673f72c0095c194a9987))


### Code Refactoring

* **sched:** move the text scheduler's work-unit policy into src/sched ([#1037](https://github.com/gufo-org/gufo/issues/1037)) ([6cc8a42](https://github.com/gufo-org/gufo/commit/6cc8a42ca84438a0566ee498a315f35c6190dc8e))

## [0.31.0](https://github.com/gufo-org/gufo/compare/v0.30.0...v0.31.0) (2026-11-05)


### Features

* **cache:** add window-row components for sliding-window attention ([#1010](https://github.com/gufo-org/gufo/issues/1010)) ([555f859](https://github.com/gufo-org/gufo/commit/555f859fc3f6d4dd0c74cb42f4a3f7fbca8bef3a))
* **ext:** add public link targets for extension executables ([#1032](https://github.com/gufo-org/gufo/issues/1032)) ([55c21af](https://github.com/gufo-org/gufo/commit/55c21af0753a9baff538373078f753b5878ae15f))
* **ext:** keep indivisible prompt spans whole across prefill stops and checkpoints ([#1011](https://github.com/gufo-org/gufo/issues/1011)) ([d02a1d2](https://github.com/gufo-org/gufo/commit/d02a1d2d5fe36f6e5683b762cda05618283d13f5))
* **ext:** let text providers declare their reasoning delimiters ([#1008](https://github.com/gufo-org/gufo/issues/1008)) ([2728aa7](https://github.com/gufo-org/gufo/commit/2728aa7e221f01e85792b4f9745834c76651a6f4))
* **ext:** let text providers register native tool dialects ([#1013](https://github.com/gufo-org/gufo/issues/1013)) ([2c97b72](https://github.com/gufo-org/gufo/commit/2c97b72d8671ddd0c74ae7d517b8cef4ebb78871))
* **ext:** let text providers supply sampling defaults and restore them in prompt and chat ([#1009](https://github.com/gufo-org/gufo/issues/1009)) ([3115315](https://github.com/gufo-org/gufo/commit/311531543e0470cc666097eabf1940be61378218))


### Bug Fixes

* **gguf:** open tensorless split shards that end without data padding ([#1021](https://github.com/gufo-org/gufo/issues/1021)) ([118b7c6](https://github.com/gufo-org/gufo/commit/118b7c63f825bb9dde2e6de2285ed2c9be005019))


### Code Refactoring

* **ext:** make the component cache the only continuation contract ([#1026](https://github.com/gufo-org/gufo/issues/1026)) ([65fe68a](https://github.com/gufo-org/gufo/commit/65fe68a9f39650a98a65ba80d6adcc80129992de))

## [0.30.0](https://github.com/gufo-org/gufo/compare/v0.29.0...v0.30.0) (2026-11-04)


### Features

* **cache:** migrate DeepSeek V4 Flash to the component cache ([#1003](https://github.com/gufo-org/gufo/issues/1003)) ([b29229e](https://github.com/gufo-org/gufo/commit/b29229e349c8a36ac284c8ff0134b9e0c1cf808f))
* **cache:** remove the legacy continuation cache ([#1014](https://github.com/gufo-org/gufo/issues/1014)) ([4fc4a22](https://github.com/gufo-org/gufo/commit/4fc4a2236b5421b8feb13269c2acd55b30b5a804))
* **ext:** add a public link target for the component cache ([#1006](https://github.com/gufo-org/gufo/issues/1006)) ([346db1d](https://github.com/gufo-org/gufo/commit/346db1d075fcb7fd47964b155ab9dda6bd7354a9))


### Bug Fixes

* **json:** keep tool argument schemas beside arrays without items ([#1012](https://github.com/gufo-org/gufo/issues/1012)) ([da04ba5](https://github.com/gufo-org/gufo/commit/da04ba521b801398facede6d323a6b2b77c3e9bc))
* **qwen38-flash-next:** end capacity-limited prefill steps on the selection block ([#1016](https://github.com/gufo-org/gufo/issues/1016)) ([186a507](https://github.com/gufo-org/gufo/commit/186a507da77bcbb3e8f0cfbd49f688f88535e9e2))


### Performance

* **qwen38-flash-next:** capture prompt checkpoints inside prefill passes without splitting them ([#963](https://github.com/gufo-org/gufo/issues/963)) ([6667372](https://github.com/gufo-org/gufo/commit/6667372738422619691663e9afefd6e0d4c16c3d))

## [0.29.0](https://github.com/gufo-org/gufo/compare/v0.28.1...v0.29.0) (2026-11-04)


### ⚠ BREAKING CHANGES

* make nix flake check the canonical hosted gate ([#981](https://github.com/gufo-org/gufo/issues/981))

### Features

* **core:** open IQ2_XS, IQ2_S, IQ3_XXS, IQ1_S and IQ1_M tensors and dequantize every GGML block format ([#930](https://github.com/gufo-org/gufo/issues/930)) ([b20b5bd](https://github.com/gufo-org/gufo/commit/b20b5bd49b970024493241f15d1e5d73ac605e5d))
* **embedding:** select the EmbeddingGemma 2 video frame budget per request ([#888](https://github.com/gufo-org/gufo/issues/888)) ([eddcfea](https://github.com/gufo-org/gufo/commit/eddcfea65bd836f75eaa79c4203171ab8478c797))
* **extensions:** add realtime speech, speak and decision contracts ([#942](https://github.com/gufo-org/gufo/issues/942)) ([13f6456](https://github.com/gufo-org/gufo/commit/13f6456628bfaa17aa5d5cef1ed0922a738a1f39))
* **extensions:** add source extension infrastructure and separate model execution ([#911](https://github.com/gufo-org/gufo/issues/911)) ([6b6a6b0](https://github.com/gufo-org/gufo/commit/6b6a6b04fab46f610d1725368cdd2db3e5b2c3ce))
* **extensions:** derive API revisions from permanent change records ([#940](https://github.com/gufo-org/gufo/issues/940)) ([f25f474](https://github.com/gufo-org/gufo/commit/f25f4744a6348e6c9670e2684a0a1f898c1b69ca))
* **extensions:** generate infrastructure from model metadata ([#927](https://github.com/gufo-org/gufo/issues/927)) ([2ea2ccd](https://github.com/gufo-org/gufo/commit/2ea2ccd39efbea790957a8cc1215cd66ce27fee9))
* **extensions:** generate Nix serving options from metadata ([#947](https://github.com/gufo-org/gufo/issues/947)) ([6bbb6bb](https://github.com/gufo-org/gufo/commit/6bbb6bb6bddcb26f18f9f845331c2f8755f3fd7c))
* **extensions:** migrate embeddinggemma pilot to isolated extension ([#924](https://github.com/gufo-org/gufo/issues/924)) ([8fec1ce](https://github.com/gufo-org/gufo/commit/8fec1ce96bffc728e03a9e271e787cef4a48bbda))
* **extensions:** migrate speech, audio, image, and video models to extensions ([#931](https://github.com/gufo-org/gufo/issues/931)) ([8f5aece](https://github.com/gufo-org/gufo/commit/8f5aece0c27ca35e3a0831da9ff960e8be78b30e))
* **extensions:** migrate text generation models (Cards 19-22) ([#935](https://github.com/gufo-org/gufo/issues/935)) ([385d9a7](https://github.com/gufo-org/gufo/commit/385d9a7f83c0328fa2655bec1aee681606d53445))
* **extensions:** publish public api surface, migrate model includes, and add test support ([#922](https://github.com/gufo-org/gufo/issues/922)) ([0071637](https://github.com/gufo-org/gufo/commit/00716376fd949c3c867b08497d5848ad9ccd57f5))
* **extensions:** support external extension source trees (Card 23) ([#936](https://github.com/gufo-org/gufo/issues/936)) ([9d1e7c8](https://github.com/gufo-org/gufo/commit/9d1e7c8ef74f831aeb833befb522d3a31fb9cc33))
* **image:** support Qwen Image 2.1 Turbo generation and editing ([#784](https://github.com/gufo-org/gufo/issues/784)) ([05f0a9a](https://github.com/gufo-org/gufo/commit/05f0a9a0f7cf9b72f7cfd92eca018265ad323aec))
* **qwen38-flash-next:** read Q8_0 PLE n-gram tables ([#884](https://github.com/gufo-org/gufo/issues/884)) ([2a9dd9c](https://github.com/gufo-org/gufo/commit/2a9dd9c5d4e38289378ac98cc243899670b21418))
* **qwen38-flash-next:** scale YaRN with the context a session holds ([#905](https://github.com/gufo-org/gufo/issues/905)) ([e28fef4](https://github.com/gufo-org/gufo/commit/e28fef40aaa4baa7d8a169e93214e145f888c0cf))
* **serve:** drop API-key auth, accept model aliases in every modality, answer GET / with health ([#957](https://github.com/gufo-org/gufo/issues/957)) ([#967](https://github.com/gufo-org/gufo/issues/967)) ([9bd24d2](https://github.com/gufo-org/gufo/commit/9bd24d26b066ce08a463c2def8da9acb95c75338))
* **serve:** report completion_tokens_details.reasoning_tokens on chat completions ([#915](https://github.com/gufo-org/gufo/issues/915)) ([6ab4569](https://github.com/gufo-org/gufo/commit/6ab4569ba127c4324f85aa8298f856c7eadb085a))
* **tts:** declare voice and reference conditioning capabilities independently of Qwen variants ([#984](https://github.com/gufo-org/gufo/issues/984)) ([159f2b8](https://github.com/gufo-org/gufo/commit/159f2b846471355d9af3010edffa7943a0e3efb9))


### Bug Fixes

* **cache:** align Flash-Next prefill and keep disk readahead progressing ([#877](https://github.com/gufo-org/gufo/issues/877)) ([18c89e3](https://github.com/gufo-org/gufo/commit/18c89e3ba1308ae82b4d77c1b0f586c7002fc4dd))
* **cache:** refuse a RAM-cache segment only when registering it cuts the heap below the reserve ([#903](https://github.com/gufo-org/gufo/issues/903)) ([8ab834a](https://github.com/gufo-org/gufo/commit/8ab834a5902bf19341750daecf27516a57840dd1))
* **ds4:** default the served context to the GGUF native length ([#946](https://github.com/gufo-org/gufo/issues/946)) ([b6336a3](https://github.com/gufo-org/gufo/commit/b6336a34575e80ab0a8cc00b393d0988586ba92d))
* **ds4:** keep caller text out of DeepSeek control tokens ([#691](https://github.com/gufo-org/gufo/issues/691)) ([6246d77](https://github.com/gufo-org/gufo/commit/6246d77a2214c08e813def5fe078779da34fee34))
* **qwen38_flash_next:** restore serving concurrency and GPU tests ([#953](https://github.com/gufo-org/gufo/issues/953)) ([6a02743](https://github.com/gufo-org/gufo/commit/6a027439d7a00dd8fcd3717ef2bdf3795dc21818))
* **qwen38-flash-next:** count the draft block's hidden row beside wide copy rows in session bytes ([#993](https://github.com/gufo-org/gufo/issues/993)) ([805c942](https://github.com/gufo-org/gufo/commit/805c9421550ab1379b6d83d277bd8957c4e2b4b2))
* **qwen38-flash-next:** keep cached requests alive without snapshot device headroom and return to 4,096-row prefill passes ([#954](https://github.com/gufo-org/gufo/issues/954)) ([abb6aca](https://github.com/gufo-org/gufo/commit/abb6acabce3e7fed3bdf819e73c62c4e4518d16a))
* **qwen38-flash-next:** sweep pre-budget rows densely in budget-crossing chains ([#876](https://github.com/gufo-org/gufo/issues/876)) ([2e6aa96](https://github.com/gufo-org/gufo/commit/2e6aa96ce20a0e244561cb86915dd79260042eac))
* **qwen38-flash-next:** widen BF16 HC inject rows to F32 and keep the mixer's F32 rows beside a separate inject projection ([#950](https://github.com/gufo-org/gufo/issues/950)) ([67dd635](https://github.com/gufo-org/gufo/commit/67dd6354c73fb1325809c7a8f47dd3d30105638c))
* **serve:** ignore unknown request fields on embeddings, audio, image and video routes ([#968](https://github.com/gufo-org/gufo/issues/968)) ([9b3b1f4](https://github.com/gufo-org/gufo/commit/9b3b1f4844c5845d007d762b0a33d8c346686a4d))
* **serve:** mark realtime responses active before announcing them ([#999](https://github.com/gufo-org/gufo/issues/999)) ([6905be2](https://github.com/gufo-org/gufo/commit/6905be287ea9945e2f59ecb63a6d59b912ad5b58))
* **serve:** report sizes and fitting sessions when request states exceed capacity ([#964](https://github.com/gufo-org/gufo/issues/964)) ([b911c15](https://github.com/gufo-org/gufo/commit/b911c150e9cd6e4d6daf842826d0df5242c5387f))
* **tts:** use provider output sample rates in streaming metadata and metrics ([#983](https://github.com/gufo-org/gufo/issues/983)) ([6b58387](https://github.com/gufo-org/gufo/commit/6b583876e9b4d7c32f212b63d4e672b9d883a12f))
* **windows:** keep same-named HIP sources from swapping device code ([#914](https://github.com/gufo-org/gufo/issues/914)) ([eb31391](https://github.com/gufo-org/gufo/commit/eb313910a53e9fa9029a488d68f17591cf935d39))


### Performance

* **cache:** back off idle-spill polling while another slot keeps the device busy ([#881](https://github.com/gufo-org/gufo/issues/881)) ([31c3b3a](https://github.com/gufo-org/gufo/commit/31c3b3a0f2def671a5d009eabed546678687524b))
* **ds4:** faster DeepSeek V4 Flash decode, top-p sampling, and unaligned resumed prefill ([#897](https://github.com/gufo-org/gufo/issues/897)) ([bdf800d](https://github.com/gufo-org/gufo/commit/bdf800de477e980904c26aad483123af7dfa6583))
* **qwen27b:** draft DFlash2 through the shared prefix-plus-table output head ([#988](https://github.com/gufo-org/gufo/issues/988)) ([49eeada](https://github.com/gufo-org/gufo/commit/49eeada660a08fbdb11b33eada60a79f4695bfe2))
* **qwen27b:** verify long prompt-lookup copies in one wide pass ([#992](https://github.com/gufo-org/gufo/issues/992)) ([d2b01f2](https://github.com/gufo-org/gufo/commit/d2b01f24a9a70104170bfe69bd4752fb7ce8e4e1))
* **qwen38-flash-next:** fuse the prefill DeltaNet norms, gates, recurrence and epilogue ([#895](https://github.com/gufo-org/gufo/issues/895)) ([a6c53a6](https://github.com/gufo-org/gufo/commit/a6c53a62736cb634c881cedc8b708ca739c0cbb9))
* **qwen38-flash-next:** prefill lone prompts in 16,384-row passes with grouped GEMM rasters ([#933](https://github.com/gufo-org/gufo/issues/933)) ([0bc453f](https://github.com/gufo-org/gufo/commit/0bc453f22162bde72bbe6c32824caa797396dd15))
* **qwen38-flash-next:** register-resident routed prefill experts over one 128-token map ([#890](https://github.com/gufo-org/gufo/issues/890)) ([9fbe751](https://github.com/gufo-org/gufo/commit/9fbe75107e9e1b6a662d4f3eae3d7510b247c3c5))
* **qwen38-flash-next:** run a decode batch's HC combine and Q8_0 mixer in one launch ([#894](https://github.com/gufo-org/gufo/issues/894)) ([eb1d52e](https://github.com/gufo-org/gufo/commit/eb1d52e68a9e57a1dc03d2176ab2e10e5fbbcbac))
* **qwen38-flash-next:** verify long prompt-lookup copies in one wide pass ([#961](https://github.com/gufo-org/gufo/issues/961)) ([96c9a0f](https://github.com/gufo-org/gufo/commit/96c9a0f535945a0a2c6330a1aa4ab4ad48aae052))
* **qwen:** specialize the K-quant warp dot and run K-quant GEMV one row per warp ([#995](https://github.com/gufo-org/gufo/issues/995)) ([1c75887](https://github.com/gufo-org/gufo/commit/1c75887ba3e4c009c07518b7ffdc9b324ccf78e8))
* **qwen:** step IQ4 small-batch K-quant tokens so ROCm 10.1 does not spill ([#990](https://github.com/gufo-org/gufo/issues/990)) ([56ed8f4](https://github.com/gufo-org/gufo/commit/56ed8f4d2308da6ff30b4502a850b4e5d2113d94))


### Documentation

* **extensions:** mark cards 27-29 won't do ([#955](https://github.com/gufo-org/gufo/issues/955)) ([c32136f](https://github.com/gufo-org/gufo/commit/c32136f87c29e83dd55ab66c5e703e895ab8f03e))
* **extensions:** record Card 24 external LFM3 text provider conformance ([#938](https://github.com/gufo-org/gufo/issues/938)) ([7b9122f](https://github.com/gufo-org/gufo/commit/7b9122f279e953fb4dbf4d8006c7e856007e752f))
* **serve:** document usage.gufo cache snapshot, disk and shared-prefix fields ([#919](https://github.com/gufo-org/gufo/issues/919)) ([c7c4177](https://github.com/gufo-org/gufo/commit/c7c4177ef0fc931cf928283e70cdbcf898171483))
* **server:** document llama-swap readiness configuration ([#941](https://github.com/gufo-org/gufo/issues/941)) ([9be1f72](https://github.com/gufo-org/gufo/commit/9be1f725d8b9564ea3172ca4c08e6af10c5982e9))


### Continuous Integration

* make nix flake check the canonical hosted gate ([#981](https://github.com/gufo-org/gufo/issues/981)) ([108ade2](https://github.com/gufo-org/gufo/commit/108ade2718a7a2e2130cb2df02a568c228ec03f1))

## [0.28.1](https://github.com/gufo-org/gufo/compare/v0.28.0...v0.28.1) (2026-10-31)


### Bug Fixes

* **qwen38-flash-next:** keep prefill rows independent of the pass route ([#875](https://github.com/gufo-org/gufo/issues/875)) ([192b75a](https://github.com/gufo-org/gufo/commit/192b75a8b6079b498461b598b8514ecd05d71caf))


### Performance

* **qwen38-flash-next:** end MTP chains at the first unconfident draft ([#882](https://github.com/gufo-org/gufo/issues/882)) ([5d66de8](https://github.com/gufo-org/gufo/commit/5d66de8cd98e7c09ed4b6ee0af0c195adc3f861d))

## [0.28.0](https://github.com/gufo-org/gufo/compare/v0.27.0...v0.28.0) (2026-10-30)


### Features

* **embedding:** select the EmbeddingGemma 2 image budget per request ([#870](https://github.com/gufo-org/gufo/issues/870)) ([6650f68](https://github.com/gufo-org/gufo/commit/6650f682beffda233f29cf4c69f83c022ff87a27))
* **embeddings:** support video inputs ([#869](https://github.com/gufo-org/gufo/issues/869)) ([a3edb56](https://github.com/gufo-org/gufo/commit/a3edb56f8fb079ac4232699ede7b8a963552217f))


### Bug Fixes

* **qwen-image:** stream weights from the safetensors files, not the mapping ([#830](https://github.com/gufo-org/gufo/issues/830)) ([19968dc](https://github.com/gufo-org/gufo/commit/19968dcd2d89d370474ed1c4490d3b4a70d1708b))


### Performance

* **qwen:** tune Qwen3.8-27B verification GEMM geometries at 2-8 rows ([#874](https://github.com/gufo-org/gufo/issues/874)) ([72dc1a0](https://github.com/gufo-org/gufo/commit/72dc1a091bd98a6a8d3aa6cadf5a8783f785fdfd))

## [0.27.0](https://github.com/gufo-org/gufo/compare/v0.26.0...v0.27.0) (2026-10-29)


### Features

* **minimax_h3:** run MiniMax H3 on Windows (MP4 mux, prompt-encoder loading, rocBLAS fallbacks) ([#856](https://github.com/gufo-org/gufo/issues/856)) ([6feba90](https://github.com/gufo-org/gufo/commit/6feba9060477e0d5358deee40ca978c37f3b3d77))
* **serve:** add cache_persist=false to keep a request's prompt off the disk cache ([#811](https://github.com/gufo-org/gufo/issues/811)) ([b7a2d61](https://github.com/gufo-org/gufo/commit/b7a2d616f09cb64b7c438ad86762e02aa8d10c51))
* **serve:** support generated token logprobs ([#814](https://github.com/gufo-org/gufo/issues/814)) ([e590d17](https://github.com/gufo-org/gufo/commit/e590d170f903967d7547c1d0d7037e1ce3c03ab4))


### Bug Fixes

* **ci:** pack the Windows release ZIP without ./ entry names ([#868](https://github.com/gufo-org/gufo/issues/868)) ([e011849](https://github.com/gufo-org/gufo/commit/e011849cab12f78b3284c3eb6a917681be1abf83))
* **loader:** retry any failed unbuffered weight read through the buffered file ([#858](https://github.com/gufo-org/gufo/issues/858)) ([abbc5cb](https://github.com/gufo-org/gufo/commit/abbc5cb8c3e72c76b35a2a371b1e0959b874442f))
* **qwen-flash:** bound draft-ID remapping and block selection by their buffers ([#849](https://github.com/gufo-org/gufo/issues/849)) ([81ff13c](https://github.com/gufo-org/gufo/commit/81ff13c3d394eb919d91074331ddd8d21701db45))
* **qwen-flash:** preserve YaRN in batched MTP cache catch-up ([#854](https://github.com/gufo-org/gufo/issues/854)) ([0f34adc](https://github.com/gufo-org/gufo/commit/0f34adcb8972979a3ea2160fea62bea41c7bb00a))
* **qwen38-flash-next:** run Q8_0 inject and alpha/beta weights on their F32 kernels ([#788](https://github.com/gufo-org/gufo/issues/788)) ([7b94a6a](https://github.com/gufo-org/gufo/commit/7b94a6a3fc52de630c15a822a0659a3e25f46bf7))
* **qwen38-flash-next:** start each qfn_mmq stream arena small and grow it in blocks ([#740](https://github.com/gufo-org/gufo/issues/740)) ([1a6655f](https://github.com/gufo-org/gufo/commit/1a6655fcb1c63f7e1e8aae7394e9c903b25ad91f))
* **qwen:** size the Q8_0 prefill GEMM activation scratch for its sum sidecar ([#777](https://github.com/gufo-org/gufo/issues/777)) ([2f10b15](https://github.com/gufo-org/gufo/commit/2f10b15d6deab4b19e7c45583ede120bb28dd2ed))


### Performance

* **qwen-flash:** keep the fused WMMA prefill attention past 262,144 visible tokens ([#866](https://github.com/gufo-org/gufo/issues/866)) ([538f6e4](https://github.com/gufo-org/gufo/commit/538f6e4dcb2d6a9d9574c9d6b001eea33c5e9c37))
* **qwen:** run split 9-15-row K-quant prefill GEMM calls as one masked 16-row pass ([#779](https://github.com/gufo-org/gufo/issues/779)) ([1fc829e](https://github.com/gufo-org/gufo/commit/1fc829eaef81a7fa26a3d3dfc3380c2eba80b99e))

## [0.26.0](https://github.com/gufo-org/gufo/compare/v0.25.0...v0.26.0) (2026-10-28)


### Features

* **embedding:** support native audio embeddings ([#819](https://github.com/gufo-org/gufo/issues/819)) ([1c62f0a](https://github.com/gufo-org/gufo/commit/1c62f0a9f96aec33c8128bf652eff312bdf56f90))
* **serve:** add llama-server's /apply-template ([#821](https://github.com/gufo-org/gufo/issues/821)) ([5efd8b7](https://github.com/gufo-org/gufo/commit/5efd8b772fc22a96adc9748db0c404434039fb00))
* **serve:** let --cache-ram-bytes turn the RAM cache off ([#783](https://github.com/gufo-org/gufo/issues/783)) ([62f0b96](https://github.com/gufo-org/gufo/commit/62f0b96a7b8ae37c8bfa08fcdca5c15989bf35dd))
* **serve:** select EmbeddingGemma 2 checkpoint prompts by name ([#823](https://github.com/gufo-org/gufo/issues/823)) ([ec4aacb](https://github.com/gufo-org/gufo/commit/ec4aacba29a497f72fb48d4fe246138f593911f5))


### Bug Fixes

* **audio:** drop resident safetensors pages after the TTS and ASR uploads ([#845](https://github.com/gufo-org/gufo/issues/845)) ([f1b6c54](https://github.com/gufo-org/gufo/commit/f1b6c54f1fe6145d40d93b820196974e6110840f))
* **build:** load the patched ROCr from build-tree HIP binaries ([#841](https://github.com/gufo-org/gufo/issues/841)) ([4a4a47c](https://github.com/gufo-org/gufo/commit/4a4a47c131890f417256c13e43e6adc925895ee7))
* **embedding:** accept MP3s without a Xing header and audio in llama.cpp multimodal_data ([#828](https://github.com/gufo-org/gufo/issues/828)) ([e472f83](https://github.com/gufo-org/gufo/commit/e472f8337161f2ca49b36a14c809777b645c0202))
* **qwen-flash:** remove lossy chunked DeltaNet prefill ([#850](https://github.com/gufo-org/gufo/issues/850)) ([c92b19c](https://github.com/gufo-org/gufo/commit/c92b19c5dc7ec12f83d0c2a5603cda78cc200b3e))
* **qwen:** keep model weights in device memory when the heap has room ([#708](https://github.com/gufo-org/gufo/issues/708)) ([5131f34](https://github.com/gufo-org/gufo/commit/5131f348c7372a4588f356ebb421b9be62ba2d7b))
* **rocm:** qualify image, H3, DeepSeek and Qwen models on 10.1 ([#768](https://github.com/gufo-org/gufo/issues/768)) ([c0e0be5](https://github.com/gufo-org/gufo/commit/c0e0be589d287b6935c3f8304e0bc3e63a9f05d5))
* **serve:** accept more than 128 function tools ([#827](https://github.com/gufo-org/gufo/issues/827)) ([b2fdc6a](https://github.com/gufo-org/gufo/commit/b2fdc6ac8ae2b2bca2810b362d1292179207d87f))
* **server:** drain the request before the loading responder closes ([#795](https://github.com/gufo-org/gufo/issues/795)) ([c811b45](https://github.com/gufo-org/gufo/commit/c811b4512a91279d9c62c370850541198d8c357e))


### Performance

* **qwen-flash:** faster Flash-Next prefill with chunked DeltaNet and stream overlap ([#758](https://github.com/gufo-org/gufo/issues/758)) ([538e2fd](https://github.com/gufo-org/gufo/commit/538e2fd7801901da712908ef69fdad510416dd7a))

## [0.25.0](https://github.com/gufo-org/gufo/compare/v0.24.0...v0.25.0) (2026-10-26)


### Features

* **server:** bound Qwen resolution for image_url.detail low ([#774](https://github.com/gufo-org/gufo/issues/774)) ([d8138a0](https://github.com/gufo-org/gufo/commit/d8138a01becd4a1e14bea546d113075c8f087ed2))
* **serve:** truncate over-length embedding inputs on request ([#765](https://github.com/gufo-org/gufo/issues/765)) ([d25b550](https://github.com/gufo-org/gufo/commit/d25b550b28372ba203fea040221d6cd7c2962fec))


### Bug Fixes

* **gcc16:** force-include &lt;format&gt; before HIP headers ([#782](https://github.com/gufo-org/gufo/issues/782)) ([fe9498d](https://github.com/gufo-org/gufo/commit/fe9498d10113201ef0e03fe04425922ca4e15cf6))
* **qwen:** fill device-resident weights from the shard file, not the mapping ([#794](https://github.com/gufo-org/gufo/issues/794)) ([2765d65](https://github.com/gufo-org/gufo/commit/2765d65e192e6db8bd51ee4f24c403d989f1ba5f))
* **windows:** bundle the LLVM OpenMP runtime ([#802](https://github.com/gufo-org/gufo/issues/802)) ([5eedd09](https://github.com/gufo-org/gufo/commit/5eedd09903be374596e630f686bb63aa030f12c4))
* **windows:** preserve concurrent cached PLE reads ([#805](https://github.com/gufo-org/gufo/issues/805)) ([f465f15](https://github.com/gufo-org/gufo/commit/f465f15f324cfba5ea3213667f472ecd06fc3157))


### Performance

* **embedding:** batch concurrent requests on the device ([#778](https://github.com/gufo-org/gufo/issues/778)) ([43deb1e](https://github.com/gufo-org/gufo/commit/43deb1ec1d37cb670f62a9a52fbac64ec281d0ce))
* **qwen:** keep a stable cache boundary after system instructions ([#773](https://github.com/gufo-org/gufo/issues/773)) ([1b8ad79](https://github.com/gufo-org/gufo/commit/1b8ad798a4bc443393754b6676ae6654a624dd0a))
* **qwen:** keep a stable cache boundary after system instructions REVERT ([#815](https://github.com/gufo-org/gufo/issues/815)) ([2479613](https://github.com/gufo-org/gufo/commit/2479613924ced6aab9b1411d0ba84fd00a87b9c7))

## [0.24.0](https://github.com/gufo-org/gufo/compare/v0.23.0...v0.24.0) (2026-10-25)


### Features

* **embeddings:** support image inputs ([#759](https://github.com/gufo-org/gufo/issues/759)) ([f928af5](https://github.com/gufo-org/gufo/commit/f928af54118718e88233c2b1fe608581ae100777))
* **serve:** accept repeated --served-model-name for one text model ([#736](https://github.com/gufo-org/gufo/issues/736)) ([67d1f6a](https://github.com/gufo-org/gufo/commit/67d1f6ac9ee17bb3aada02c83943bd577faab710))


### Bug Fixes

* **serve:** accept neutral llama.cpp sampler fields ([#732](https://github.com/gufo-org/gufo/issues/732)) ([68bfe92](https://github.com/gufo-org/gufo/commit/68bfe921016b9d94fb02f5e5104e84956e921945))
* **serve:** stop counting a connection once its response is sent ([#750](https://github.com/gufo-org/gufo/issues/750)) ([9c01c2f](https://github.com/gufo-org/gufo/commit/9c01c2f9592a10c00a69b4bf5cd876267183c4c0))


### Performance

* **embedding:** run EmbeddingGemma 2 attention on matrix cores ([#770](https://github.com/gufo-org/gufo/issues/770)) ([194db88](https://github.com/gufo-org/gufo/commit/194db882a857ee10c246a6a85cc787948a0028cf))


### Documentation

* **embeddings:** note client settings for LangChain and paperless-ngx ([#785](https://github.com/gufo-org/gufo/issues/785)) ([8c1eeb9](https://github.com/gufo-org/gufo/commit/8c1eeb98ca731af3c1a4d1b7a342e5f031d9a10c))

## [0.23.0](https://github.com/gufo-org/gufo/compare/v0.22.0...v0.23.0) (2026-10-24)


### Features

* **embedding:** serve EmbeddingGemma 2 on /v1/embeddings ([#700](https://github.com/gufo-org/gufo/issues/700)) ([de365fe](https://github.com/gufo-org/gufo/commit/de365fe5050944479db85afb8434ea19b2480e2d))
* **models:** read model weights through the mapped_file leaf ([#738](https://github.com/gufo-org/gufo/issues/738)) ([de43b8a](https://github.com/gufo-org/gufo/commit/de43b8a047735fb296a5d4f1218f1f628cbff5ac))
* **platform:** map GGUF shards through the mapped_file leaf ([#734](https://github.com/gufo-org/gufo/issues/734)) ([5c8bb39](https://github.com/gufo-org/gufo/commit/5c8bb390a40ef7d4482a1112d7b1e3c903003215))


### Performance

* **embedding:** tune GEMMs per shape with hipBLASLt ([#751](https://github.com/gufo-org/gufo/issues/751)) ([6fab9a2](https://github.com/gufo-org/gufo/commit/6fab9a24611b9551f7fa6a0e89bbffe7dd4d678f))
* **qwen-flash:** reduce selector spills and improve sampled drafting ([#742](https://github.com/gufo-org/gufo/issues/742)) ([d4eaaad](https://github.com/gufo-org/gufo/commit/d4eaaad438a498bf9ba541afe3d655f70dd4196d))
* **qwen38_flash_next:** let a lone greedy MTP request use the small draft head ([#733](https://github.com/gufo-org/gufo/issues/733)) ([cc5f405](https://github.com/gufo-org/gufo/commit/cc5f405a7322a5503f19c7d677c49b4e2ebc8351))
* **qwen38_flash_next:** let greedy requests with penalties or constraints use the small draft head ([#739](https://github.com/gufo-org/gufo/issues/739)) ([41d9346](https://github.com/gufo-org/gufo/commit/41d93463f829fdbef2eb1bb5d21658e080d00489))


### Documentation

* **agents:** describe where Windows portability code lives ([#754](https://github.com/gufo-org/gufo/issues/754)) ([f66dff9](https://github.com/gufo-org/gufo/commit/f66dff9ee18d06998c959cd5a0d547eb6cfcb26a))

## [0.22.0](https://github.com/gufo-org/gufo/compare/v0.21.0...v0.22.0) (2026-10-23)


### Features

* **platform:** add the net leaf ([#711](https://github.com/gufo-org/gufo/issues/711)) ([7c81965](https://github.com/gufo-org/gufo/commit/7c8196527ad02ac4c585a32b1131fab7e70509d0))
* **platform:** add the publish and prefault leaves ([#729](https://github.com/gufo-org/gufo/issues/729)) ([ddc31dc](https://github.com/gufo-org/gufo/commit/ddc31dc7685101b1d2336328a293b72fab0bed70))
* **platform:** add the shutdown_signal leaf ([#713](https://github.com/gufo-org/gufo/issues/713)) ([79c2dcc](https://github.com/gufo-org/gufo/commit/79c2dcc56f00c69d4085e52bde6d290b74a99ccd))


### Bug Fixes

* **cache:** free RAM before writing oversized checkpoints to disk ([#677](https://github.com/gufo-org/gufo/issues/677)) ([8a79230](https://github.com/gufo-org/gufo/commit/8a79230617490ff374b38edc002a8e68d241cf68))
* **qwen38-flash-next:** give each HIP stream its own qfn_mmq scratch arena ([#707](https://github.com/gufo-org/gufo/issues/707)) ([68ff41a](https://github.com/gufo-org/gufo/commit/68ff41a86f1e76bfd61ca85e47722ae78c17f05e))
* **qwen38-flash-next:** sum BF16 indexer projections in K order for every token ([#714](https://github.com/gufo-org/gufo/issues/714)) ([6c8b2ff](https://github.com/gufo-org/gufo/commit/6c8b2ff4c7d6c7c2e00835f84e6d4b4cee1c7226))
* **serve:** accept standard image detail values as automatic detail ([#722](https://github.com/gufo-org/gufo/issues/722)) ([9fa3645](https://github.com/gufo-org/gufo/commit/9fa36451facdf2b231d52afec72670a0fe2543b5))


### Performance

* **qwen38_flash_next:** price unseeded sampled MTP drafts at the decoding occupancy ([#703](https://github.com/gufo-org/gufo/issues/703)) ([1167a94](https://github.com/gufo-org/gufo/commit/1167a94475ad888534a99c9fb72401636cd9f7e7))

## [0.21.0](https://github.com/gufo-org/gufo/compare/v0.20.0...v0.21.0) (2026-10-22)


### Features

* **platform:** add the os_info leaf ([#709](https://github.com/gufo-org/gufo/issues/709)) ([3aa068b](https://github.com/gufo-org/gufo/commit/3aa068b419e6272482298c1c6daccafb122764fa))
* **qwen-flash:** opt-in YaRN context extension ([#350](https://github.com/gufo-org/gufo/issues/350)) ([2947624](https://github.com/gufo-org/gufo/commit/2947624b9e65f52d4b4fdd96297f39e040a0ed24))


### Bug Fixes

* **bench:** stop the benchmark server when startup is interrupted ([#702](https://github.com/gufo-org/gufo/issues/702)) ([53ebb51](https://github.com/gufo-org/gufo/commit/53ebb51ed0c0b24dbe7c1e35dce6c97d82740bfe))


### Performance

* **qwen:** reduce Flash-Next sampled decoding overhead ([#699](https://github.com/gufo-org/gufo/issues/699)) ([e060aee](https://github.com/gufo-org/gufo/commit/e060aeed923730b74ea3f4116c3c39de55741370))

## [0.20.0](https://github.com/gufo-org/gufo/compare/v0.19.0...v0.20.0) (2026-10-21)


### Features

* **cache:** add Qwen 27B AR and DFlash2 cache continuation ([#540](https://github.com/gufo-org/gufo/issues/540)) ([da5d5a2](https://github.com/gufo-org/gufo/commit/da5d5a2b237c654bc0523e33fdee10465240da0c))


### Bug Fixes

* **rocm:** let DeepSeek V4 Flash load when weights exceed the device pool ([#609](https://github.com/gufo-org/gufo/issues/609)) ([a7ca5f0](https://github.com/gufo-org/gufo/commit/a7ca5f0fc143203219dc71e079683d16642c6f15))
* **serve:** answer Expect: 100-continue before reading the body ([#686](https://github.com/gufo-org/gufo/issues/686)) ([f020bd3](https://github.com/gufo-org/gufo/commit/f020bd3a037d58aa42138ca11fa895524e43cdd6))
* **serve:** report no content for whitespace between parallel tool calls ([#676](https://github.com/gufo-org/gufo/issues/676)) ([9a9717c](https://github.com/gufo-org/gufo/commit/9a9717c1dae67a2623ba862b775bd9ba24633e0a))


### Performance

* **cache:** avoid repeated resets and full checkpoint lookups ([#680](https://github.com/gufo-org/gufo/issues/680)) ([887c38a](https://github.com/gufo-org/gufo/commit/887c38a17896d7c01095dfd0cf4b990378442846))
* **qwen-flash:** prefetch n-gram rows across cache checkpoints ([#683](https://github.com/gufo-org/gufo/issues/683)) ([62c840e](https://github.com/gufo-org/gufo/commit/62c840ee71cf203f2d1d0078f010bb0fec49b759))
* **qwen38_flash_next:** take the vector-load small projection path for F16 and BF16 weights ([#681](https://github.com/gufo-org/gufo/issues/681)) ([ae9ec69](https://github.com/gufo-org/gufo/commit/ae9ec6918350a97f78eeb680ae4ebf8fc0e9ad86))

## [0.19.0](https://github.com/gufo-org/gufo/compare/v0.18.0...v0.19.0) (2026-10-20)


### Features

* **serve:** report model, build, context, sessions and vision in /props ([#669](https://github.com/gufo-org/gufo/issues/669)) ([4862410](https://github.com/gufo-org/gufo/commit/4862410edc6852305e3b0f1b226332591fc56948))


### Bug Fixes

* **ci:** refresh the release app token after waiting for release checks ([#665](https://github.com/gufo-org/gufo/issues/665)) ([270b533](https://github.com/gufo-org/gufo/commit/270b53338829d25ea05dab633fb924621d9168f9))
* **ds4:** stop the batched greedy DSpark frontier before an accepted EOS ([#668](https://github.com/gufo-org/gufo/issues/668)) ([1b0a5a8](https://github.com/gufo-org/gufo/commit/1b0a5a845f18ad67fde0920d44785c2ffa1bd7d5))
* **qwen-flash:** store d*sum(q) as the q8_1 block sum ([#667](https://github.com/gufo-org/gufo/issues/667)) ([86730bd](https://github.com/gufo-org/gufo/commit/86730bda292fc15d8fbbb37cc89e1268431f3b48))


### Performance

* **qwen-flash:** let sampled requests use the small MTP draft head on multi-session servers ([#655](https://github.com/gufo-org/gufo/issues/655)) ([b6a671c](https://github.com/gufo-org/gufo/commit/b6a671c813f6ff35d9a2a0d2a57f59dad870c1a4))
* **qwen27b:** run verification attention rows &gt; 1 as wave64 with shared per-head steps ([#660](https://github.com/gufo-org/gufo/issues/660)) ([d1830de](https://github.com/gufo-org/gufo/commit/d1830de7df21815ace54ecc76df738ed04e7d5c7))
* **qwen38_flash_next:** price greedy MTP drafts at the decoding occupancy ([#664](https://github.com/gufo-org/gufo/issues/664)) ([2caf2a8](https://github.com/gufo-org/gufo/commit/2caf2a82f5620d8de77661cb64e5af1bed044a89))


### Documentation

* note Claude Code is unsupported with Qwen ([#672](https://github.com/gufo-org/gufo/issues/672)) ([8775189](https://github.com/gufo-org/gufo/commit/877518953c153b2aac57f7b77fc904e8540b1fde))

## [0.18.0](https://github.com/gufo-org/gufo/compare/v0.17.1...v0.18.0) (2026-10-19)


### Features

* **serve:** honor the Messages thinking budget ([#524](https://github.com/gufo-org/gufo/issues/524)) ([295f26c](https://github.com/gufo-org/gufo/commit/295f26ce63e93b288a47b1bb54d8d823a93e8c0d))
* **serve:** prepare the structured-output vocabulary before serving ([#638](https://github.com/gufo-org/gufo/issues/638)) ([e773094](https://github.com/gufo-org/gufo/commit/e77309421b0013d44d62ec0824be63c057a970e5))


### Bug Fixes

* **cache:** keep disk-cache snapshots out of the page cache ([#477](https://github.com/gufo-org/gufo/issues/477)) ([bff0eec](https://github.com/gufo-org/gufo/commit/bff0eec6f1eaaa5847d00712787153a3de78a4a0))
* **ci:** keep the devlab report when later jobs start ([#659](https://github.com/gufo-org/gufo/issues/659)) ([fbfc712](https://github.com/gufo-org/gufo/commit/fbfc712586c8972b2209bd6c13c69c8146311b81))
* **qwen-flash:** pin square-accumulation order in all HcCombineMoeF16Kernel instantiations ([#624](https://github.com/gufo-org/gufo/issues/624)) ([43b829d](https://github.com/gufo-org/gufo/commit/43b829d4dee5574d66fbd499640e56f40cbf4baa))
* **qwen:** reuse historical image preprocessing ([#645](https://github.com/gufo-org/gufo/issues/645)) ([f948ddd](https://github.com/gufo-org/gufo/commit/f948ddd371bf2a3f7360b7069fc703badbbc07ed))
* **serve:** reclaimable page cache is available in cgroup space ([#637](https://github.com/gufo-org/gufo/issues/637)) ([9e1afaa](https://github.com/gufo-org/gufo/commit/9e1afaaa4da0f36e3638ac88bf12b054d2a1114a))
* **tools:** preserve optional arguments in native calls ([#643](https://github.com/gufo-org/gufo/issues/643)) ([a802cc7](https://github.com/gufo-org/gufo/commit/a802cc77c795e26388e45cacec94aafcd69d12b4))


### Performance

* **flash-next:** reduce prompt and decode stalls ([#653](https://github.com/gufo-org/gufo/issues/653)) ([3462aa9](https://github.com/gufo-org/gufo/commit/3462aa96d0c02da3a6a511e0be197e186bd9f36a))
* **qwen:** fork the recurrent state across two buffers instead of copying it ([#650](https://github.com/gufo-org/gufo/issues/650)) ([95ba1ea](https://github.com/gufo-org/gufo/commit/95ba1eae63f62fd8a4576f6313ffa6be05f1e83b))

## [0.17.1](https://github.com/gufo-org/gufo/compare/v0.17.0...v0.17.1) (2026-10-18)


### Bug Fixes

* **cache:** reject capacity retries before reading payloads ([#636](https://github.com/gufo-org/gufo/issues/636)) ([778061d](https://github.com/gufo-org/gufo/commit/778061d453ff4cf863c47059f8ea63142c7f5ca1))
* **inference:** reduce Flash-Next cache and cold-prompt stalls ([#633](https://github.com/gufo-org/gufo/issues/633)) ([1f97092](https://github.com/gufo-org/gufo/commit/1f97092333af10f29887b098d9cb8a041610004a))


### Performance

* **qwen-flash:** copy repeated context into MTP drafts ([#613](https://github.com/gufo-org/gufo/issues/613)) ([8497711](https://github.com/gufo-org/gufo/commit/8497711eb154ecff55ef4119a01ace214149e276))
* **qwen-flash:** cut prefill and decode attention cost at depth ([#626](https://github.com/gufo-org/gufo/issues/626)) ([5a1669a](https://github.com/gufo-org/gufo/commit/5a1669a6c15129917a4e91b77bd36ddaa3e7b0d8))

## [0.17.0](https://github.com/gufo-org/gufo/compare/v0.16.0...v0.17.0) (2026-10-17)


### Features

* **serve:** prepare the Qwen vision sidecar before serving ([#616](https://github.com/gufo-org/gufo/issues/616)) ([0604e9e](https://github.com/gufo-org/gufo/commit/0604e9ebc41388ab610ed0bed198e49ef96a6a82))


### Bug Fixes

* **cache:** bound publication waits by observed prefill cost ([#621](https://github.com/gufo-org/gufo/issues/621)) ([e8e508f](https://github.com/gufo-org/gufo/commit/e8e508f51826c86d567ed3b7ea6bf2b1eaeb1ab5))
* **cache:** let disk eviction wait for startup orphan reclamation ([#625](https://github.com/gufo-org/gufo/issues/625)) ([78248de](https://github.com/gufo-org/gufo/commit/78248de23cc279b1a5d4443cef816a6059bde189))
* **serve:** keep the decimal spelling of integer JSON numbers ([#614](https://github.com/gufo-org/gufo/issues/614)) ([22e3676](https://github.com/gufo-org/gufo/commit/22e36769f9b25a57963a9215003eae0f5f9c15d6))
* **serve:** preserve cache reuse when tool choice changes ([#623](https://github.com/gufo-org/gufo/issues/623)) ([23d970d](https://github.com/gufo-org/gufo/commit/23d970d0ca0ef694dafec64131269f9c24590940))


### Performance

* **qwen-flash:** compact sparse attention selections once per row ([#622](https://github.com/gufo-org/gufo/issues/622)) ([baf5a1b](https://github.com/gufo-org/gufo/commit/baf5a1bbab5b99a8278c4869122fd173b205671b))

## [0.16.0](https://github.com/gufo-org/gufo/compare/v0.15.1...v0.16.0) (2026-10-16)


### Features

* **serve:** keep /health answering while the model and disk tier load ([#610](https://github.com/gufo-org/gufo/issues/610)) ([f6ca085](https://github.com/gufo-org/gufo/commit/f6ca085a5091eed23541cde6fa1ff282cbd4c68b))


### Performance

* **cache:** reduce long-context checkpoint overhead ([#615](https://github.com/gufo-org/gufo/issues/615)) ([f8be547](https://github.com/gufo-org/gufo/commit/f8be5474228095dd0eec6cec14cbc6ba7f070f90))
* **qwen-flash:** score MTP drafts over request vocabulary ([#603](https://github.com/gufo-org/gufo/issues/603)) ([51a8b00](https://github.com/gufo-org/gufo/commit/51a8b00d9dc5360688fc8642df94dfe1387ec2ca))


### Code Refactoring

* **serve:** move tool-call dialect parsing next to its renderers ([#592](https://github.com/gufo-org/gufo/issues/592)) ([b6ba33d](https://github.com/gufo-org/gufo/commit/b6ba33d48c7a2749a2e0b98e891a22e27d17cbdb))

## [0.15.1](https://github.com/gufo-org/gufo/compare/v0.15.0...v0.15.1) (2026-10-15)


### Bug Fixes

* **cache:** avoid artifact hashing for RAM-only Flash-Next ([#602](https://github.com/gufo-org/gufo/issues/602)) ([43ad9a5](https://github.com/gufo-org/gufo/commit/43ad9a5a7133dabc820a66a825247331c5503bf4))
* **cache:** repair flash-next functional cache regressions ([#596](https://github.com/gufo-org/gufo/issues/596)) ([ec69aa3](https://github.com/gufo-org/gufo/commit/ec69aa328ea78f00090c42a78034cc012eae151e))

## [0.15.0](https://github.com/gufo-org/gufo/compare/v0.14.0...v0.15.0) (2026-10-13)


### Features

* **serve:** accept IPv6 listen addresses ([#585](https://github.com/gufo-org/gufo/issues/585)) ([a690704](https://github.com/gufo-org/gufo/commit/a690704b99ce7f8b962e1b6004c07c7af24e0ce3))


### Bug Fixes

* **cache:** pin Flash-Next cache pages without compacting host memory ([#589](https://github.com/gufo-org/gufo/issues/589)) ([10c40b0](https://github.com/gufo-org/gufo/commit/10c40b0d09b6a58f0932c1f73e08318647b75474))
* **serve:** accept response schemas without additionalProperties ([#582](https://github.com/gufo-org/gufo/issues/582)) ([c406e40](https://github.com/gufo-org/gufo/commit/c406e40e97fcee008e47e3447b71f82066def6a7))


### Performance

* **qwen-flash:** speed up wide prefill kernels ([#571](https://github.com/gufo-org/gufo/issues/571)) ([a33e989](https://github.com/gufo-org/gufo/commit/a33e989cf49e533e3cb591a9f0483c67c590ba50))

## [0.14.0](https://github.com/gufo-org/gufo/compare/v0.13.0...v0.14.0) (2026-10-13)


### Features

* **cache:** wire Flash-Next serving to the component cache ([#573](https://github.com/gufo-org/gufo/issues/573)) ([058d6e8](https://github.com/gufo-org/gufo/commit/058d6e80c21089b8e3af76b6ae3c7b31a01d541f))
* **rocm:** managed-alloc fallback ([#460](https://github.com/gufo-org/gufo/issues/460)) ([248d902](https://github.com/gufo-org/gufo/commit/248d902e206be118216d8a3627718824816b0ab2))


### Documentation

* update readme ([#574](https://github.com/gufo-org/gufo/issues/574)) ([8d4e1a2](https://github.com/gufo-org/gufo/commit/8d4e1a2b74c94752b9b16b1dda153cbf52638443))

## [0.13.0](https://github.com/gufo-org/gufo/compare/v0.12.0...v0.13.0) (2026-10-12)


### Features

* **serve:** exit as device_lost when generation stops making progress ([#541](https://github.com/gufo-org/gufo/issues/541)) ([2b4daed](https://github.com/gufo-org/gufo/commit/2b4daede679e4fd46cc77e5658606306ed5ed2f0))


### Bug Fixes

* **serve:** accept a boolean or null stream on compatibility routes ([#544](https://github.com/gufo-org/gufo/issues/544)) ([ccf3463](https://github.com/gufo-org/gufo/commit/ccf3463f028bc97e5082cb2c612cf40da9cf77c4))
* **serve:** honor cache_prompt on raw completion routes ([#557](https://github.com/gufo-org/gufo/issues/557)) ([956f3d6](https://github.com/gufo-org/gufo/commit/956f3d62386a80d327aea9610310fef105c31b95))


### Performance

* **qwen-flash:** use 128 n-gram readers as documented ([#551](https://github.com/gufo-org/gufo/issues/551)) ([f37fb01](https://github.com/gufo-org/gufo/commit/f37fb012281bbd58054b1082933153bbec303106))


### Documentation

* **cache:** warn that the automatic RAM budget ignores later co-resident servers ([#556](https://github.com/gufo-org/gufo/issues/556)) ([113d42f](https://github.com/gufo-org/gufo/commit/113d42fbfecd57b3b18126a22e62a04dd4a4b51d))
* **qwen-flash:** record rejected fork prefill kernels ([#565](https://github.com/gufo-org/gufo/issues/565)) ([1834991](https://github.com/gufo-org/gufo/commit/1834991317745b095ea42fc21370d594fabd519c))

## [0.12.0](https://github.com/gufo-org/gufo/compare/v0.11.0...v0.12.0) (2026-10-11)


### Features

* **cache:** add Flash-Next continuation adapter ([#536](https://github.com/gufo-org/gufo/issues/536)) ([95d7619](https://github.com/gufo-org/gufo/commit/95d76191e9d2cd434bc13defb971bf26e3c9e3f0))
* **serve:** accept image blocks in Messages user turns and tool results ([#510](https://github.com/gufo-org/gufo/issues/510)) ([6a1b136](https://github.com/gufo-org/gufo/commit/6a1b136aba5982e5a35c628824f2380280766d46))
* **serve:** implement /v1/messages/count_tokens ([#512](https://github.com/gufo-org/gufo/issues/512)) ([8ca0c4a](https://github.com/gufo-org/gufo/commit/8ca0c4a0b06310b522cb045a0ed820e635204845))


### Bug Fixes

* **json:** keep mixed string and number enum values reachable ([#535](https://github.com/gufo-org/gufo/issues/535)) ([d8efa54](https://github.com/gufo-org/gufo/commit/d8efa542cf5a991bf5fd293cba2602e8605529ac))
* **qwen:** keep Flash-Next snapshots within device headroom ([#549](https://github.com/gufo-org/gufo/issues/549)) ([eada056](https://github.com/gufo-org/gufo/commit/eada0564b000a8e630118d10dbdd5bfcd6dc13d7))
* **serve:** exclude cache reads from Messages input_tokens ([#530](https://github.com/gufo-org/gufo/issues/530)) ([2a3b09e](https://github.com/gufo-org/gufo/commit/2a3b09e187208c3895eee7391ca0a6a3179a2efc))
* **serve:** keep listening WebSocket clients connected past the idle timeout ([#527](https://github.com/gufo-org/gufo/issues/527)) ([15ecb0c](https://github.com/gufo-org/gufo/commit/15ecb0c2ce5d98e49423a2cab7eb148754488d44))
* **serve:** name max_completion_tokens in its Chat validation error ([#545](https://github.com/gufo-org/gufo/issues/545)) ([fc760f2](https://github.com/gufo-org/gufo/commit/fc760f2075cf6b812089794b69feaa66597cd8af))
* **serve:** refuse images before reading when model is text-only ([#550](https://github.com/gufo-org/gufo/issues/550)) ([3323e7c](https://github.com/gufo-org/gufo/commit/3323e7c789e7cdf56466602e032e24e8c01df0a8))
* **serve:** reject HTTP header names that are not tokens ([#533](https://github.com/gufo-org/gufo/issues/533)) ([da827bd](https://github.com/gufo-org/gufo/commit/da827bd244fe277913bd9f98801b0117e02748ac))
* **serve:** report non-string models and documented reasoning efforts in Chat errors ([#546](https://github.com/gufo-org/gufo/issues/546)) ([8fa2369](https://github.com/gufo-org/gufo/commit/8fa2369f3de015a2281f86428b4b1eac30078c50))
* **serve:** stream native tool-call arguments incrementally ([#534](https://github.com/gufo-org/gufo/issues/534)) ([0377339](https://github.com/gufo-org/gufo/commit/037733911b8526b45ddcdf35df96508eea4fe25b))


### Documentation

* **cache:** note the final user turn an unchanged retry prefills ([#552](https://github.com/gufo-org/gufo/issues/552)) ([d03c8fc](https://github.com/gufo-org/gufo/commit/d03c8fcc8309e949357f9bba8d6a5fc1a1eebd3f))
* **server:** allow top_p zero and scope cache_prompt to its endpoints ([#548](https://github.com/gufo-org/gufo/issues/548)) ([d0f7c3a](https://github.com/gufo-org/gufo/commit/d0f7c3a023a11af81161264eeb24e9a97aa7498a))

## [0.11.0](https://github.com/gufo-org/gufo/compare/v0.10.0...v0.11.0) (2026-10-10)


### Features

* **cache:** add committed HIP backing and transfer pools ([#504](https://github.com/gufo-org/gufo/issues/504)) ([e6c850d](https://github.com/gufo-org/gufo/commit/e6c850d3df61578bf878db2ad1fc96266d8bc07d))
* **cache:** define disk manifests and metadata startup index ([#507](https://github.com/gufo-org/gufo/issues/507)) ([9024101](https://github.com/gufo-org/gufo/commit/9024101b12a59ffe8e067dfad25250236f57d1b9))
* **cache:** preserve borrowed rows while slots are idle ([#505](https://github.com/gufo-org/gufo/issues/505)) ([525d9c4](https://github.com/gufo-org/gufo/commit/525d9c4dbd4b126ed092bad2c736382392a8a4a1))
* **cache:** publish checkpoints with crash-safe recovery ([#509](https://github.com/gufo-org/gufo/issues/509)) ([d65addf](https://github.com/gufo-org/gufo/commit/d65addfb0ea246726640f1d149c6960fca5adbb9))
* **cache:** select and evict resident and durable checkpoints ([#517](https://github.com/gufo-org/gufo/issues/517)) ([92aaed5](https://github.com/gufo-org/gufo/commit/92aaed5d30cd82e5730e43be3501775b77c26e5e))
* **cache:** stream checkpoints through bounded transfer pieces ([#515](https://github.com/gufo-org/gufo/issues/515)) ([081e8a0](https://github.com/gufo-org/gufo/commit/081e8a048afe6611517fcac86c6c2e759f45e021))


### Bug Fixes

* **cache:** keep a live frontier when a branch restores its borrowed checkpoint ([#476](https://github.com/gufo-org/gufo/issues/476)) ([7def5ad](https://github.com/gufo-org/gufo/commit/7def5adcb8b2e13262eeed8bfc98d81a040cd84f))
* **ci:** match GitHub anchors and relative links in the docs check ([#528](https://github.com/gufo-org/gufo/issues/528)) ([b869dd0](https://github.com/gufo-org/gufo/commit/b869dd056f6d068839858c96eb34c20d2479fcf7))
* **ci:** require exact dependency inventory rows ([#531](https://github.com/gufo-org/gufo/issues/531)) ([3f53952](https://github.com/gufo-org/gufo/commit/3f53952e9ee68e3a64828a752d7bbac322135a58))
* **gguf:** decode 8- and 16-bit integer metadata arrays ([#532](https://github.com/gufo-org/gufo/issues/532)) ([3fac1bb](https://github.com/gufo-org/gufo/commit/3fac1bb51c97ef3606bf0bc662bf778344414cb4))
* **qwen-image:** stage weight uploads through pinned buffers ([#499](https://github.com/gufo-org/gufo/issues/499)) ([eb91daa](https://github.com/gufo-org/gufo/commit/eb91daa2b8ae2b2e35c11dc26c1cb08becb972cf))
* **serve:** log the cause of generic generation failures ([#520](https://github.com/gufo-org/gufo/issues/520)) ([b0af357](https://github.com/gufo-org/gufo/commit/b0af357b34a7b34055a155eb77168a4b10d6b0b2))
* **serve:** preserve images in tool results ([#506](https://github.com/gufo-org/gufo/issues/506)) ([5f0b194](https://github.com/gufo-org/gufo/commit/5f0b19403b1b9cecb018db2c39b9272daf6c0ab2))


### Performance

* **qwen-flash:** faster decode kernels ([#518](https://github.com/gufo-org/gufo/issues/518)) ([7e4621c](https://github.com/gufo-org/gufo/commit/7e4621c37079ab1bc62c1fd07ca03c37b85831cc))


### Documentation

* **cache:** mark implemented cards done in the card index ([#526](https://github.com/gufo-org/gufo/issues/526)) ([a41e88d](https://github.com/gufo-org/gufo/commit/a41e88da229441f31b49cef5ea1cbfc5f2704dc3))


### Code Refactoring

* **cache:** add coherent prefix index and lookup ([#500](https://github.com/gufo-org/gufo/issues/500)) ([e17e2d1](https://github.com/gufo-org/gufo/commit/e17e2d1dd1d05c0be14f0e9cc309a82f510de68d))
* **cache:** add common adapter contracts and fake adapter ([#493](https://github.com/gufo-org/gufo/issues/493)) ([c875a5b](https://github.com/gufo-org/gufo/commit/c875a5bd37eb390b1e08383459882085ce193a3b))
* **cache:** add resource ledger and transactional reservations ([#496](https://github.com/gufo-org/gufo/issues/496)) ([c8d3ab5](https://github.com/gufo-org/gufo/commit/c8d3ab550d20df3e5b3d244318e8c4757625dd5a))
* **cache:** add shared chunks and checkpoint provenance ([#498](https://github.com/gufo-org/gufo/issues/498)) ([087c192](https://github.com/gufo-org/gufo/commit/087c192d9f74b8557646699d6fc55bc23b37f25e))
* **cache:** add slot leases and transactional mutation guards ([#501](https://github.com/gufo-org/gufo/issues/501)) ([7035ebb](https://github.com/gufo-org/gufo/commit/7035ebbf70489bdc469dc1c701fea5295757297e))
* **cache:** port retention policy and replayable events ([#503](https://github.com/gufo-org/gufo/issues/503)) ([51ceefc](https://github.com/gufo-org/gufo/commit/51ceefc1989cb8689008628f64c1d3b988df7d5c))

## [0.10.0](https://github.com/gufo-org/gufo/compare/v0.9.1...v0.10.0) (2026-10-09)


### Features

* **serve:** support tools and streaming on /v1/messages ([#469](https://github.com/gufo-org/gufo/issues/469)) ([50900eb](https://github.com/gufo-org/gufo/commit/50900eb717925cc8e85ed952e1a75e522958a7f6))


### Performance

* **ds4:** keep the 8-row IQ2 gate/up tiles out of scratch ([#482](https://github.com/gufo-org/gufo/issues/482)) ([e9b0f0b](https://github.com/gufo-org/gufo/commit/e9b0f0b34b41b1968dcf6eb2f215cbfd53ae4ebe))
* **qwen-flash:** accelerate prefill and MTP catch-up ([#485](https://github.com/gufo-org/gufo/issues/485)) ([fd747a5](https://github.com/gufo-org/gufo/commit/fd747a51951ccd09eda20de5c34313670dc9b9d3))
* **qwen-image:** unroll the fused attention value halves ([#481](https://github.com/gufo-org/gufo/issues/481)) ([b2438a4](https://github.com/gufo-org/gufo/commit/b2438a4a12717cd0970b46bb293875eaf31d9839))


### Documentation

* **cache:** add cache redesign implementation cards ([#489](https://github.com/gufo-org/gufo/issues/489)) ([d221a01](https://github.com/gufo-org/gufo/commit/d221a01c74052737a04148ef86a47e1db3e270b7))
* **cache:** propose continuation cache redesign RFC ([#488](https://github.com/gufo-org/gufo/issues/488)) ([b3facce](https://github.com/gufo-org/gufo/commit/b3facce1180e4bb44ac25c8f8a0fee348ae36da9))

## [0.9.1](https://github.com/gufo-org/gufo/compare/v0.9.0...v0.9.1) (2026-10-08)


### Bug Fixes

* **cache:** drop the fixed 1 GiB cap on automatic disk staging ([#473](https://github.com/gufo-org/gufo/issues/473)) ([b39c530](https://github.com/gufo-org/gufo/commit/b39c530e70e87f4340e2230a155fd16d066d19f3))


### Performance

* **hip:** keep prefill GEMMs spill-free on clang 23 ([#459](https://github.com/gufo-org/gufo/issues/459)) ([f17e37b](https://github.com/gufo-org/gufo/commit/f17e37b8bb7df5fb83ea7ce6d4dc4ef6d6677253))
* **qwen-flash:** 4096-token prefill chunks with an overlapped n-gram gather ([#470](https://github.com/gufo-org/gufo/issues/470)) ([47b6391](https://github.com/gufo-org/gufo/commit/47b639159315fcdba17e6a144d67e273de9ead6e))


### Code Refactoring

* **qwen:** centralize control-token literals in one header ([#464](https://github.com/gufo-org/gufo/issues/464)) ([7701ba7](https://github.com/gufo-org/gufo/commit/7701ba769f454a580ffcbaa29538d65e7f33b38c))

## [0.9.0](https://github.com/gufo-org/gufo/compare/v0.8.1...v0.9.0) (2026-10-07)


### Features

* **server:** add opt-in --trace for text request content ([#458](https://github.com/gufo-org/gufo/issues/458)) ([ba97a2b](https://github.com/gufo-org/gufo/commit/ba97a2b33f3ab0ca3864b9b7b51c62dff199268f))


### Bug Fixes

* **cache:** exclude free CMA pages from the automatic RAM budget ([88d2139](https://github.com/gufo-org/gufo/commit/88d213943e4f97c292f1561ccae32bb42e2b35c3))
* **cache:** keep learned branch points under RAM pressure ([#466](https://github.com/gufo-org/gufo/issues/466)) ([7da04cd](https://github.com/gufo-org/gufo/commit/7da04cd37f70eb1c455fae7ceb2306f0cbbf4173))
* **serve:** default the per-client queue cap to --max-pending ([#467](https://github.com/gufo-org/gufo/issues/467)) ([04205d4](https://github.com/gufo-org/gufo/commit/04205d44611fdccca2be0ae70e685894fbd0d19a))
* **server:** hoist mid-conversation system messages to the leading block ([#449](https://github.com/gufo-org/gufo/issues/449)) ([05688f9](https://github.com/gufo-org/gufo/commit/05688f94aec4ecae21ea9be0d9eb5c6516e18829))


### Performance

* **qwen-flash:** reduce prefill work at long context ([#463](https://github.com/gufo-org/gufo/issues/463)) ([33d1b20](https://github.com/gufo-org/gufo/commit/33d1b208a72e9664fdc1267ae1c0d465cfb9b8f9))
* **qwen:** avoid flash-next prompt checkpoint copies ([#445](https://github.com/gufo-org/gufo/issues/445)) ([82711d8](https://github.com/gufo-org/gufo/commit/82711d8c8ceb8bda9024914b6e7ac8495ba41742))

## [0.8.1](https://github.com/gufo-org/gufo/compare/v0.8.0...v0.8.1) (2026-10-06)


### Bug Fixes

* **server:** keep tool calls in native model syntax ([#441](https://github.com/gufo-org/gufo/issues/441)) ([21d6e64](https://github.com/gufo-org/gufo/commit/21d6e64f137f6bcbc5a8bf63f900cab648188df7))
* **server:** remove leading answer blank lines after reasoning ([#446](https://github.com/gufo-org/gufo/issues/446)) ([4ec92f2](https://github.com/gufo-org/gufo/commit/4ec92f2d48bf594503f06917a5d96e9da2978aa7))
* **vision:** accept image histories within model context ([#447](https://github.com/gufo-org/gufo/issues/447)) ([167bad6](https://github.com/gufo-org/gufo/commit/167bad69e8ac45f0fdf4bb376959a10caca2844c))

## [0.8.0](https://github.com/gufo-org/gufo/compare/v0.7.1...v0.8.0) (2026-10-05)


### Features

* OpenAI Responses compatibility ([#434](https://github.com/gufo-org/gufo/issues/434)) ([d921a4b](https://github.com/gufo-org/gufo/commit/d921a4bd956424241e3e050cf981023b5b81e475))

## [0.7.1](https://github.com/gufo-org/gufo/compare/v0.7.0...v0.7.1) (2026-10-05)


### Bug Fixes

* **cache:** keep the stable checkpoint before replaced trailing user context ([#407](https://github.com/gufo-org/gufo/issues/407)) ([3d73237](https://github.com/gufo-org/gufo/commit/3d732377e5ac257fa3f1a59f57a17163e65763b5))
* **serve:** accept the reasoning fields Claude Code sends to /v1/messages ([#405](https://github.com/gufo-org/gufo/issues/405)) ([56383be](https://github.com/gufo-org/gufo/commit/56383be0718ea0ce203fc42a55581304f0bbc253))
* **serve:** preserve active disk-cache writes during startup ([#392](https://github.com/gufo-org/gufo/issues/392)) ([207bb4e](https://github.com/gufo-org/gufo/commit/207bb4e0bf6cd0c666674794ec1f0dcf0eb49cb9))
* **serve:** reclaim output capacity from abandoned streams ([#394](https://github.com/gufo-org/gufo/issues/394)) ([d85fb0f](https://github.com/gufo-org/gufo/commit/d85fb0fcd3fb906ea845f6e1404222d686b74e07))
* **server:** end DeepSeek tool output after the call block ([#397](https://github.com/gufo-org/gufo/issues/397)) ([0df6ba3](https://github.com/gufo-org/gufo/commit/0df6ba3e1b5eade79782aacac559a02ea5468c2b))
* **server:** keep DeepSeek client markup as content, as llama.cpp does ([#420](https://github.com/gufo-org/gufo/issues/420)) ([a72fc1e](https://github.com/gufo-org/gufo/commit/a72fc1e58c8d4784e7b824b4aad93a76b5a197b1))
* **server:** keep tool-call framing out of assistant content ([#400](https://github.com/gufo-org/gufo/issues/400)) ([d910b92](https://github.com/gufo-org/gufo/commit/d910b92f9d722ee4a0ed8770c16749dea472afe2))
* **server:** preserve literal reasoning tags when thinking is disabled ([#391](https://github.com/gufo-org/gufo/issues/391)) ([6c0d493](https://github.com/gufo-org/gufo/commit/6c0d493eb3cbcbc8571648260d952a3198fab784))


### Performance

* **qwen-flash:** faster prefill projections, attention and indexer ([#421](https://github.com/gufo-org/gufo/issues/421)) ([653a318](https://github.com/gufo-org/gufo/commit/653a31830447be5068a448a0284e43669d52f436))
* **sampling:** skip vocabulary blocks that cannot change the selected tokens ([#415](https://github.com/gufo-org/gufo/issues/415)) ([b945d0a](https://github.com/gufo-org/gufo/commit/b945d0afdb26e4b790b8cb260762105e167ee1a3))


### Code Refactoring

* **serve:** keep Messages reasoning parsers together ([#428](https://github.com/gufo-org/gufo/issues/428)) ([c3f4a9c](https://github.com/gufo-org/gufo/commit/c3f4a9c26031b04f34b84a96f4d8cfc8f4337ad2))

## [0.7.0](https://github.com/gufo-org/gufo/compare/v0.6.0...v0.7.0) (2026-10-04)


### Features

* **serve:** learn shared-prefix boundaries in the RAM cache ([#386](https://github.com/gufo-org/gufo/issues/386)) ([2ba3be2](https://github.com/gufo-org/gufo/commit/2ba3be24039186e00d2cecdb969f99ad695e1161))
* **serve:** let an explicit RAM cache limit exceed the automatic budget ([#384](https://github.com/gufo-org/gufo/issues/384)) ([53c5906](https://github.com/gufo-org/gufo/commit/53c590649295edf63abcc06117231cdc890b69c7))
* **serve:** report live sessions and llama.cpp-compatible metrics ([#389](https://github.com/gufo-org/gufo/issues/389)) ([1b4e682](https://github.com/gufo-org/gufo/commit/1b4e6825f2cf6fa2203af3b4b3596bf25e4bfa4e))
* **server:** export speculative verification round metrics ([#403](https://github.com/gufo-org/gufo/issues/403)) ([8bdde80](https://github.com/gufo-org/gufo/commit/8bdde807e57fadfe57f4a1005707559ae6afc82f))


### Bug Fixes

* **server:** detect idle GPU loss and defer streaming success ([#406](https://github.com/gufo-org/gufo/issues/406)) ([6a9ea9f](https://github.com/gufo-org/gufo/commit/6a9ea9f263de4598a4c49954f10c5d285bcf7635))
* **server:** parse tool output using the admitted request format ([#393](https://github.com/gufo-org/gufo/issues/393)) ([c33e050](https://github.com/gufo-org/gufo/commit/c33e050eced6389852617994fe7349367df4c900))
* **server:** reuse replayed tool turns with union and typed arguments ([#404](https://github.com/gufo-org/gufo/issues/404)) ([ea06418](https://github.com/gufo-org/gufo/commit/ea064189976242f33f54bac92be6e0cdbd33fc48))

## [0.6.0](https://github.com/gufo-org/gufo/compare/v0.5.0...v0.6.0) (2026-10-03)


### Features

* **serve:** share in-flight prefixes between concurrent requests ([#382](https://github.com/gufo-org/gufo/issues/382)) ([c1eba3d](https://github.com/gufo-org/gufo/commit/c1eba3de7ffc1f71c9ad6e395138f9bf89ddcc7b))


### Bug Fixes

* **serve:** exit and report device_lost when the GPU context is lost ([#390](https://github.com/gufo-org/gufo/issues/390)) ([ee2bff3](https://github.com/gufo-org/gufo/commit/ee2bff34d8cbb95a29f8abe85e046dd49382b5c9))
* **server:** improve error messaging on streaming generation failure ([#385](https://github.com/gufo-org/gufo/issues/385)) ([bf60539](https://github.com/gufo-org/gufo/commit/bf605399477b694c19adb6313952ecbf0986d8be))
* **server:** preserve JSON string ownership during tool recovery ([#396](https://github.com/gufo-org/gufo/issues/396)) ([2c6a106](https://github.com/gufo-org/gufo/commit/2c6a1064f39a4d3ea0b8d92efea0beedf18150f1))
* **serve:** separate Messages thinking blocks and accept the thinking field ([#380](https://github.com/gufo-org/gufo/issues/380)) ([b27f1ec](https://github.com/gufo-org/gufo/commit/b27f1ec0189e5410028029f249915dfa8813b749))

## [0.5.0](https://github.com/gufo-org/gufo/compare/v0.4.0...v0.5.0) (2026-10-02)


### Features

* **server:** accept WebP and other spellings of image data URLs ([#352](https://github.com/gufo-org/gufo/issues/352)) ([d707143](https://github.com/gufo-org/gufo/commit/d707143223c52b91da3f0fb231ba85ac3eab247c))


### Bug Fixes

* **cache:** keep cache reuse advancing as conversations grow ([#358](https://github.com/gufo-org/gufo/issues/358)) ([9afdd48](https://github.com/gufo-org/gufo/commit/9afdd4802fbe4f4afeb5607a8cc4da905f8e4d70))
* **cache:** keep cached conversations independent of execution sessions ([#369](https://github.com/gufo-org/gufo/issues/369)) ([d7cf7ee](https://github.com/gufo-org/gufo/commit/d7cf7ee4b8e3a506ee1ec9c301e8a3efd10c6c94))
* **cache:** retain prefixes across conversation history edits ([#362](https://github.com/gufo-org/gufo/issues/362)) ([68e8475](https://github.com/gufo-org/gufo/commit/68e8475dbdf9dcddbe0a3ea645646b453b0bb89c))
* **qwen-image:** prevent source-noise reuse in image edits ([#377](https://github.com/gufo-org/gufo/issues/377)) ([1071b36](https://github.com/gufo-org/gufo/commit/1071b361eb69e561125543382ebbf3f212c2cc5a))
* **server:** advertise loaded model input modalities ([#367](https://github.com/gufo-org/gufo/issues/367)) ([5451525](https://github.com/gufo-org/gufo/commit/54515255300de99a8cbbae192d25b42959b5c973))
* **server:** keep literal tool markers inside constrained reasoning ([#361](https://github.com/gufo-org/gufo/issues/361)) ([2ab0c4b](https://github.com/gufo-org/gufo/commit/2ab0c4b70ffec6be8c306a6ed299acef76c903e7))
* **server:** preserve native tool schemas and historical calls ([#373](https://github.com/gufo-org/gufo/issues/373)) ([594a623](https://github.com/gufo-org/gufo/commit/594a623913b4109e4499885e9f73ed4d4ad3698e))


### Performance

* **serve:** skip checkpoints that barely advance a prefix ([#348](https://github.com/gufo-org/gufo/issues/348)) ([93af45d](https://github.com/gufo-org/gufo/commit/93af45d48a712d2c14105ef5a9347942e2260f14))

## [0.4.0](https://github.com/gufo-org/gufo/compare/v0.3.0...v0.4.0) (2026-10-01)


### Features

* **serve:** expose live token and request metrics ([#351](https://github.com/gufo-org/gufo/issues/351)) ([03d7c72](https://github.com/gufo-org/gufo/commit/03d7c727c48c62960549ef5f27cd2ea9897c873e))
* **serve:** report cache eviction and retained snapshot capacity ([#353](https://github.com/gufo-org/gufo/issues/353)) ([bda078c](https://github.com/gufo-org/gufo/commit/bda078c3c3b087bd4bf5a9b09f4fd38653eb2e94))
* **server:** make log verbosity configurable with --log-level ([#319](https://github.com/gufo-org/gufo/issues/319)) ([6a32726](https://github.com/gufo-org/gufo/commit/6a32726068f21f94db0761edba1da00eefe99c4b))
* **server:** support llama-server return_progress on streaming completions ([#344](https://github.com/gufo-org/gufo/issues/344)) ([741722b](https://github.com/gufo-org/gufo/commit/741722b04eb474b3d75c7e2c0a4d727ae21f6577))


### Bug Fixes

* **qwen-flash:** preserve seeded MTP replay across cache reuse ([#330](https://github.com/gufo-org/gufo/issues/330)) ([a917b79](https://github.com/gufo-org/gufo/commit/a917b790df8d5fd98205abddd3b7c1afd0ca9458))
* **serve:** preserve native tool calls during constrained decoding ([#324](https://github.com/gufo-org/gufo/issues/324)) ([b26de0d](https://github.com/gufo-org/gufo/commit/b26de0d30caa363cc6694bddd094af9bd88ec62b))
* **server:** keep SSE streams alive during generation ([#334](https://github.com/gufo-org/gufo/issues/334)) ([c6e1069](https://github.com/gufo-org/gufo/commit/c6e10690c7532a99257b58319ca619a52351ddca))


### Performance

* **qwen-flash:** accelerate greedy penalties and fix sampling ranges ([#332](https://github.com/gufo-org/gufo/issues/332)) ([7e450e8](https://github.com/gufo-org/gufo/commit/7e450e8c0bc5458d056b34675e6d7f844d0ef23f))


### Documentation

* explain how the KV cache works in gufo ([#360](https://github.com/gufo-org/gufo/issues/360)) ([446cb14](https://github.com/gufo-org/gufo/commit/446cb141f8b312befdbfb58945c01db3897ba09a))

## [0.3.0](https://github.com/gufo-org/gufo/compare/v0.2.0...v0.3.0) (2026-09-30)


### Features

* **cli:** print startup banner on interactive commands ([#323](https://github.com/gufo-org/gufo/issues/323)) ([f783fed](https://github.com/gufo-org/gufo/commit/f783fedb9bea2ec7de941f6da4e02f4a4596b29e))


### Documentation

* update readme with link to gufo forks ([#327](https://github.com/gufo-org/gufo/issues/327)) ([8eedee6](https://github.com/gufo-org/gufo/commit/8eedee6fd904b8e6812f740f777fe84940f341c5))

## [0.2.0](https://github.com/gufo-org/gufo/compare/v0.1.1...v0.2.0) (2026-09-29)


### Features

* **sampling:** use official text-model defaults ([#282](https://github.com/gufo-org/gufo/issues/282)) ([eb91584](https://github.com/gufo-org/gufo/commit/eb915840ffb62a8ec4b5c1adb41b04b5c1c75892))


### Bug Fixes

* **serve:** bound hardware compute queues per server ([#317](https://github.com/gufo-org/gufo/issues/317)) ([9da89d6](https://github.com/gufo-org/gufo/commit/9da89d64b03c13f76085f6221074e927f9d91472))
* **server:** accept dotted and namespaced tool names ([#314](https://github.com/gufo-org/gufo/issues/314)) ([fee9d2a](https://github.com/gufo-org/gufo/commit/fee9d2a4c17ea2ff43d36672d9e693029bb810d4))

## [0.1.1](https://github.com/gufo-org/gufo/compare/v0.1.0...v0.1.1) (2026-09-28)


### Bug Fixes

* **server:** handle repeated tool-call parameters ([30392d5](https://github.com/gufo-org/gufo/commit/30392d5bbe96dc925f81e955d9e0285f4351ff34))

## [0.1.0] - 2026-09-28

Initial public development release for AMD Strix Halo (`gfx1151`).

### Features

- Native text inference and OpenAI-compatible serving for Qwen3.8 27B,
  Qwen3.8 Flash-Next and DeepSeek V4 Flash.
- Speech recognition with Qwen3-ASR and speech synthesis and voice cloning
  with Qwen3-TTS.
- Image generation with Qwen-Image-2.1 and experimental MiniMax H3
  video/audio generation.
- Continuous batching, request cancellation and conversation caching as
  first-class serving workloads.
- Reproducible Nix and CMake production builds specialized for Strix Halo.

### Performance

- Model-owned HIP kernels and speculative decoding paths for DFlash2, MTP and
  DSpark, with published matched quality and performance reports.

[0.1.0]: https://github.com/gufo-org/gufo/releases/tag/v0.1.0
