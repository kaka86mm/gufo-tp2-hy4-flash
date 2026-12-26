<p align="center">
  <img src="assets/hy4/hero-banner.svg" alt="gufo-tp2-hy4-flash — Hy4-Flash TP2+SP2 on Dual AMD Strix Halo" width="100%"/>
</p>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md"><strong>简体中文</strong></a>
</p>

<p align="center">
  <a href="https://github.com/kaka86mm/gufo-tp2-hy4-flash/releases/tag/v1.0.1"><img alt="Version" src="https://img.shields.io/badge/version-v1.0.1%20%C2%B7%20b102--step44--512k-10b981?style=flat-square&amp;labelColor=0f172a"/></a>
  <a href="https://github.com/kaka86mm/gufo-tp2-hy4-flash/releases"><img alt="Release" src="https://img.shields.io/github/v/release/kaka86mm/gufo-tp2-hy4-flash?style=flat-square&amp;label=release&amp;labelColor=0f172a&amp;color=10b981"/></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-MIT-38bdf8?style=flat-square&amp;labelColor=0f172a"/></a>
  <img alt="Hardware" src="https://img.shields.io/badge/hardware-2x%20Ryzen%20AI%20Max%2B%20395%20(256GB)-a78bfa?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="ROCm" src="https://img.shields.io/badge/ROCm-7.2.4%20%7C%20gfx1151-fbbf24?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Interconnect" src="https://img.shields.io/badge/interconnect-USB4%2FTB4%20RDMA-22d3ee?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Context" src="https://img.shields.io/badge/context-16%20%C3%97%20512K%20tokens-6366f1?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Verification" src="https://img.shields.io/badge/lcdb--v1.3%20PASS%20%7C%20bit--exact-34d399?style=flat-square&amp;labelColor=0f172a"/>
</p>

<p align="center">
  Production <b>TP2 + SP2 + XDNA2 NPU</b> heterogeneous inference port and full-stack <code>gfx1151</code> kernel suite for <b>Tencent Hy4.1-Flash + DFly2.1</b> (<code>156.8 GiB Q4_K_M</code>) across two <b>AMD Strix Halo</b> workstations over USB4/TB4 RDMA.<br/>
  Built on <a href="https://github.com/gufo-org/gufo">Gufo</a> (MIT) with a <code>16 × 512K</code> fused concurrency pool (<code>Hy4.1-Flash + DFly2.1</code>), 88-operator 50-TOPS XDNA2 NPU offload, 4-gear native reasoning (<code>no_think / low / high / max</code>), WMMA-accelerated 4K SigLIP vision with a <b>256 MiB cross-request image-embedding LRU</b>, <b>lockstep multi-image TP2 data-parallel ViT</b> plus a <b>single-image TP2 parallel high-res ViT on INT8 overlapped AllReduce</b>, a <b>zero-capture-blocking first-token preview</b> (<code>222–431 ms</code> on <code>50K</code> NVMe restore), 15-token PLD + cross-session suffix corpus + wide-tree <b>100% lossless speculative decoding</b> with <b>mixed-load speculative riders</b> beside in-flight prefills (<code>+14.9%</code> prefill / <code>+57%..+81%</code> 4-stream interactive decode), lossless FP16 <code>layout 7</code> checkpoints (<code>-60.3%</code> on <code>4K</code>) and <code>FusedAttentionHy4WmmaV5</code> vision attention (<code>-62.4%</code> vs <code>v0.4.0</code>), a <code>96</code>-row FP16 all-reduce verify cap (<code>+8.1%</code> on <code>conc 12</code>) with the <code>Bf16GemmWmmaHy4V2</code> register-prefetch ViT GEMM + 6 fused epilogues (<code>-25.7%</code> GEMM+EPI), opt-in <code>Q8_0</code> MLA KV (<code>HY4_KV_Q8=1</code>), and tiered L1 RAM (<code>64 KiB</code> blocks) + SDMA-restored L2 NVMe prefix caching — <b>v1.0.1 (<code>b102-step44-512k</code>)</b> ships <b>Hy4.1-Flash + DFly2.1</b> on a default <code>16 × 512K</code> lossless FP16 <code>layout 7</code> pool (<code>full_context_sessions=2</code>, <code>shared_state_bytes=13,771,530,640</code> / <code>12.83 GiB</code>, <code>VmSwap: 0 kB</code> on both nodes; <code>1M</code> remains opt-in via <code>HY4_CONTEXT=1048576</code>) with <code>lcdb-v1.3</code> PASS, <code>C1</code> <code>41.39 tok/s</code> Think OFF, <code>C8</code> <code>120.4 / 127.0 agg</code> (<code>SLO max_streams=8</code>), <code>C16</code> <code>167.6 agg</code>, <code>512K</code> warm <code>2.188 s / 99.8%</code>, <code>512K</code> depth decode <code>30.9 tok/s</code> (<code>12.4×</code>), <code>860</code> zero-spill kernels <code>PRIV=0</code>, and <code>KL vs b100 0.00025 nats</code>; it builds on <b>v1.0.0 (<code>b101-step44</code>)</b> <code>Hy4.1-Flash + DFly2.1</code>, <code>C=16</code> single-pass <code>batched-w16</code>, sub-8K <code>256</code>-tok in-pass grids (<code>11.0×</code> faster warm turns: <code>4.61 s -&gt; 0.42 s</code>), <code>256K/512K</code> warm cache at <code>100.0%</code> hit, and a thread-safe <code>Reset</code>/<code>Invalidate</code> fix; it also builds on <b>v0.9.0 (<code>b89-step35</code>)</b> zero-page-cache <code>O_DIRECT + io_uring</code> L2 NVMe restore (2.55× faster / -60.8%, 0.0 MiB page cache), post-image multimodal Tree + PLD decode (+79.5%), prefix-aware ViT slice yield beside active decoders (+23.7%), unsplit in-pass checkpoints (+17.1%), and 100% zero-spill active kernels.
</p>

---

## Why Dual Strix Halo + Why This Repo

- **`Hy4.1-Flash` + `DFly2.1` on `16 × 512K` Lossless FP16, `VmSwap: 0 kB`, `C8 SLO 8/8`, `512K` Warm `2.188 s / 99.8%` & `512K` Decode `30.9 tok/s` (`b102-step44-512k`, `v1.0.1`)**: The default pool is now **`16 × 512K` (`16 × 524,288`)** lossless FP16 `layout 7` (`full_context_sessions=2`, `shared_state_bytes=13,771,530,640` / `12.83 GiB`, freeing `~16.2 GiB/rank` vs `4×512K` and `-54.9%` vs `16×1M`'s `30.57 GB`, **`VmSwap: 0 kB` on both nodes**), with `1M` kept as an explicit opt-in via `HY4_CONTEXT=1048576` (and optional `HY4_KV_Q8=auto`). Verified `lcdb-v1.3` (`b102-step44-512k`, `--aligned --max-ctx 524288 --concurrency 1,4,8,16 --require-vision`, seed `20261221`, `0` fairness warnings): `C1` Think OFF **`41.39 tok/s`** med (`33.27–51.27`, E2E `40.74`, `TPOT 24.16 ms`, `TTFT 224.46 ms`, `ITL p50/p95/p99 0.03 / 69.30 / 75.71 ms`; `prose 34.63`, `code 43.75`, `json 50.12`, `chinese 38.47`), `C1` Think ON `41.17 tok/s` med (`TTFT 212.41 ms`, `ITL p99 75.35 ms`), Distinct Cold `C1 37.8`, `C4 84.1` (`TTFTp95 465 ms`), **`C8 120.4 agg · 130.7 ovl · 16.7 med · TTFTp95 765 ms` (`SLO max_streams=8`)**, `C16 154.6 agg · 169.6 ovl · 10.4 med · TTFTp95 1,636 ms`, Shared Prefix `C1 38.1`, `C4 87.2`, **`C8 127.0 agg · 138.6 ovl · 17.2 med · TTFTp95 691 ms`**, **`C16 167.6 agg · 179.6 ovl · 11.0 med · TTFTp95 1,064 ms`** (`99.27%` avg hit), `512K` cold prefill **`1,283.9 tok/s`** (`64K..512K` `1,283.9–1,412.1 tok/s`), `512K` warm cache **`2.188 s / 99.8%`** (`restore 507.4 ms`, `9.9×` vs `b101` `21.75 s`, `201×` vs `b100` `440.79 s`), `512K` depth decode **`30.9 tok/s`** (`12.4×` vs `b101` `2.5 tok/s`), `Agent` (`16K+5×3K`) avg hit `85.31%` / avg TTFT `2,990.8 ms`, `Hard-20` Think OFF **`20/20 (100%)`** / Think ON `17/20 (85%)`, `RULER 16K..256K` `75.0%` (`4/4` NIAH at every depth), `Structured` `100.0%` (all 4 regimes), `4K long_degen` `0` degenerate, `KL vs b100 = 0.00025 nats` (`First-tok 0.00000`, `Top-1 99.94%`, Lossless/Near-Exact), `Vision 6/6 (100%)` (`med_ttft 509.4 ms`). Step 44.1 adds `16 × 512K` default pool + `Step44StateCapEnabled()` (`16 GiB` L1-cache/Rank 1 headroom reservation in `StateCapacityBytes()`; keeps `full_context_sessions=2`, `VmSwap: 0 kB` on both nodes), extends `>=256K` solo tree isolation to `StepPrefillBesideDecode` (`512K` depth decode `2.5 -> 30.9 tok/s`, `12.4×`; live `338K + 4×short` mixed load kept `plan=serial-fallback`, `batch_width=1`, `70.7 tok/s`), caps `C=5..8` `verify_budget` at `T <= 32` (`ema >= 460` row-cap promotion restricted to `C <= 4`; Distinct Cold `C8` `102.3 -> 120.4 agg`, `16.7 med`, `TTFT p95 765 ms`, `SLO max_streams 4 -> 8`), and raises `Step44AutoKvQ8Enabled` default `min_ctx` `524288 -> 1048576` (`512K` stays lossless FP16 `layout 7`; opt-in `HY4_CONTEXT=1048576` still supports `HY4_KV_Q8=auto` -> `-q8kv`). Honest notes: `1M` context (`1048576`) is opt-in via `HY4_CONTEXT=1048576` (and optional `HY4_KV_Q8=auto`); `32K` cold prefill had one transient `702.9 tok/s` post-reboot sample (`64K..512K` ran `1,283.9–1,412.1 tok/s`); `Hard-20` Think ON stays `17/20` and `RULER agg_count` stays `False` (identical to `b100`/`b101`).
- **Zero-Page-Cache `O_DIRECT + io_uring` L2 NVMe Restore (`2.55×`, `0.0 MiB` page cache), Post-Image Multimodal Tree (`+79.5%`), In-Pass Checkpoints (`+17.1%`) & 100% Zero-Spill Kernels (`b85..b89-step35`, `v0.9.0`)**: `DirectIoRing` registers pinned `hipHostMallocCoherent` staging with `IORING_REGISTER_BUFFERS` (`READ_FIXED`/`WRITE_FIXED`), opens files via two-step `O_CREAT|O_EXCL` + `fcntl(F_SETFL, O_DIRECT)` `OpenAtDirect`, resyncs SQ/CQ errors, truncates `EINTR`-safely and falls back to buffered I/O on runtime `EINVAL`; Rank 0 aligns rows+LBAs at `lcm(576, 4096) = 36,864 B` (tail zero-pad + `ftruncate`, `100%` `.bin` compatibility, zero cache wipe, 16-thread `POSIX_FADV_WILLNEED` storm skipped, persistent `RestoreReaderPool`), while Rank 1 restores single-DMA `[64B Header | Payload]` `.tps` files with `O_DIRECT + io_uring` + `ftruncate` (`208,670` entries / `67.38 GB` in `1.85 s`, `discarded=0`) and upgrades from 1-thread `QD=1` to **`8 × 4 MiB` parallel `DirectIoRing` prefetch + 4-deep pipelined SDMA `CopyRowsIn`** (`noexcept` fallback + 1-stream livelock guard). Same-boot cold-flash ABBA (`--cache-ram-bytes off`, 12 slots flushed, `40,960` tok = `628.55 MiB`/rank, `0` pre-restore resident pages) cuts `cache_restore_ms` **`749.29 -> 293.48 ms`** (**`2.55×` faster / `-60.8%`**, `4.49` vs `1.76 GB/s` aggregate) and post-restore page cache **`1,250.11 -> 0.00 MiB`** (`0` pages, `0.0%` on both ranks) at `0`-bit greedy parity. Step 34's post-image 16-node Tree + image-masked PLD + `rope_delta` commit pooling (`PostImageTreeSafe`) lifts `MM_TREE` corpus-warm **`39.5 -> 70.9 tok/s`** (**`+79.5%`** / `1.79×`), `MM_CODE` `+6.4%` and 4-stream `MM_BATCH_C4` `+6.5%`; a prefix-aware `<= 64`-token ViT slice beside active decoders cuts `worst_itl` **`862.1 -> 771.2 ms`** (`-10.5%`) and lifts active text decode **`41.8 -> 51.7 tok/s`** (`+23.7%`); zero-spill `hy4_{gather,scatter}_rows_f32` + `hy4_stitch_tp2_vocab_f32` (`VGPR 9..20`, `PRIV=0`) add half-vocab `197.2 MB` GEMM for `M <= 4` and pinned subset D2H (`-83%`) for `M > 4`, auto-scale queue limits past 8 sessions (`36/36` & `48/48` bursts, `0` HTTP `503`) and lend L1 RAM symmetrically up to **`24.0 GiB/rank` (`+50%`)**. Step 32 unsplit in-pass checkpoints lift prefill **`+17.1%`** (`1,100.8 -> 1,288.6 tok/s`) at `~1.4K` and `+13.3%` at `~2.94K`; Steps 31–33 close the mid-`T` dispatch cliffs (`+4.0%` `conc 12` `T=84`), fused ViT `kQkvSplitBf16` (`-70.8 ms` live `2048²`), sampled/constrained mixed riders (`100%` eligibility), disk-to-RAM promotion (`7.7–11.8 ms`), L1 lending, and zero-spill indexer/router kernels. Five gates (`b89-step35`): bit-exact `6f6094b2c58153a6` (`55.9 tok/s`) and `bde5b43a5e7985b2` (`78.0 tok/s`, `ttft = 2.837 s`), `16K` cold prefill **`1,519.4–1,533.8 tok/s`** (`b87` peak `1,566.6`), `16K` prefix restore `b387779a789c37fb` `0`-bit diff at `31 ms` TTFT, **`48/49` harness PASS in `60.0 s`** (`19/19` multimodal), `8/8` unit suites PASS, `100%` active kernels `PRIV=0/VSP=0/SSP=0`, `VmLck = 721,932 kB` / `VmSwap = 0 kB` on both ranks and `0` server exceptions.
- **96-Row FP16 AR Verify Cap, `Bf16GemmWmmaHy4V2` ViT GEMM + Fused Epilogues & Physics-Tightened Sampled Top-4 Tree (`b83-step30`, `v0.8.0`)**: Raising the `kArAttnOut` / `kArLatent` FP16 all-reduce packet cap `64 -> 96` rows (matching `kMaxVerifyRows = 96` while keeping the `T = 97..255` FP32 prefill tails so `4K-256` stays bit-exact) lifts clean no-corpus same-boot ABBA `conc 12` (`12×0`, `256`-token code) **`253.6 -> 274.2 tok/s`** (**`+8.1%`**) and the live Gate 3 `conc 12` run to **`299.3 tok/s`** (`25.2 tok/s` per stream, `ttft_max = 0.64 s`). The ViT stack moves to `Bf16GemmWmmaHy4V2` (register K-prefetch + peeled last tile, `LDS = 20,480 B`, `VGPR = 156/180`, `PRIV = 0`) plus six fused epilogues (`kBiasGeluBf16`, `kBiasResidualF32`, `kInt8Group64` writing the `1,232`-byte TP2 INT8 packets directly, `kBiasErfGeluBf16`), cutting single-GPU `rocprofv3` `2048²` GEMM+EPI **`673.70 -> 500.66 ms`** (**`-25.7%`**) and total **`2,179.18 -> 1,995.21 ms`** (**`-8.4%`**) at `0`-bit diff, with live TP2 ABBA `2048²` **`-72.7 ms`** (`4,215.7 -> 4,143.0 ms`) and `3072²` **`-89.4 ms`** (`11,563.8 -> 11,474.4 ms`; Gate 1 cold `3072²` **`11,309.8 ms`** / `831.2 tok/s`, down from `v0.7.0`'s `11,778.0 ms`). A zero-spill `hy4_head_top4` head then feeds a compact `TIGHT_1.0` sampled tree (`max_nodes = 5`, `k = 3`, `root_gap = 1.0`, `branch_gap = 1.2`, `min_accept = 0.32`, used strictly for `uses_random_sampling() && !constraint`) for `temp = 0.7` **`31.82 -> 32.35 tok/s`** (`+1.7%`) and `temp = 0.9` **`30.94 -> 31.24 tok/s`** (`+1.0%`), since each extra verify row costs `+1.22 GB` of `512`-expert MoE reads (`+5.5 ms`) and tight pruning beats wide `N = 16` trees. Five gates: canonical `4K-64` `6f6094b2c58153a6` and `4K-256` `bde5b43a5e7985b2` (`76.4 tok/s`, `ttft = 2.823 s`) bit-exact, **`48/49` harness PASS in `55.5 s`**, `16K` cold prefill **`1,534.3 tok/s`**, `conc 12` **`299.3 tok/s`**, `19/19` new kernels `PRIV=0`, both Honesty-Gate rollbacks (`HY4_DFLY_Q4K=1`, `HY4_STEP30_NPU_ARENA2=1`) shipped default **OFF**.
- **Mixed-Load Speculative Riders, Lossless `layout 7` Checkpoint Trim & ViT Attention V5 (`b82-step29`, `v0.7.0`)**: Packing `TextMixedDecode::max_tokens` into `TpInstruction::BatchMember::token` lets every active decoder ride an in-flight prefill pass with its own token budget — PLD + DFly2 draft `1 + k_i` rows per rider inside the `96`-row verify budget (live cap `/tmp/hy4-mixed-rider-k`, default `5`), `BesideDecodersSlice` widened `512 -> 768`, and `prefer_decode_rounds` adapting to the mixed-pass cost (`step_ms >= 350 ms ? 2 : 1`) — so same-boot ABBA (`mixed-bench.py parallel 4 1024 16384`) lifts concurrent prefill **`684–697 -> 782–805 tok/s`** (**`+14.9%`**) **and** 4-stream interactive decode **`18.7–25.3 -> 38.5–41.0 tok/s`** (**`+57%..+81%`**, `9.6–10.2 tok/s` per stream) with `16–24` verified rider tokens per `~750 ms` pass, instead of trading one direction against the other. Checkpoints move to lossless FP16 `layout 7`: SWA window components trimmed `4,607 -> 512` rows while full-attention MLA rows stay `100%` lossless FP16 (`1,152 B/row`, `-swatrim` `state_abi` parity suffix), shrinking `4K` checkpoints **`221.7 -> 88.0 MB`** (**`-60.3%`**), `8K` `-47.5%`, `16K` `-30.6%` and `48K` `-14.6%`, with the persistence yield widened `2 s -> 15 s` so fsync stays out of cold prefill (`51.9K` cold prefill **`1,472.3 -> 1,512.6 tok/s`**). Vision ships `FusedAttentionHy4WmmaV5` (8-VGPR global K/V prefetch + `seg`-major `sVt` staging for the 9-way LDS bank conflicts, `VGPR=234, SGPR=17, LDS=38,144 B, PRIV=0, VSP=0, SSP=0`, `0`-bit diff vs V4): `2048×2048` cold TTFT **`4,205.0 -> 4,074.3 ms`** (`-3.11%`, **`-62.4%`** vs `v0.4.0`) and `3072×3072` **`12,295.8 -> 11,778.0 ms`** (`-4.21%`). Five gates: `4/4` canonical greedy hashes bit-exact, **`48/49` harness PASS in `68.8 s`**, `48K` cold prefill **`1,515.7 tok/s`**, `1×48K code` **`50.8 tok/s`** (all-time high), `READY 65–70 s` cold boot, settled idle `13.08 W` / `16.02 W`.
- **Batch-Mode SP2, 4K Multi-Prefill Coalescing, Parallel Async RAM Restore & Elastic Single-Chunk 2048² Vision (`b80`–`b81-step28`, `v0.6.4`–`v0.6.5`)**: Extends `use_sp2_pipe` (`T >= 256` RDMA/compute overlap) into `batch_mode` (`PrefillBatchMulti` and `PrefillBesideDecode`) with tight per-`state_runs` `EnsureIndexerScores` sizing (preventing up to `2.1 GiB` VRAM bloat on mixed `512K` + short cold bursts) and widens pure-burst `StepPrefillBatch` to `2,048` tok/req / `4,096` total rows; auto-enables `AcquireDeferred` + `PollRestoring` parallel SDMA RAM restore on idle bursts while fixing missing `CreateComponentCacheResourcesForSessions` forwarding in `TpMirroredRunner`/`TpExecutor` (`event_leases` `64 -> 217` on both ranks, eliminating pool exhaustion under 12-way warm bursts) and fixing Step 27's `hy4_indexer.hip.cpp` `n_tokens > 64` guard for `T=65..96` (`65/65` kernels `PRIV=0/VSP=0/SSP=0`); ships lossless `Z_BEST_SPEED` DEFLATE vision wire Format V2 (`35.8×–36.0×` smaller payloads + `48 KiB` incompressible fast probe) + `<= 4,607`-token elastic single-chunk prefill (keeping `ChunkTokens()==4096`, lowered `HY4_CHUNK_TOKENS` bounds, and L2 cache bit-identical), zero-spill `routed_f16_64` / scratch-free `routed_f16_wide` MoE kernels (`PRIV=0/VSP=0/SSP=0`, `1.23×–1.81×` microbench speedup), native zero-spill `F16` `output.weight` / `draft_head` support (`hy4_f16_to_q8_0` + `F16Stage` WMMA in `hy4_head_argmax`/`hy4_head_top2` + `HeadTop2Supports` safe fallback guard) plus `Q5_K`/`Q6_K`/`Q8_0` routed MoE MMQ fallback (unlocking community `F16`-head `Q4_K_M`/`Q4_K_S`/`Q5_K_M` GGUFs), and hardened paired-rail `RDMA_DEV=auto` selection, while honestly defaulting `C=2..6` batched mini-tree **OFF** (opt-in `HY4_STEP28_BATCH_TREE=1`, `path_nodes[16]` sync-hardened in `b81`, `-0.9%..-3.9%` net due to serial per-session tree launches). Same-boot ABBA (`HY4_SESSIONS=12`, 100% lossless, `4/4` text + `2048²` vision exact parity, **`49/49` harness PASS in `61.8–65.5 s`**): **32K Warm Agent `C=12`** TTFT P50/P95 **`1,724 -> 1,373 ms`** (**`-20.4%`**), **1K Cold Burst `C=12`** TTFT P95 **`11,307 -> 8,244 ms`** (**`-27.1%`**, AggOut **`+14.2%`**), **Mixed `4× Interactive + 1× 16K`** 16K TTFT **`20,794 -> 18,835 ms`** (**`-9.4%`**) & ITL P95 **`683 -> 619 ms`** (**`-9.4%`**), **Cold `2048²` Vision** **`4,382 -> 4,257 ms`** (`-125 ms`), **`16K`/`48K` cold prefill `1,495 / 1,479 tok/s`**, and settled idle **`13.01 W` / `15.09 W`**.
- **Concurrent TTFT (`-58.5% .. -75.7%`), Multi-Prefill Coalescing & 96-Row Adaptive Speculative Verify (`b79-step27-conc-ttft`, `v0.6.3`)**: Coalesces up to `12` waiting prompts (`<= 1,024` tok/req, `<= 2,048` rows/pass) into a single TP2 `kPrefillBatch` pass (`Hy4Engine::PrefillBatchMulti`, protocol `kVersion=25`), publishes token #1 immediately upon prefill completion (`PublishImmediateFirstTokenPreview`), finishes final prompt tokens inside `PrefillBesideDecode` (`mixed_prefill_final_token`), widens batched speculative verification from `64 -> 96` rows (`head_argmax_*` `PRIV=0/VSP=0/SSP=0`) with per-session EMA adaptive draft width (`K in {2,3,4,6}`), enables `T >= 128` batch-mode FP16 attention heads, and fixes a pre-existing `PrefillBatchRows` bug that reset `dfly_tap_rows = 1` on long-context (`pos >= 2048`) batched verification. Same-boot ABBA (`HY4_SESSIONS=12`, 100% lossless, `4/4` isolated bit-exact greedy parity, `49/49` harness PASS in `64.9 s`): **Steady `C=12`** TTFT P50 **`3,331 -> 811 ms`** (**`-75.7%` / `4.11×`**, AggOut `+9.3%`), **32K Warm Agent `C=12`** TTFT P50 **`3,960 -> 1,322 ms`** (**`-66.6%` / `3.00×`**, AggOut `+10.6%`), **1K Cold Burst `C=12`** TTFT P50 **`16,836 -> 6,296 ms`** (**`-62.6%` / `2.67×`**, AggOut `+14.8%`), and **Mixed `4× Interactive + 1× 16K`** interactive TTFT **`1,044 -> 433 ms`** (**`-58.5%`**).
- **12-Session Fused Pool (`385.9 tok/s` `conc 12` / `257.1 tok/s` `12×48K`, `+66%`) + 100% Lossless 15-Token PLD, Cross-Session Suffix Corpus & Wide-Tree Speculation (`b76-step26`)**: `kMaxBatchMembers` (`8 -> 16`), `kMaxBatchSessions` / `kDflyMaxSessions` (`6 -> 12`), the `Hy4DflyMlaMeta` / `Hy4DflySlotMeta` tables (`8 -> 12`), `SupportedPlans` (`2..12`) and `max_yield_decode_width = 12` let both `hy4_dfly_mla_f16` and `hy4_dfly_slot_prep_batch` run fused across all 12 sessions (`VSP=0, SSP=0, SCR=0`) — `conc 12` (`256 0 code`) **`385.9 / 384.6 tok/s`** (`32.2`/stream, `ttft_max = 0.09–0.11 s`, `3,072` tokens in `7.93 s`, **`+66.5%` / `1.66×`** vs `v0.5.3`'s `conc 6` `231.8 tok/s`) and `conc 6` **`240.5 tok/s`** (`+3.8%`); the warm shared-repo fleet reaches **`257.1 tok/s`** on `12×48K` (`turn_p50 = 3.6 s`, `itl_p95 = 109 ms`, `+65.7%`) and **`190.1 tok/s`** on `6×48K` (`+22.5%`). Speculation stays 100% lossless while shipping a 15-token PLD bypass chain (`k1_extra = 26` fixed RDMA packet), a Rank-0 `SharedNgramCorpus` (262,144-token ring, `~4.3 MiB`, zero RDMA, `IngestContinuation` streaming), a `16/6` wide tree, sampled-PLD through `SampleVerifier` and Hybrid Batch PLD in `RunDecodeBatch`: cold `4K 256` **`63.9 -> 77.0 tok/s`** (`+20.5%`) with corpus-warm **`120.1 tok/s`** (`2.00×`), `4K 64` corpus-warm **`146.2–149.0 tok/s`** (`2.71×–2.76×`), code-edit `83.3 -> 103.0 tok/s` greedy (`+23.6%`) / `74.9 -> 103.2 tok/s` sampled (`+37.8%`), all character-identical with exact hashes.
- **Too large for one box, fast across two**: Hy4-Flash `Q4_K_M` weights span **`156.79 GiB`** (`92.0 GB` trunk + MTP head + `63.36 GB` `F8_E4M3` Engram lookup table), plus `1.7 GB` DFly2 drafter, `1.0 GB` SigLIP vision sidecar, and `~40 GB` for `6 × 512K` KV/indexer state. Splitting across two 128 GB Strix Halo hosts gives **`256 GB`** unified LPDDR5X and leaves **`16 GiB/rank`** for instant L1 RAM prefix checkpoints.
- **Heterogeneous GPU + XDNA2 NPU Cold & Mixed Prefill (`1,431 tok/s` cold 48K, `1,176 tok/s` mixed, `b75-step25-ttft-tpvit`)**: Breaks past the GPU-only `118 W` socket ceiling (`~1,385 tok/s`) by uploading an **88-operator `2.00 GiB` Tier-0 arena** (`42` `attn_gate` + `4` `engram_kv` + `42` `wo`) onto each host's **50-TOPS XDNA2 NPU** (`RyzenAI-npu5`) alongside TP2+SP2 (`[0..2047]` | `[2048..4095]`), now on an all-zero-spill kernel stack (all `144` `split_gemv` variants `0` SGPR spill, `prune_thin` VGPR `213 -> 70/74`, register-direct `MlaPrefillFastKernel` across all `12` MLA + `30` SWA layers), plus mid-`T` SP2 (`T >= 256`, `16`-row balanced split), input-space Engram Reduce-Scatter (`10×` less RDMA traffic) and single-pass `T=512..1023` mixed prefill + `512`-row XDNA2 NPU offload — sustaining **`1,433.8 tok/s`** (`16K`, `1.67×` vs `b48`), **`1,431.1 tok/s`** (`48K`, `1.81×`, all-time peak `1,526.0 tok/s` in `v0.5.1`), and **`1,176.4 tok/s`** (`4 dec + 16K` mixed, **`+55%`** vs `b48`).
- **Vision UX: `256 MiB` Cross-Request Embedding LRU (`-46.1%` @ `2048²`) & Lockstep Multi-Image TP2 Data-Parallel ViT (`-23.5%`)**: A SHA-256 image-embedding LRU (decoupled from the KV prefix cache, keyed by `(width, height, pixel_bytes, output_width, kernel_flags)`) turns a repeat image into `1.3–5.2 ms` and **0 GPU launches** — same-boot ABBA with KV prefix cache **MISS** takes `2048×2048` **`5,395.7 -> 2,907.0 ms`** (**`-2,488.6 ms` / `-46.1%`** / `1.86×`) and `1024×1024` **`1,260.3 -> 962.2 ms`** (**`-23.7%`**), both `exact_match=True`. `EncodeImagesDataParallel` additionally splits a multi-image request across both ranks (Rank 0 even image, Rank 1 odd image, zero-padded chunked `ExchangePartial` + dual-rank LRU population), cutting cold `2 × 2048×2048` (`8,320` tok, 2 chunks) **`10,767.3 -> 8,240.4 ms`** (**`-23.5%`**), `2 × 1024×1024` **`2,217.7 -> 1,894.5 ms`** (**`-14.6%`**) and asymmetric `1024×1024 + 512×512` **`1,437.4 -> 1,391.3 ms`** (`-3.2%`); a `16,384`-patch vision workspace pool (`8192 -> 16384`) removes `6×` `hipMalloc`/`hipFree` + sync H2D per `2048²` image. Step 25 (`b75`) adds a **single-image TP2 parallel ViT** that splits all `27` SigLIP layers across both ranks for `patches >= 8192` (8 heads/rank `kHalfHidden=576` `FusedAttentionHy4WmmaV3<576>` `SCR=0`, `16`-aligned `2160 / 2144` FFN split, chunked BF16 AllReduce + fused BiasResidual, `8`-byte `SyncTpVitDecision`), cutting cold-ViT `2048²` **`5,514.6 -> 4,769.1 ms`** (`-13.5%` E2E, Gate 2 `4,672.8 ms` = `-56.9%` vs `b69`) and `3072²` **`16,933.5 -> 13,351.4 ms`** (`-21.2%`).
- **Chassis P0 (`MapFixedBuffer()`) & Upstream VMM/Cache UX (`#1363` + `#1894` + `#1938`)**: The `288 MiB` fixed RDMA send/recv windows (`0x6000_0000_0000..0x6000_1200_0000`) are `memset` pre-faulted, `MADV_DONTFORK`-marked and best-effort `mlock()`ed **before** `hipHostRegister(Mapped)` — both ranks report `Locked: 147456 kB × 2` (`VmFlags: lo dc`) and **0 GPU page faults** even across `1.76 s` / `0.89 s` memory compaction spikes. Upstream `#1363` makes `PagePool` watch `workingset_refault_file` (60 s reclaim brake, return surplus pages above `kHighPages`, `2× HostFreeFloorBytes()` for warm-up pages), `#1894` adds a mutex-protected underflow-safe `HostReserve`, and `#1938` gives `RetentionPolicy` `turn_reused` / `frontier_used` + a 6-tuple `PressureOrder` so resumed deep multi-turn conversations and recently restored retry copies outrank new short checkpoints under RAM pressure (`sizeof(RetentionPolicy)` still `11,392 B`). Step 25 aligns `tests/cache/retention_test.cpp` with full `#1938` coverage (`cache_retention_test` **`43/43 PASS`** + `mem_ledger_test` **PASS**) and pre-commits **`4.00 GiB`** of L1 backing at boot (`min(4 GiB, budget / 2)` in `743 / 730 ms`) instead of the previous `512 MiB`, keeping `512 MiB` staging only for `--cache-ram-bytes off`.
- **100% Lossless Sampled, Batched & Grammar Speculation (`+80% .. +440%`)**: Full-config true batched decode and speculative decoding stay 100% mathematically lossless for **sampled (`temperature > 0`, `top_p`), penalized, constrained (`tools` / `json_schema` + reasoning), `reasoning_budget` and `logprobs`** requests — a Rank 0 authoritative `SampleVerifier` (+ temporary `SamplerState`) broadcasts 3 floats per session so Rank 1 skips the `394 MB` target head, eliminating the serial non-speculative fallback. Same-boot ABBA at `temp=0.7, top_p=0.95`: **`20.1 -> 36.1 tok/s`** (`1× code`, **`+80%`**), **`20.3 -> 56.4 tok/s`** (`2× sampled`, **`+178%`**), **`26.9 -> 57.2 tok/s`** (`2× mixed`, **`+113%`**) and **`20.3 -> 109.5 tok/s`** (`6× sampled`, **`+440%`**, 30-trial distribution unbiased); grammar forced-prefix speculation (`JsonConstraint::ForcedPrefix` + Viterbi DP + `DraftGrammarTokens`) adds **`+5.0%`** greedy / **`+6.1%`** sampled / **`+9.9%`** `4×` batch on strict `json_schema`, and the online EMA `Spec-K` controller plus lock-free `2 ms`-spin RDMA hold **`155.2 tok/s`** aggregate on `6×48K` shared-repo agents (**`2.63×`** vs `b48`), while Step 25 ships **zero-capture-blocking first token** publication (`Hy4TextRunner::PreviewFirstToken()`, token #1 from per-session host logits before the synchronous L1 `Capture()`, zero RDMA, `hy4.pending() < 0` parity guard).
- **ViT WMMA V3 + TP2 Parallel ViT, `70 ms` Warm TTFT & `61.7 s` Cold Boot**: The `1024×1024`/`2048×2048` SigLIP ViT runs a zero-spill `Bf16GemmWmmaHy4` (`128×128×32`, `VGPR=138`, `LDS=20480 B`, `SCR=VSP=SSP=0`) plus `FusedAttentionHy4WmmaV3` (`256×64`, `512` threads / 16 waves, QK scores in VGPRs, `Exp2Fast`, wave-private `sP[16][16][24]`, zero `p_lds.f32`/`stats` LDS, `2` barriers per K-tile, `VGPR=242` / `LDS=35,072 B` / `SCR=VSP=SSP=0`) instead of ROCm 7.2.4's silently scalar-FMA `hipblasGemmEx` — `2048²` attention **`1,756.7–1,759.3 ms`** (`19.0 TFLOPS`, `1.60×` vs V2, `2.34×` vs scalar), total `2048²` ViT kernel time **`7,774.2 -> 2,522 ms`** (**`3.08×`** vs `b71`), end-to-end vision TTFT **`2,214.6 -> 1,323.8 ms`** (`-40.2%`) and **`10,835.2 -> 5,604.4 ms`** (`-48.3%` / `-5,231 ms`, `100%` identical outputs, `cos=0.9999676` / `0` NaN). Mid-`T` SP2 removes the `T = 256..1023` TTFT cliff (`-11.3% .. -18.2%`), `64 KiB` L1 RAM blocks + lendable `backing=state_pages` (`15.86 GiB`/rank) + hardware SDMA `restore_beside_decode` cut the concurrent `49K` NVMe restore decode stall **`371.4 -> 155.0 ms`** (`-58.3%`; cold `-96.6%` / `30×`), and the `16`-thread direct `::pread` `FastUploadPool` (+ `POSIX_FADV_DONTNEED` eviction) brings dual-host cold boot to **`59.3–61.7 s`** (`5.5×–5.7×`, `READY` in `63–65 s`) with `67.62 GB` (`92,943` entries) L2 recovery in **`0.285 s`**; Step 24 adds a `16,384`-patch workspace pool and a per-worker `FastUploadPool` scratch (~`7,200` fewer `mmap`/`munmap` pairs per boot), keeping boot at **`61.71 s`** (`READY` in `64.61 s`, `backing_prepared = 4.00 GiB` in `743 / 730 ms`, L2 recovery `0.375 s` for `67.35 GB` / `91,284` entries) with `288 MiB` RDMA `mlock`ed and **0 GPU page faults**. Step 25's `PreviewFirstToken()` then takes `50K` NVMe **disk-hit** TTFT to **`222.1–430.5 ms`** (`10.9×–23.5×`), RAM-hit `48K` TTFT `124 -> 70 ms` (`-43.5%`, identical hash) and `conc 6` `ttft_max` `0.16 -> 0.05 s` (`3.2×`), all bit-exact.
- **Zero-guess reproducibility**: Every benchmark row is backed by [`benchmarks/`](benchmarks/) harnesses, prebuilt XDNA2 `bfpgemm` NPU binaries in [`ops/npu-designs/`](ops/npu-designs/), deterministic greedy parity (`sha256=6f6094b2c58153a6`, `4/4` hashes bit-exact), ViT numerical parity (`cos=0.9999625–0.9999697`, `0` NaNs), and **`48/49 PASS`** API + multimodal regression checks in **`55.5 s`** (`v0.8.0`; `49/49` in `62.4–64.4 s` through `v0.6.x`–`v0.7.0`, including 8-image data-parallel, `2048²`, `3072²` and the same-size anti-stale check), plus `tp_control_test`, `cache_retention_test` **`43/43 PASS`** for upstream `#1938`, `hy4_ops_test` **`HY4_OPS_OK`**, `hy4_vision_check` `0`-bit diff at `cos=1.000000000` and `hy4_q8kv_test` **`HY4_Q8KV_OK`**.

---

## Measured Performance (`v1.0.1` · `b102-step44-512k`)

<p align="center">
  <img src="assets/hy4/bench-en.svg" alt="Hy4-Flash TP2+SP2+XDNA2 Measured Benchmark Comparison" width="100%"/>
</p>

> [!NOTE]
> **Testbed & Methodology**: 2× AMD Ryzen AI MAX+ 395 (`40 CUs / gfx1151` + `RyzenAI-npu5` XDNA2 NPU per rank, 128 GB unified LPDDR5X, Ubuntu Linux, ROCm 7.2.4, XRT) linked by 2× USB4/TB4 RDMA (`usb4_rdma0`, 4-rail write striping `~2.8–3.0 GB/s`) + 1GbE wired control (`0.3 ms` RTT). Weights: `Hy4.1-Flash` `Q4_K_M` (**100% untouched**) + `DFly2.1` drafter, `--sessions 16 --context 524288` (default `16 × 512K` lossless FP16 `layout 7`, `full_context_sessions=2`, `shared_state_bytes=13,771,530,640` / `12.83 GiB`, `VmSwap: 0 kB` on both nodes; `1M` opt-in via `HY4_CONTEXT=1048576`), `HY4_THINK=off`, `--cache-ram-bytes 17179869184` (`16 GiB/rank` baseline L1 RAM, Step 34 lends symmetrically up to `24.0 GiB/rank` / `+50%`) + `64 GiB/rank` L2 NVMe cache with Step 35 zero-page-cache `O_DIRECT + io_uring` I/O (`--cache-ram-bytes off` for disk-only L2 ABBA), `HY4_KV_Q8` unset (production lossless FP16 `layout 7` KV: `512`-row SWA trim + full-attention MLA rows at `1,152 B/row`, `-swatrim` `state_abi`), zero `/tmp/hy4-no-*` toggles. All timings are client wall-clock against `http://127.0.0.1:8080/v1`; same-boot ABBA pairs are used for every A/B row. In the `v1.0.0` / `v1.0.1` columns, `—` means the row was not re-run under its identical harness for that release (see §1b for the full `v1.0.1` `lcdb-v1.3` & Step 44.1 snapshot, §1c for the retained `v0.9.0` Steps 31–35 five-gate snapshot, §1d for the retained `v0.8.0` Step 30 snapshot and §1e for `v0.7.0`).

### 1. End-to-End Serving Benchmarks

| Workload | Specification | Initial Port (`b48` / `OFF`) | `v0.4.0` (`b64-step15`) | `v0.5.2` (`b74-step24`) | `v0.5.3` (`b75-step25`) | **`v0.6.0` (`b76-step26`)** | **`v0.7.0` (`b82-step29`)** |**`v0.8.0` (`b83-step30`)**| **`v0.9.0` (`b89-step35`)**| Speedup vs `b48` (or Δ vs baseline) | **`v1.0.0` (`b101-step44`)** | **`v1.0.1` (`b102-step44-512k`)** | Verification / Command |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:| ---: |---:|---|
| **Cold Prefill `16K`** | `15,738` tok (`HY4_CACHE_PROMPT=off`) | `859 t/s` | `1,458.3 t/s` | `1,436.9 t/s` | `1,433.8 t/s` (`prefill_tps=1,448.1`) | **`1,520.9 t/s`** (`prefill_tps=1,523.5`) | **`1,498.7 t/s`** |**`1,534.3 t/s`** (`17,882` tok, `11.655 s`)| **`1,533.8 t/s`** (`18,318` tok; `b87` peak `1,566.6`) | **`1.74×`** | **`1,329.5 t/s`** (lcdb-v1.3, `16×1M`) | **`1,115.9 t/s`** (lcdb-v1.3, `16×512K`) | GPU + 88-op XDNA2 NPU · `hy4bench.py prefill 16000` |
| **Cold Prefill `48K`** | `49,115` tok (`HY4_CACHE_PROMPT=off`) | `792 t/s` | `1,451.5 t/s` | `1,481.1 t/s` (peak `1,526.0` in `v0.5.1`) | `1,431.1 t/s` (`prefill_tps=1,467.5`, single-run peak `1,515.6`) | **`1,514.3 t/s`** (`prefill_tps=1,515.7`, `decode=63.6 tok/s`) | **`1,515.7 t/s`** |—| — | **`1.91×`** | — | — | Zero-spill `split_gemv` + `prune_thin` · `hy4bench.py prefill 48000` |
| **Mixed `4 dec + 16K`** | `T=516` single-pass + `512`-row NPU | `759.8 t/s` | `1,109.6 t/s` (`15.8 s`) | `1,249.2 t/s` (`14.3 s`) | `1,176.4 t/s` (`15.2 s`) | **`1,169.3 t/s`** (`1,095.3–1,169.3` across runs) | **`782–832 t/s`** prefill · **`38.5–41.0 t/s`** 4-stream |—| — | **`+14.9%` / `+57%..+81%`** | — | — | `mixed-bench.py parallel 4 128 16000` (`mixed_passes=7`) |
| **Mid-`T` Cold Text TTFT** | `T=256..1023` (`312` / `452` / `592` / `872` tok) | — | `508.8` / `591.1` / `709.7` / `902.5 ms` | `431.7` / `483.8` / `629.7` / `755.4 ms` | `431.7` / `483.8` / `629.7` / `755.4 ms` | **`431.7` / `483.8` / `629.7` / `755.4 ms`** (unchanged) | — |—| — | **`-11.3% .. -18.2%`** | — | — | Mid-`T` SP2 `T >= 256` (`16`-row balanced split) |
| **`8K` Cold TTFT Overhead** | `ttft − prefill` (same-boot ABBA `OFF/ON/ON/OFF`) | — | — | `74.1 ms` | `42.7 ms` | **`42.7 ms`** (unchanged) | — |—| — | **`-42.4%`** | — | — | `PreviewFirstToken()` publishes token #1 before the synchronous L1 `Capture()` |
| **Vision End-to-End TTFT** | single `1024×1024` (`1,085` tok) / `2048×2048` (`4,189` tok) | — | `2,099.3` / `10,692.7 ms` | `962.2` / `2,907.0 ms` (embed LRU hit) | `962.2` / `2,911.0 ms` (LRU hit) | **`962.2` / `2,911.0 ms`** (LRU hit, unchanged) | **`917 ms` / `2,686 ms`** |— / **`4,143.0 ms`**| — | **`-27.2%` / `-50.2%`** | — | — | vs LRU-OFF `1,260.3` / `5,395.7 ms` · 256 MiB SHA-256 embedding LRU (`1.3–5.2 ms`, `0` GPU launches) |
| **Multi-Image Vision TTFT** | `2 × 1024×1024` / `2 × 2048×2048` (`8,320` tok, 2 chunks) / asym `1024² + 512²` | — | — | `1,894.5` / `8,240.4` / `1,391.3 ms` | `1,894.5` / `8,240.4` / `1,391.3 ms` (unchanged) | **`1,894.5` / `8,240.4` / `1,391.3 ms`** (unchanged) | — |—| — | **`-14.6%` / `-23.5%` / `-3.2%`** | — | — | vs LRU-OFF `2,217.7` / `10,767.3` / `1,437.4 ms` · `EncodeImagesDataParallel` lockstep TP2 DP ViT |
| **Single High-Res Image TP2 Parallel ViT** | `2048×2048` (`16,384` patches) / `3072×3072` (`36,864`) / `1024×1024` (`4,096`) | — | `10,835.2 ms` (`2048²`) | `5,514.6` / `16,933.5` / `1,233.9 ms` (cold ViT, LRU OFF) | `4,769.1` / `13,351.4` / `1,231.9 ms` (Gate 2 `4,672.8` / `13,641.5`) | **`4,445.8` / `12,319.3` / `1,231.9 ms`** | **`4,074.3` / `11,778.0` / `1,216–1,270 ms`** |**`4,143.0` / `11,309.8` / `— ms`**| — | **`-62.4%`** vs `v0.4.0` | — | — | INT8 per-group-64 overlapped TP2 AllReduce (`1,232 B/patch`, `-46.5%`) + `FusedAttentionHy4WmmaV4<320>` (`SCR=0`, `7.9–8.1%` faster) · ViT encode+RDMA `-15.3%` / `-16.7%` · `2048²` invoice OCR 100% exact |
| **`1×4K` Greedy Code** | `4,350` tok prompt, `256` / `64` tok | `42.0 tok/s` | `60.0 tok/s` | `63.2 tok/s` | `63.9 tok/s` | **`77.0` / `55.6 tok/s`** cold · corpus-warm `120.1` / `146.2–149.0 tok/s` | **`64.1 tok/s`** cold · restore-hit `152.9` / `140.5` |**`76.4 tok/s`** (`bde5b43a5e7985b2`, `ttft = 2.823 s`)| **`78.0 tok/s`** (`bde5b43a5e7985b2`, `ttft = 2.837 s`) | **`+53%`** | — | — | bit-exact `bde5b43a5e7985b2` / `6f6094b2c58153a6` · 15-token PLD + cross-session corpus |
| **`1×48K` Microbench** | `256` tok greedy `code` (`hy4bench`) | `40.8 tok/s` | `48.0 tok/s` | `49.1 tok/s` `code` / `28.8` `story` | `46.8–47.2 tok/s` `code` / `28.4–28.6` `story` | **`46.8–47.2 tok/s` `code` / `28.4–28.6` `story`** (unchanged) | **`50.8` / `28.7 tok/s`** |—| — | **`+25%`** | — | — | `hy4bench.py decode 256 48000 code` · cold `48K` gate `decode = 63.6 tok/s` |
| **`50K` NVMe Disk-Hit TTFT** | `48K code` (50,137 tok) / `48K story` (50,125 tok) / `6×52K` leader (52,830 tok) | — | `3,605.2` / `5,209.3` / `8,746.5 ms` | `3,605.2` / `5,209.3` / `8,746.5 ms` (same-boot OFF) | `329.8` / `222.1` / `430.5 ms` | **`338` / `233 ms`** | — |**`52.0 ms`** (`11,430` tok restored in `48.7 ms`)| — | **`10.7×` / `22.4×`** | — | — | zero-RDMA token #1 from host logits · `cache_restore_ms=317.7 / 208.7` · opt-in `HY4_KV_Q8=1` 50K restore `183 ms` (`172.6 ms` restore) |
| **Warm `48K` Cache Restore** | L1 RAM hit / L2 NVMe disk restore | `1.61 s` (`warm p50`) | `1.54–3.96 s` (disk, pre-Step-22) | `0.10–0.11 s` RAM · `0.513–0.695 s` disk | `0.070 s` RAM · `0.222–0.330 s` disk | **`0.070 s` RAM · `0.222–0.330 s` disk** (unchanged) | — |**`48.7 ms`** restore · `52.0 ms` TTFT| **`293.5 ms`** cold L2 NVMe restore (`40,960` tok ABBA) · `0.0 MiB` page cache | **`23×` RAM / `4–6×` disk** | — | — | `PreviewFirstToken()` before L1 `Capture()` (RAM `124 -> 70 ms`, `-43.5%`, identical hash `b5b55958bb9d84e9`) |
| **Default Lossless FP16 `layout 7` Checkpoints** | `4K` / `8K` / `16K` / `48K` checkpoint size (`-swatrim`) | — | — | — | — | — | **`88.0 MB`** / `154.9` / `318.5` / `824.8 MB` |— (`layout 7` reused, `0` invalidation)| — | **`-60.3%` / `-47.5%` / `-30.6%` / `-14.6%`** | — | — | SWA window components trimmed `4,607 -> 512` rows while full-attention MLA rows stay `100%` lossless FP16 (`1,152 B/row`) · persistence yield `2 s -> 15 s` (`51.9K` cold prefill `1,472.3 -> 1,512.6 tok/s`) · `-swatrim` `state_abi` parity suffix |
| **Sampled Traffic** (`temp=0.7, top_p=0.95`) | `1× code` / `2× sampled` / `6× sampled` | — | `20.1` / `20.3` / `20.3 tok/s` (serial fallback) | `36.1–36.7` / `56.4` / `109.5 tok/s` | `36.1–36.7` / `56.4` / `109.5 tok/s` (unchanged) | **`36.1–36.7` / `56.4` / `109.5 tok/s`** (unchanged) | — |**`32.35 tok/s`** (`temp=0.7`) / `—` / `—`| — | **`+80%` / `+178%` / `+440%`** | — | — | Rank-0 `SampleVerifier` (3 floats/session, lossless) · sampled single-stream PLD now `+37.8%` (`74.9 -> 103.2 tok/s`) |
| **`6×0` Saturated `code`** | `6 × 0` tok prompt, `256` tok greedy `code` | — | `195.1 tok/s` | `232.1 tok/s` (`38.7`/stream) | `231.8 tok/s` (`38.6`/stream, `ttft_max=0.05 s`) | **`240.5 tok/s`** (`40.1`/stream, `ttft_max=0.05 s`) | — |—| — | **`+23%`** | — | — | Hybrid Batch PLD + fused DFly2 slot prep · `conc 6 256 0 code` (`+3.8%` vs `v0.5.3`) |
| **`12×0` Saturated `code`** | `12 × 0` tok prompt, `256` tok greedy `code` | — | — | — | `231.8 tok/s` (`conc 6` ceiling) | **`385.9 / 384.6 tok/s`** (`32.2`/stream, `ttft_max=0.09–0.11 s`, `3,072` tok in `7.93 s`) | — |**`299.3 tok/s`** (`25.2`/stream, `ttft_max = 0.64 s`)| — | **`1.66×`** | — | — | 12-session fused pool (`SupportedPlans 2..12`, `VSP=0, SSP=0, SCR=0`) · `conc 12 256 0 code` · `+66.5%` vs `v0.5.3` `conc 6` |
| **`6×48K` Shared-Repo Agents** | `turns 48000 3 128 6 --shared` | `58.9 tok/s` | `135.0–136.4 tok/s` | `153.4 tok/s` aggregate · `32.1 tok/s` per-stream | `155.2 tok/s` aggregate · `31.2 tok/s` per-stream | **`190.1 tok/s`** aggregate · `41.6 tok/s` `decode_med` | — |—| — | **`3.23×`** | — | — | `warm_p50=0.39 s`, `turn_p50=2.2 s`, `itl_p95=84 ms`, `wall=7 s`, `cached=100%` · `+22.5%` vs `v0.5.3` |
| **`12×48K` Shared-Repo Agents** | `turns 48000 3 96 12 --shared` (warm fleet) | `58.9 tok/s` (`6×48K`) | — | — | `155.2 tok/s` (`6×48K`) | **`257.1 tok/s`** aggregate · `27.3–27.4 tok/s` `decode_med` | **`220.4 tok/s`** warm (`19.0–22.0`/stream) |—| — | **`3.74×`** | — | — | `warm_p50=0.77 s`, `turn_p50=3.6 s`, `itl_p95=109 ms`, `wall=10 s`, `cached=100%` · `+65.7%` / `1.66×` vs `v0.5.3` |
| **Concurrent `49K` NVMe Restore** | Max decode stall (warm / cold NVMe) | — | `371.4 ms` (`4,951 ms` cold, pre-SDMA) | `155.0 ms` (`-58.3%`); cold `168.2 ms` | `155.0 ms`; cold `168.2 ms` (unchanged) | **`155.0 ms`; cold `168.2 ms`** (unchanged) | — |—| — | **`-58.3%` / `-96.6%` (`30×`)** | — | — | SDMA `restore_beside_decode` + async `kLoadStashed`/`kValidate` |
| **Dual-Host Cold Boot** | Weights + L2 NVMe recovery | `143–420 s` (L2 boot) | `339.6 s` (pre-Step-21) | `60.73 s` (`READY` in `65 s`) | `61.71 s` (`READY` in `64.61 s`) | **`READY 64 s`** (`R0 63.85 s` / `R1 59.91 s`) | **`READY 65–70 s`** |—| — | **`~5×`** | — | — | `backing_prepared = 4.00 GiB` (`733 / 716 ms`) · L2 `92,581` entries / `67.49 GB` in `283 ms` (`discarded=0`) · `Locked: 147456 kB × 2` |
| **Settled Idle Power** | Idle PPT after 10 min quiet (both ranks) | `~15–16 W` | `15–16 W` | `13.02 W` / `14.09 W` | `15.65 W` / `13.64 W` (min `13.08` / `13.00 W`) | **`14.26 W` / `15.15 W`** (min `12.10` / `14.04 W`) | **`13.08 W` / `16.02 W`** |—| — | **`-2%`** | — | — | `288 MiB` RDMA `mlock`ed (`lo dc`), `0` GPU faults, `0` `/tmp/hy4-no-*` toggles |
| **Quality & Parity Gates** | API + Vision + Greedy + ViT | `49/49` (`150.9 s`) | `49/49` (`120.6 s`) | `49/49 PASS` (`75.9 s`) | `49/49 PASS` (`64.0 s`) | **`49/49 PASS`** (`62.4–64.4 s`) | **`48/49 PASS`** (`68.8 s`) |**`48/49 PASS`** (`55.5 s`) · `19/19` `PRIV=0`| **`48/49 PASS`** (`60.0 s`) · `100%` `PRIV=0` | **`-59%`** | **`lcdb-v1.3 PASS`** (`Hard-20 20/20`, `Vision 6/6`, `860` kernels `PRIV=0`, `KL 0.00082`) | — | `sha256=6f6094b2c58153a6` · ViT `SCR=VSP=SSP=0` · `hy4_q8kv_test` `HY4_Q8KV_OK` · `essay decode=40.99 tok/s` |
| **Cache Retention Suite (`#1938`)** | `cache_retention_test` + `mem_ledger_test` (Linux / `gfx1151`) | — | — | — | `43/43 PASS` + `PASS` | **`43/43 PASS` + `PASS`** plus `tp_control_test` and `hy4_q8kv_test` | — |—| **`8/8` unit suites PASS** | **`full coverage`** | — | **`lcdb-v1.3 PASS`** (`Hard-20 20/20`, `Think ON 17/20`, `Vision 6/6`, `KL 0.00025`, `VmSwap: 0 kB`) | turn-reuse / frontier-reuse `PressureOrder` under RAM pressure · `ctest -R cache_retention` |
| **Opt-In `Q8_0` MLA KV** (`HY4_KV_Q8=1`, `layout 6`) | `672 B/row` KV + `512`-row SWA trim, 50K checkpoint / `512K` slots | — | — | — | — | **`529.3 MB`** (`-47.0%`), **`5 × 512K`** slots (`+67%`), `183 ms` 50K restore, `259.6 tok/s` on `12×48K` | — |—| — | **opt-in only** | `HY4_KV_Q8=1`: `KL=0.00222` / `Top-1=99.51%`, `Hard-20 18/20`, `RULER 75%`, `Structured 100%` · kept opt-in (`HY4_KV_Q8=auto` `>=512K`) | default `HY4_KV_Q8_AUTO_MIN_CTX=1048576` (auto only at opt-in `1M`) | default stays FP16 (`49/49 PASS`, zero L2 invalidation); `Q8` drifted `3/49` on `verify-harness-b7.py` and `-20%` on non-SP2 `mixed-bench` · `3/3` 37K needle · `cos = 0.999986–0.999993` |

### 1b. `v1.0.1` `lcdb-v1.3` (`b102-step44-512k`) & Step 44.1 Snapshot

Default lossless FP16 `layout 7` on `Hy4.1-Flash` + `DFly2.1` at **`16 × 512K`** (`--sessions 16 --context 524288`, `--aligned --max-ctx 524288 --concurrency 1,4,8,16 --require-vision`, seed `20261221`, `0` fairness warnings, `full_context_sessions=2`, `shared_state_bytes=13,771,530,640` / `12.83 GiB`, **`VmSwap: 0 kB` on both nodes**). `HY4_CONTEXT=1048576` remains an explicit opt-in `1M` override (with optional `HY4_KV_Q8=auto`). All `lcdb-v1.3` rows below are from the same benchmark suite unless noted; `—` marks a section not re-run in that snapshot.

| Section | Metric / Workload | `b97` / baseline | `b100` | **`v1.0.1` (`b102-step44-512k`)** | Notes |
|---|---|---:|---:|---:|---|
| `C1` Think OFF | single-stream decode | `40.61 tok/s` | `42.59 tok/s` | **`41.39 tok/s`** med (`33.27–51.27`, E2E `40.74`, `TPOT 24.16 ms`, `TTFT 224.46 ms`, `ITL p50/p95/p99 0.03 / 69.30 / 75.71 ms`) | `v1.0.1`: `prose 34.63`, `code 43.75`, `json 50.12`, `chinese 38.47` |
| `C1` Think ON | single-stream decode | `45.68 tok/s` | `41.81 tok/s` | `41.17 tok/s` med (`TTFT 212.41 ms`, `ITL p99 75.35 ms`) | stable vs `v1.0.0` |
| `Concurrency` Distinct `C16` | 16 concurrent streams | — | `123.5 agg · 0.0 ovl · 20,549 ms TTFT p95` | **`154.6 agg · 169.6 ovl · 10.4 med · TTFT p95 1,636 ms`** | `v1.0.1`: `C8 120.4 agg · 130.7 ovl · 16.7 med · TTFT p95 765 ms` (`SLO max_streams=8`); `C1 37.8`, `C4 84.1` (`TTFT p95 465 ms`) |
| `Concurrency` Shared `C16` | 16 concurrent shared-prefix streams | — | `127.2 agg · 0.0 ovl · 19,899 ms TTFT p95` | **`167.6 agg · 179.6 ovl · 11.0 med · TTFT p95 1,064 ms`** | `v1.0.1`: `C8 127.0 agg · 138.6 ovl · 17.2 med · TTFT p95 691 ms` (`SLO max_streams=8`), `C1 38.1`, `C4 87.2`, `avg hit 99.27%` |
| `Cold Prefill` 4K..1M | cold prefill (`tok/s`) | — | — | `4K 923.8`, `8K 989.2`, `16K 1,115.9`, `32K 702.9` (post-reboot transient dip; Engram warming), `64K 1,358.9`, `128K 1,412.1`, `256K 1,313.1`, **`512K 1,283.9`**; `1M = SKIPPED_MAX_CTX` | `v1.0.1`: `64K..512K` ran `1,283.9–1,412.1 tok/s`; `1M` opt-in via `HY4_CONTEXT=1048576` |
| `Warm Cache` 4K..1M | warm cache hit / latency | — | `4K 2.8744 s / 0.0%`; `256K 80.4953 s / 73.1%`; `512K 440.7867 s / 0.0%` | `4K 0.315 s / 96.9%`, `8K 0.437 s / 97.2%`, `16K 0.172 s / 99.8%`, `32K 0.317 s / 99.7%`, `64K 0.517 s / 99.7%`, `128K 0.671 s / 99.8%`, `256K 0.844 s / 99.9%`, **`512K 2.188 s / 99.8%`** (`restore 507.4 ms`); `1M = SKIPPED_MAX_CTX` | `v1.0.1`: `9.9×` vs `b101` `21.75 s`, `201×` vs `b100` `440.79 s`; `1M` warm cache not part of the default `512K` run |
| `Depth Decode` | decode across depths | — | `256K 11.2 tok/s` | `4K 32.7`, `8K 32.6`, `16K 33.6`, `32K 36.0`, `64K 32.1`, `128K 32.1`, `256K 33.6`, **`512K 30.9 tok/s`**; `1M = SKIPPED_MAX_CTX` | `v1.0.1`: resolved `512K` `2.5 -> 30.9 tok/s` (`12.4×`) |
| `Agent 6-turn` | 6-turn shared-repo agent | — | `avg hit 80.4%` | `avg hit 85.31%`, `avg TTFT 2,990.8 ms` | `v1.0.1`: `16K+5×3K` |
| `Hard-20` | 20 hard prompts | — | — | Think OFF **`20/20 (100%)`**; Think ON **`17/20 (85%)`** (`h17, h19, h20`) | Think ON stays unchanged vs `b100`/`b101` |
| `RULER 16K..256K` | 5 depths | — | — | `75.0%` (`4/4` NIAH at every depth) | `v1.0.1`: `agg_count` stays `False` (same as `b100`/`b101`) |
| `Structured` | JSON / Tool / Refusal / 4K degen | — | — | `100.0%` all 4 regimes; `4K long_degen` `0` degenerate | — |
| `Logprobs KL` | `1,430` tok vs `b97` | — | — | **`KL vs b100 = 0.00025 nats`** (`First-tok 0.00000`, `Top-1 99.94%`, Lossless/Near-Exact) | `v1.0.1` reference `b100` |
| `Vision` | 6-case multimodal suite | — | — | **`6/6 (100%)`**, `med_ttft 509.4 ms` | — |

#### `HY4_KV_Q8` opt-in trade-off (`layout 6`)

| Setting | KV layout / size | Quality vs `b100` | `Hard-20` | `RULER` | `Structured` | 4K degen | Decision |
|---|---|---:|---:|---:|---:|---:|---|
| `HY4_KV_Q8=1` (opt-in) | `layout 6`, `672 B/row`, `-41.7%` MLA KV | `KL=0.00222` / `Top-1=99.51%` | OFF `18/20 (90.0%)` / ON `18/20 (90.0%)` | `75.0%` | `100.0%` | `0/3` | kept **opt-in**; `HY4_KV_Q8=auto` enables at `>= 1M` (`HY4_KV_Q8_AUTO_MIN_CTX=1048576`), so default `512K` stays lossless FP16 `layout 7`; `ops/hy4-tp2.sh` appends `-q8kv` to the cache dir so `layout 6`/`layout 7` never share checkpoints |
| unset / `0` (default) | lossless FP16 `layout 7` | production baseline | `20/20` Think OFF | `75.0%` | `100.0%` | `0/3` | production default on `16 × 512K` (`12.83 GiB/rank` shared state, `VmSwap: 0 kB` on both nodes) |

> **Reference note (`4x-DGX-Spark-lossless`)**: a 4× GB10 Pure-FP8 / 200G CX-7 reference box measured `C1 103.35 tok/s`, `C16 distinct 308.1 tok/s` (`350 ms`), and `1M` cold prefill `16,643.8 tok/s` (`59.98 s`); it is listed for scale context only and is not a like-for-like `Q4_K_M` dual-APU comparison.

#### Steps 36–44.1 shipped (all default-ON lossless unless noted)

- **Step 36 (`b90`/`b91`)**: zero-DFly2 PLD pre-bypass (`19`-float TP2 packet, env-symmetric self-PLD gate, `O(1)` newest-first lookup) + opt-in DFly2 `hipGraph` replay (`96`-entry cache, buffer invalidation, atomic ready flag).
- **Step 37 (`b92`/`b93`)**: `Hy4.1-Flash` + `DFly2.1` drafter (`tools/convert_dfly2_1.py`): causal block-8 MLA (`attn_causal`), `fuse012`, low-rank-128 Q8/BF16 `logit_correction` + `scale_and_conf` (3200-dim), compact batch `base_logits`.
- **Step 38 (`b94`)**: `DflyDraftBatch` `B1/B2/B3` `hipGraph` (`512`-entry cache), auto-scaled mlocked Engram RAM cache (`6,672 MiB` / `67.1M` rows on `>= 96 GiB` hosts, `HY4_ENGRAM_CACHE_MB` override), default-ON DFly2.1 Q8 LC mirror.
- **Step 39 (`b95`)**: default-ON lazy 64-probe-overflow `SessionSam` (`2 × 32,768 = 65,536`-tok double-buffered online Suffix Automaton, `5,735` oracle checks, `~8.7 MiB` active / `0 B` idle, `+19.75%` audit-log speedup); Rank-0-only DFly/MoE-prune/SAM-graft stay opt-in OFF.
- **Step 40 (`b97`)**: native `1M` (`1,048,576`) context + zero-`userptr` lendable `2 MiB` VMM `state_pages` L1 pool (`long_term_pinned_bytes=0`) + `>512K` `PrefillBesideDecode` lookahead fix.
- **Step 41 (`b98`)**: `2-bit s^2/27` dithered output-head screen (`56.0 MiB` sketch), XOR-swizzled F16 MLA LDS (`+1.43%` 8K prefill), `InstantiateGraph` fence fix, cache tail trim / `returns_memory` / `grid_reach`; Track 41A RDMA IRQ/BlockingSync stays opt-in OFF (`-9.0%` falsified).
- **Step 42 (`b99`)**: anti-jitter FP32 `T <= 16` verify AR alignment, session-slot isolation, `shared_corpus_` isolated OFF by default, `mode=3` `5+2` dual-branch Y-tree PLD + soft cooldown, calibrated `N7_F3` Greedy DFly2.1 tree.
- **Step 43 (`b100`)**: byte-aligned token-healing `SessionByteIndex` PLD (`byte_pld.hpp`), asymmetric `C=2..12` `k_s` batch scheduling, RDMA `spin=511/inline=256`, fused Indexer top-k remap; `AllReduceHostSpan` (`0.00%` neutral) and `>3`-tok GEMV stay opt-in OFF.
- **Step 44 (`b101`)**: zero-copy `BorrowRowsView` + `512 MiB` unlent floor + idle long-slot reclaim + near-tail `PersistGrid` (`378K` persisted both `376,832`/`5.91 GB` and `378,180`/`5.94 GB` in `30 ms` chunk-shared, `0` `capture_refused`), sub-8K `256`-tok in-pass grids (`pt=5975` warm turn `0.0% / 4.612 s -> 98.5% / 0.420 s`, **`11.0×`** faster), `C=16` single-pass `batched-w16` (`16×1M`, `860` kernels `PRIV=0`), `>=128K/256K` depth isolation (`1×378K` + `4×685` coalesced at `32.8–35.2 t/s` in `9.86–10.21 s` vs `37–58 s`), `T=160..287` short-tail SP2 (`-30.1 ms` / `-6.1%` TTFT), opt-in `HY4_KV_Q8=auto` (`>=512K`, `-41.7%` MLA KV) with `-q8kv` isolation, and thread-safe `Reset`/`Invalidate` (`current_` clobber removed, `reset_stream_`, `shared_corpus_mu_`, `STRESS_OK 11/11`, `0` errors).

- **Step 44.1 (`b102-step44-512k`, `v1.0.1`)**: four targeted fixes — `16 × 512K` default pool + `Step44StateCapEnabled()` (`16 GiB` L1-cache/Rank 1 headroom reservation in `StateCapacityBytes()`, keeps `full_context_sessions=2` instead of `4`, `VmSwap: 0 kB` on both nodes), `>=256K` solo tree isolation extended to `StepPrefillBesideDecode` (`512K` depth decode `2.5 -> 30.9 tok/s`, `12.4×`; live `338K + 4×short` mixed load kept `plan=serial-fallback`, `batch_width=1`, `70.7 tok/s`), `C=5..8` `verify_budget` capped at `T <= 32` (`ema >= 460` row-cap promotion restricted to `C <= 4`; Distinct Cold `C8` `102.3 -> 120.4 agg`, `16.7 med`, `TTFT p95 765 ms`, `SLO max_streams 4 -> 8`), and `Step44AutoKvQ8Enabled` default `min_ctx` `524288 -> 1048576` (`512K` stays lossless FP16 `layout 7`; opt-in `HY4_CONTEXT=1048576` still supports `HY4_KV_Q8=auto` -> `-q8kv`).

**Escape hatches**: `HY4_NO_STEP36`..`HY4_NO_STEP44` plus `HY4_NO_STEP44_STATE_CAP=1` (and matching `HY4_NO_STEP3x_*` / `HY4_NO_STEP44_*` sub-toggles and `/tmp/hy4-no-step36`..`/tmp/hy4-no-step44` sentinels); `HY4_STATE_CAPACITY_GIB`, `HY4_CONTEXT=1048576`, and opt-ins `HY4_KV_Q8=auto|1`, `HY4_KV_Q8_AUTO_MIN_CTX=1048576`, `HY4_ENGRAM_CACHE_MB`, `HY4_STEP39_*`, `HY4_STEP41_{IRQ_AFFINITY,BLOCKING_SYNC,DEVICE_SEND_WINDOWS}=1`, `HY4_STEP43_DFLY=1`, `HY4_STEP43_HOST_AR=1`, `HY4_STEP43_HOST_AR_SLOTS=1`, `HY4_STEP30_NPU_ARENA2=1`, `HY4_DFLY_Q4K=1`, `HY4_STEP28_BATCH_TREE=1` remain explicit.

### 1c. `v0.9.0` Steps 31–35 ABBA & Five-Gate Snapshot (`b89-step35`)

Same-boot ABBA pairs (feature `OFF -> ON -> ON -> OFF`) on the `v0.9.0` (`b89-step35`) binary, `HY4_SESSIONS=12`, production lossless FP16 `layout 7`, zero enabled `/tmp/hy4-no-*` toggles. The Step 35 L2 NVMe pair runs with `--cache-ram-bytes off` (12 slots flushed, `40,960` tok = `628.55 MiB`/rank = `1.32 GB` cluster, `0` pre-restore resident pages).

| Step / Track | Workload / Harness | Baseline (`OFF`) | **`v0.9.0` (`b89-step35`, `ON`)** | Δ |
|---|---|---:|---:|---:|
| 35 · `DirectIoRing` `O_DIRECT + io_uring` & 8-lane Rank 1 restore | `40K` cold L2 NVMe restore (`40,960` tok, `--cache-ram-bytes off`) | `749.3 ms` (`775.65` / `722.92`) / `1,250.1 MiB` page cache | **`293.5 ms`** (`268.51` / `318.45`; `4.49 GB/s` vs `1.76 GB/s` agg) / **`0.00 MiB`** page cache (`0` pages, `0.0%`) | **`2.55×` / `-60.8%`** |
| 34 · Post-image 16-node Tree + image-masked PLD | `MM_TREE` corpus-warm decode | `39.5 t/s` | **`70.9 t/s`** (`MM_CODE 85.4 -> 90.9`, cold `39.5 -> 43.6`, `MM_BATCH_C4 101.1 -> 107.7`; `0`-bit diff) | **`+79.5%`** / `1.79×` (cold `+10.4%`) |
| 34 · Prefix-aware `<= 64`-row ViT slice yield | active text decode / `worst_itl` beside active decoders | `41.8 t/s` / `862.1 ms` | **`51.7 t/s`** / **`771.2 ms`** | **`+23.7%` / `-10.5%`** |
| 32 · Unsplit in-pass prefix checkpoints | `~1.4K` / `~2.94K` cold prefill | `1,100.8` / `1,260.2 t/s` | **`1,288.6` / `1,427.8 t/s`** | **`+17.1%` / `+13.3%`** (`TTFT -14.7% / -12.0%`) |
| 33 · Sampled/constrained mixed riders | sampled `k=0` active decode / `max_itl` | `34.1 t/s` / `706 ms` | **`36.0 t/s`** / **`662 ms`** (`0% -> 100%` mixed eligibility; repeat RAM hits `7.7–11.8 ms`) | **`+5.6%` / `-6.2%`** |
| 31 · Mid-`T` dispatch cliffs + ViT `kQkvSplitBf16` | `conc 12` `T=84` / live TP2 `2048²` | — | **`+4.0%`** / **`-70.8 ms`** (`VGPR=205`, `PRIV=0`; `54` `QkvSplitHy4` launches removed) | **`+4.0%` / `-5.4%` GEMM+QKV** |
| 34 · TP2 half-vocab stitch + subset verify logits + queue/L1 lending | `6×` strict `json_schema` / `36/36` & `48/48` bursts / L1 capacity | `123.1 t/s` | **`124.8 t/s`** (`-83%` D2H; `10G+2JSON 240.6 -> 241.6`; `0` HTTP `503`; **`24.0 GiB/rank`** `+50%` L1 lending) | **`+1.4%` / `+50%` L1** |

Five-gate snapshot (`b89-step35`, `--sessions 12`, `layout 7`, zero `/tmp/hy4-no-*`):

- **Gate 1 — parity:** `4K-64` `6f6094b2c58153a6` (`55.9 tok/s`) and `4K-256` `bde5b43a5e7985b2` (`78.0 tok/s`, `ttft = 2.837 s`) **BIT-EXACT**; `16K` prefix restore `b387779a789c37fb` `0`-bit diff at `31 ms` TTFT.
- **Gate 2 — harness:** `verify-harness-b7.py` **`48/49 PASS` in `60.0 s`** (`19/19` multimodal PASS).
- **Gate 3 — cold prefill:** `16K` cold prefill **`1,519.4–1,533.8 tok/s`** (`18,318` tok; `b87` peak `1,566.6 tok/s`).
- **Gate 4 — decode & L2 restore:** `1×4K` greedy **`78.0 tok/s`** (`bde5b43a5e7985b2`); `40K` cold L2 NVMe restore **`293.5 ms`** (`2.55×` faster, `0.0 MiB` page cache on both ranks); `16K` prefix restore `31 ms` TTFT.
- **Gate 5 — kernels, suites, memory & stability:** **`100%`** active kernels zero-spill (`PRIV=0 / VSP=0 / SSP=0`), `8/8` cache/platform/TP2 unit suites PASS, `VmLck = 721,932 kB` and `VmSwap = 0 kB` on both ranks, `0` server exceptions on both rank logs.

### 1d. `v0.8.0` Step 30 ABBA & Five-Gate Snapshot (`b83-step30`)

Same-boot ABBA pairs (feature `OFF -> ON -> ON -> OFF`) on the `v0.8.0` binary, `HY4_SESSIONS=12`, production lossless FP16 `layout 7`, zero enabled `/tmp/hy4-no-*` toggles. Rows whose `Δ` is a percentage were re-measured under the identical harness; the two default-OFF tracks are listed with the measurement that kept them OFF.

| Track | Workload / Harness | `v0.8.0` baseline (`OFF`) | **`v0.8.0` (`b83-step30`, `ON`)** | Δ |
|---|---|---:|---:|---:|
| 1A · FP16 AR `96`-row verify cap | clean no-corpus `conc 12` (`12×0`, `256` tok code) | `253.6 t/s` | **`274.2 t/s`** (live Gate 3 `conc 12` `299.3 t/s`, `25.2`/stream, `ttft_max=0.64 s`) | **`+8.1%`** |
| 4 · `Bf16GemmWmmaHy4V2` + 6 fused epilogues | single-GPU `rocprofv3` `2048²` GEMM+EPI / total | `673.70` / `2,179.18 ms` | **`500.66` / `1,995.21 ms`** (`0`-bit diff) | **`-25.7%` / `-8.4%`** |
| 4 · `Bf16GemmWmmaHy4V2` (live TP2, same boot) | `2048²` / `3072²` cold TTFT | `4,215.7` / `11,563.8 ms` | **`4,143.0` / `11,474.4 ms`** (Gate 1 cold `3072²` `11,309.8 ms`, `831.2 t/s`) | **`-72.7` / `-89.4 ms`** |
| 2 · `hy4_head_top4` + `TIGHT_1.0` sampled tree | single-stream sampled decode | `31.82` (`temp=0.7`) / `30.94` (`temp=0.9`) | **`32.35` / `31.24 t/s`** | **`+1.7%` / `+1.0%`** |
| 1B · `DFly2 Q4_K` backbone (opt-in `HY4_DFLY_Q4K=1`) | `code` / `story` / `4K code` / `conc 12` | Track 1A default | `code +0.9%`, `story -1.7%`, `4K code -3.9%`, `conc 12 -3.1%`, `+434.5 MiB/rank` VRAM | **→ default OFF** |
| 3 · XDNA2 NPU Arena-2 (opt-in `HY4_STEP30_NPU_ARENA2=1`) | `SHEXP_ONLY` thermal steady state / routed lanes | Arena-0 only (`2,045 MiB`, `88` ops) | `0.0%..+0.8%`, `ROUTED_UP -15.9%`, `WQA -9.8%`, `WQB -6.7%` (`207` ops, `1,296 MiB`, `+2.53 GiB` host RAM) | **→ default OFF** |

Five-gate snapshot (`--sessions 12`, `layout 7`, zero `/tmp/hy4-no-*`):

- **Gate 1 — parity:** canonical `4K-64` `6f6094b2c58153a6` and `4K-256` `bde5b43a5e7985b2` (`76.4 tok/s`, `ttft = 2.823 s`) **BIT-EXACT**; `hy4_ops_test` `HY4_OPS_OK`; `hy4_vision_check` `0`-bit diff at `cos = 1.000000000` across `992²` / `1024²` / `2048²`; `19/19` new kernels `PRIV=0 / VSP=0 / SSP=0`.
- **Gate 2 — harness:** `verify-harness-b7.py` **`48/49 PASS` in `55.5 s`** (`19/19` multimodal PASS, `essay decode 164.07 tok/s`, `0` regressions; the remaining item is the same pre-existing thinking-length truncation as `v0.7.0`).
- **Gate 3 — cold prefill & concurrency:** `16K` cold prefill (`17,882` tok) **`1,534.3 tok/s`** (`11.655 s`, up from `1,498.7 tok/s`), `conc 12` (`12×0` `256` tok code) **`299.3 tok/s`** (`25.2`/stream).
- **Gate 4 — single-stream decode:** `1×0 code 512` **`59.9 tok/s`**, `1×0 story 512` **`31.6 tok/s`**.
- **Gate 5 — cache, memory & stability:** existing `layout 7` disk checkpoints reused with **zero invalidation** (`11,430` tok restored in `48.7 ms`, `TTFT = 52.0 ms`), `Locked: 147456 kB × 2` on both ranks, `0` errors on both rank logs.

### 1e. `v0.7.0` Mixed-Load ABBA & Five-Gate Snapshot (`b82-step29`, retained for reference)

Same-boot ABBA pairs (feature `OFF -> ON -> ON -> OFF`) on the `v0.7.0` binary, `HY4_SESSIONS=12`, production lossless FP16 `layout 7`, zero enabled `/tmp/hy4-no-*` toggles.

| Track | Workload / Harness | `v0.7.0` baseline (`OFF`) | **`v0.7.0` (`b82-step29`, `ON`)** | Δ |
|---|---|---:|---:|---:|
| 1 · mixed-load riders + adaptive fairness | `mixed-bench.py parallel 4 1024 16384` — concurrent prefill | `684–697 t/s` | **`782–805 t/s`** (Gate 3 `831.5 t/s`) | **`+14.9%`** |
| 1 · mixed-load riders + adaptive fairness | same mixed pass — 4-stream interactive decode | `18.7–25.3 t/s` (`4.7–6.3`/stream) | **`38.5–41.0 t/s`** (`9.6–10.2`/stream) | **`+57%..+81%`** |
| 2 · `layout 7` lossless SWA trim | `4K` / `8K` / `16K` / `48K` checkpoint size | `221.7 MB` (`4K`) | **`88.0 MB`** (`4K`), `154.9` (`8K`), `318.5` (`16K`), `824.8 MB` (`48K`) | **`-60.3%`** / `-47.5%` / `-30.6%` / `-14.6%` |
| 2 · `15 s` persistence de-jitter | `51.9K` cold prefill ABBA | `1,472.3 t/s` | **`1,512.6 t/s`** (`max_yield=15,001 ms`, `0.3%` variance) | **`-1.02 s`** |
| 4 · `FusedAttentionHy4WmmaV5` | `2048×2048` cold TTFT (`8/8` `clean=True`) | `4,205.0 ms` | **`4,074.3 ms`** (LRU hit `2,686 ms`) | **`-130.7 ms` / `-3.11%`** |
| 4 · `FusedAttentionHy4WmmaV5` | `3072×3072` cold TTFT / `1024×1024` cold | `12,295.8 ms` | **`11,778.0 ms`** / `1,216–1,270 ms` (`917 ms` LRU hit) | **`-517.8 ms` / `-4.21%`** |
| 3 · fused batch-tree verify (opt-in `HY4_STEP28_BATCH_TREE=1`) | `C=6 4K greedy` vs Step 28 serial | `115.7 tok/s` (Linear) | **`116.5 tok/s`** (fused tree) | **`+0.75%`** (`+1.4%..+5.2%` on dense stories) |
| 3 · fused batch-tree verify (honesty gate) | `C=6` sampled stories vs Linear | `83.4` / `78.9 tok/s` | `79.9–80.8` / `74.9 tok/s` | **`-3.1%..-5.1%` → default OFF** |

Five-gate snapshot (`--sessions 12`, `layout 7`, zero `/tmp/hy4-no-*`):

- **Gate 1 — parity:** `4/4` canonical greedy hashes **BIT-EXACT**; `6f6094b2c58153a6` cold `58.0 tok/s` / `layout 7` cached `152.9 tok/s` (`16 ms` TTFT), `bde5b43a5e7985b2` cold `76.6 tok/s` / `layout 7` cached `140.5 tok/s` (`19 ms` TTFT).
- **Gate 2 — harness:** `verify-harness-b7.py` **`48/49 PASS` in `68.8 s`**; strict `json_schema` is clean after the `allow_pld = !has_grammar` fix, and `tools multi-turn roundtrip` is proven byte-identical between `default` and `HY4_NO_STEP29=1` (it hits the `max_tokens=512` cap 4 tokens short under `reasoning_effort=high` and finishes cleanly at `555` tokens with `24 °C / Sunny` under `max_tokens=600`).
- **Gate 3 — cold prefill:** `4K` `1,459.6 tok/s`, `16K` `1,498.7 tok/s`, `48K` (`50,115` tok) **`1,515.7 tok/s`**.
- **Gate 4 — decode & concurrency:** `1×4K code 256` `64.1 tok/s`, `1×48K code 256` **`50.8 tok/s`** (new all-time high), `1×48K story 256` `28.7 tok/s`, warm `12×0` `301.0 tok/s` (`ttft_max=0.16 s`, `25.1`/stream zero-jitter), warm `12×48K` `220.4 tok/s` (`ttft_max=0.65 s`, `19.0–22.0`/stream), mixed `4×1024 + 16K` `782–832 tok/s` prefill / `38.5–41.0 tok/s` 4-stream decode (`9.6–10.2`/stream).
- **Gate 5 — stability & power:** cold boot `READY 65–70 s` (rank-0 weights `16.10 s` at `2,991 MiB/s`), `Locked: 147456 kB × 2 (lo dc)` on both ranks, `0` errors on both rank logs, settled idle power `13.08 W` / `16.02 W`.

### 2. What Shipped in Steps 16–35 (`b65..b89`, all 100% lossless / bit-exact)

- **`b65` zero-spill kernels**: all `144` `split_gemv` variants `0` SGPR spill, `prune_thin` VGPR `213 -> 70/74` (saves `24` memsets), register-direct `MlaPrefillFastKernel` on all `12` MLA + `30` SWA layers (`grid.y = 8/4/2` head-dim split), FP16 attention output for `T=2..64` feeding `wv_b`, fused `hy4_kv_store_ring_f16_multi` + single `BatchKvTables` upload (saves `210` launches & `30+` H2D copies/step), and `hy4_f16_dense_triple` down to `T >= 9`.
- **`b66` compact cache**: `64 KiB` L1 RAM blocks (down from `1.125 MiB`; `52K` checkpoint `2.93 GB -> 1.06 GB`), lendable `backing=state_pages` (`15.86 GiB` usable/rank), in-flight prompt/frontier capture coalescing, `Persist` exact dedup + adaptive `2000 ms` yield, and Rank 1 `TpPeerStore` unlocked `Unlink` / batched `files.idx` / foreground `Load()` priority / `O(1)` dual-LRU / `sync_file_range` + deferred `DONTNEED` (`100%` L1 RAM hit under heavy churn).
- **`b67` lossless sampled spec**: true batched decode + speculation for sampled / penalized / constrained / `reasoning_budget` / `logprobs` traffic (see the `+80%..+440%` rows above), 30-trial distribution unbiased.
- **`b68` upstream P0/P2**: `RemapBarrier` / `DeviceWorkScope` / `FlushTranslations` eliminate the `gfx1151` + Linux 7.0 `PERMISSION_FAULTS: 0x5`, `ScratchArena::MapRun` & `PagePool::Run` fixes, fast-lane `/health` & `/ready` (`p50=0.33 ms` under load), HTTP/WebSocket hardening, JSON Schema `$ref`/`anyOf`/`oneOf` memoization, SSE `AppendEscapedJson`, `cache_capture: false`, Anthropic tool delta & default model fallback, and Rank 0 `DiskStore` `O(1)` + `syncfs(2)`.
- **`b69` P1 performance**: grammar forced-prefix speculation (`+5.0%` greedy / `+6.1%` sampled / `+9.9%` `4×` batch), hardware SDMA `restore_beside_decode` (`HsaCopyEngine`) + TP2 fully async `kLoadStashed`/`kValidate` + SWA dead-row trimming (concurrent `49K` restore stall `371.4 -> 155.0 ms`, cold `4,951 -> 168.2 ms`).
- **`b70`/`b71` TTFT & boot**: `3.35×` fast parallel cold boot (`FastUploadPool`), vision M-RoPE SP2 prefill + ViT workspace pool (`1024+2K` `+26.2%`), sampled adaptive `Spec-K` (`+4.7–5.1%`, `-44.4%` wasted drafts), lock-free RDMA completion + `2 ms` spin (`warm 6×48K` `+5.8%`, `attn-out` wait `-48.7%`, `latent` peak wait `-87.7%`, `0.0%` idle CPU / `15–16 W` idle PPT), and the production watchdog [`ops/hy4-watchdog.sh`](ops/hy4-watchdog.sh).
- **`b72`**: ViT full WMMA acceleration (`5.56×–6.09×` GEMM, `1.45×–1.54×` attention), mid-`T` SP2 TTFT, async backing growth (`0.513–0.695 s` warm `48K` disk restore), and exact per-rank `MADV_WILLNEED` (`94.6–98.3 s` cold boot, `0.239 s` L2 recovery).
- **`b73`**: `FusedAttentionHy4WmmaV3` (`256×64`, zero `p_lds.f32`/`stats` LDS, `2` barriers per K-tile, `VGPR=242` / `LDS=35,072 B` / `SCR=0`) lifts `2048²` attention to `19.0 TFLOPS` (`1.60×` vs V2, `1,756.7–1,759.3 ms`), cutting `2048²` vision TTFT `6,637.1 -> 5,604.4 ms` (`-15.6%`, `-48.3%` vs OFF) and `1024²` to `1,323.8 ms`; the `16`-thread direct `::pread` `FastUploadPool` (+ `POSIX_FADV_DONTNEED`) drops dual-host cold boot to `59.3–61.7 s` and lifts `48K` cold prefill to `1,526.0 tok/s` (`1,539.9` row peak); `49/49` gates ran in `70.6 s`.
- **`b73` honest rollback**: a mid-`T` small-tile (`16`/`32`-slot) MoE for `T = 65..512` was measured and **rejected** — same-boot ABBA regressed `+2.1%..+12.3%`, because MoE in `T = 72..504` is LPDDR5X expert-weight bandwidth bound and splitting hot experts across more tiles re-reads weights; cleanly reverted.
- **`b74` (vision UX)**: a `256 MiB` SHA-256 cross-request image-embedding LRU (keyed by `(width, height, pixel_bytes, output_width, kernel_flags)`, `1.3–5.2 ms` per hit with `0` GPU launches) takes `2048²` TTFT `5,395.7 -> 2,907.0 ms` (`-46.1%` / `1.86×`) and `1024²` `1,260.3 -> 962.2 ms` (`-23.7%`), while `EncodeImagesDataParallel` runs a lockstep TP2 data-parallel ViT (Rank 0 even image, Rank 1 odd image, zero-padded chunked `ExchangePartial` + dual-rank LRU) for `2 × 2048×2048` `10,767.3 -> 8,240.4 ms` (`-23.5%`), `2 × 1024×1024` `2,217.7 -> 1,894.5 ms` (`-14.6%`) and asymmetric `1024² + 512²` `1,437.4 -> 1,391.3 ms` (`-3.2%`); `kWorkspacePoolMaxPatches` `8192 -> 16384` removes `6×` `hipMalloc`/`hipFree` + sync H2D per `2048²` image and `FastUploadPool` per-worker scratch removes ~`7,200` per-chunk `2 MiB` `mmap`/`munmap` pairs.
- **`b74` chassis, upstream VMM & cache UX**: `MapFixedBuffer()` now `memset` pre-faults, `MADV_DONTFORK`s and best-effort `mlock()`s the `288 MiB` fixed RDMA windows before `hipHostRegister(Mapped)` (`Locked: 147456 kB × 2`, `VmFlags: lo dc`, `0` GPU page faults across `1.76 s` / `0.89 s` compaction spikes, settled idle `13.02 W` / `14.09 W`); upstream `#1363` `PagePool` `workingset_refault_file` reclaim brake, `#1894` mutex-protected underflow-safe `HostReserve`, and `#1938` `RetentionPolicy` `turn_reused` / `frontier_used` + 6-tuple `PressureOrder` (`11,392 B` unchanged).
- **`b74` honest rollbacks**: ViT V3.5 (`2× sP` double-buffer, LDS `47,616 B`, `SCR=0`) measured `121.3–124.0 ms` vs V3 `113.9–115.5 ms` (`6–9%` slower) and was rejected, leaving the V3 kernel byte-identical; `POSIX_FADV_RANDOM` on cold-boot `::pread()` disabled async readahead overlap and regressed boot `+9 s` (`70.1 s` vs `60.7 s`), so it was rejected too.
- **`b75` current HEAD (TTFT + TP2 ViT)**: `Hy4TextRunner::PreviewFirstToken()` publishes token #1 straight from Rank-0 per-session host logits (zero RDMA, `hy4.pending() < 0` parity guard) **before** the synchronous L1 `Capture()`, taking `50K` NVMe disk-hit TTFT `3,605.2 -> 329.8 ms` (`10.9×`, `48K code`), `5,209.3 -> 222.1 ms` (`23.5×`, `48K story`) and `8,746.5 -> 430.5 ms` (`20.3×` TTFT / `2.8×` wall on the `6×52K` leader), plus RAM-hit `48K` `124 -> 70 ms` (`-43.5%`, identical hash), cold `8K` `ttft − prefill` `74.1 -> 42.7 ms` (`-42.4%`), `6×48K` `warm_p50/p95` `0.48/0.48 -> 0.38/0.39 s` (`-20.8%`) and `conc 6` `ttft_max` `0.16 -> 0.05 s` (`3.2×`). A single high-res image now runs the **TP2 parallel ViT** (all `27` SigLIP layers split across ranks at `patches >= 8192`, `8` heads/rank `FusedAttentionHy4WmmaV3<576>`, `2160 / 2144` FFN split at 100% WMMA, commutative chunked BF16 AllReduce + fused BiasResidual, `8`-byte `SyncTpVitDecision`), cutting cold-ViT `2048²` `5,514.6 -> 4,769.1 ms` (`-13.5%`, Gate 2 `4,672.8 ms` = `-56.9%` vs `b69`) and `3072²` `16,933.5 -> 13,351.4 ms` (`-21.2%`) with `0.0%` penalty below the gate (`1024²` `1,233.9 -> 1,231.9 ms`), lockstep LRU hit `2048²` at `2,911.0 ms` and `0` deadlocks under an asymmetric `Rank 0 = OFF / Rank 1 = ON` toggle.
- **`b75` boot & upstream test alignment**: `src/core/hip/component_cache_resources.cpp` now pre-commits `min(4 GiB, budget / 2)` of L1 backing for `--cache-ram-bytes 16G` runs (`4.00 GiB` on both ranks in `743 / 730 ms` before `StartServing()`) instead of the accidental `512 MiB`, keeping `512 MiB` staging only for `--cache-ram-bytes off`; `tests/cache/retention_test.cpp` is extended to full upstream `#1938` coverage (`cache_retention_test` **`43/43 PASS`** + `mem_ledger_test` **PASS** on Linux / `gfx1151`).
- **`b75` honest rollbacks**: greedy adaptive `Spec-K` (`K = 6 -> 2` on the low-acceptance `48K story` prompt) measured `-1.0%` slower (`28.63` vs `28.91 tok/s`, since `T = 3` and `T = 7` share the same `T <= 8` weight-bandwidth verify floor) and moved the greedy hash across the verify T-regime boundary, so it was reverted; runtime `prepare_prefill` concurrent `GrowAhead(2 GiB)` during Hy4 `48K` GPU prefill measured `-34%` / `+17.0 s` slower (`1,515.6 -> 1,000.0 tok/s`) from Strix Halo KFD/VMM UTCL2 shootdowns and queue preemption, so it was reverted too — only the boot-time `4.00 GiB` pre-commit stayed.

- **`b76` current HEAD (12-session fused pool, lossless PLD/corpus/wide-tree, ViT INT8 AllReduce, opt-in `Q8_0` KV)**: `sessions 6 -> 12` (`kMaxBatchMembers 8 -> 16`, `kMaxBatchSessions` / `kDflyMaxSessions 6 -> 12`, `Hy4DflyMlaMeta` / `Hy4DflySlotMeta 8 -> 12`, `SupportedPlans 2..12`, `max_yield_decode_width = 12`) lets both `hy4_dfly_mla_f16` and `hy4_dfly_slot_prep_batch` fuse across all 12 sessions (`VSP=0, SSP=0, SCR=0`), lifting `conc 12` to **`385.9 / 384.6 tok/s`** (`32.2`/stream, `ttft_max=0.09–0.11 s`, **`+66.5%`**) and the warm shared-repo fleet to **`257.1 tok/s`** on `12×48K` (`turn_p50=3.6 s`, `itl_p95=109 ms`, `+65.7%`) / **`190.1 tok/s`** on `6×48K` (`+22.5%`), with `conc 6` at `240.5 tok/s` (`+3.8%`). Speculation stays 100% lossless while adding a 15-token PLD bypass chain (`mlen < 8 -> 24`, `k1_extra = 26` fixed RDMA packet), sampled single-stream PLD via `SampleVerifier`, a Rank-0 `SharedNgramCorpus` (262,144-token ring, `~4.3 MiB`, zero RDMA, `IngestContinuation` streaming), a `16/6` wide tree and Hybrid Batch PLD in `RunDecodeBatch` (`HasConstraint()` guard + one 4-byte `SyncRank0Int`): cold `4K 256` `63.9 -> 77.0 tok/s` (`+20.5%`), corpus-warm `120.1 tok/s` (`2.00×`), `4K 64` corpus-warm `146.2–149.0 tok/s` (`2.71×–2.76×`), code-edit `83.3 -> 103.0 tok/s` greedy (`+23.6%`) and `74.9 -> 103.2 tok/s` sampled (`+37.8%`), all character-identical. Vision moves to INT8 per-group-64 symmetric partial exchange in `EncodeTp2` (`1,232 B/patch`, `-46.5%` vs `2,304 B` BF16, `MaterializeFp32` bit-identical Rank 0 == Rank 1) behind a 2-half `StartPartial`/`FinishPartial` overlap that prefetches the next layer's LN1+QKV, plus `FusedAttentionHy4WmmaV4<320>` (`20` waves / `640` threads, `VGPR=217, SGPR=17, LDS=38,144 B, SCR=0`, `cos=0.9999971`, `7.9–8.1%` faster attention), taking cold-ViT `2048²` `4,715.0 -> 4,445.8 ms` (`-5.7%` E2E, `-15.3%` encode+RDMA, `-59.0%` cumulative vs `v0.4.0`) and `3072²` `13,506.6 -> 12,319.3 ms` (`-8.8%`, `-16.7%` encode+RDMA) with a real `2048²` invoice OCR check 100% exact; a 40-kernel zero-spill `hy4_mla_q8kv.hip.cpp` suite (`Hy4Q8KvRow = 672 B`, `-41.7%`, `hy4_q8kv_test` `HY4_Q8KV_OK`, `cos=0.999986–0.999993`, `40/40` `SCR=0`) plus a `512`-row bit-exact SWA trim cuts 50K checkpoints by `-47.0%` (`999 -> 529.3 MB`) and raises `512K` slots `3 -> 5` with `183 ms` 50K restore.
- **`b76` honest opt-in gate (`HY4_KV_Q8=1`, `layout 6`)**: per-32 symmetric `Q8_0` on `c_kv` drifted `3/49` on `verify-harness-b7.py` (BMP/GIF burnt-orange `RGB(200,60,20)` flipped `'Red' -> 'Rust'`; strict `json_schema` reasoning lengthened `673 -> 978..1,130` chars) and lost `-20%` on non-SP2 `mixed-bench` (`939` vs `1,169 tok/s`), so `FP16` (`layout 5`, `49/49 PASS`, zero `64 GiB` L2 invalidation) stays the production default and Q8 KV ships opt-in for `5×512K` / compact-disk deployments only.

- **`b77`–`b81` (`v0.6.1`–`v0.6.5`, TP2 hardening → concurrent TTFT → batch-mode SP2)**: `b77` adds the `state_abi` boot parity handshake, a 3-float `SyncTpVitDecision` lockstep `use_int8_ar` vote, asymmetric-PLD verify safety, truthful acceptance telemetry (`193.3% -> 100.00%` max) and buffered batch corpus runs; `b78` closes the real `2048×2048` rank-0 -> rank-1 TCP deadlock (`16 MiB` socket buffers, both `SO_RCVTIMEO`/`SO_SNDTIMEO` cleared post-handshake, partial-frame `Interrupt()`, dedicated bounded reader thread on rank 1), guards `PrefillBesideDecode` against vision prompts and fixes the `jobs_pending_` underflow; `b79` coalesces up to `12` waiting prompts into one TP2 `kPrefillBatch` pass (protocol `kVersion=25`), publishes token #1 on prefill completion, widens batched verify to `96` rows with per-session EMA draft width and fixes the long-context `dfly_tap_rows` clobber; `b80`–`b81` extend `use_sp2_pipe` into `batch_mode`, widen pure-burst `StepPrefillBatch` to `2,048` tok/req / `4,096` rows, auto-enable parallel async L1 restore (`event_leases 64 -> 217`), ship lossless ZLIB vision Format V2 (`35.8×`) + elastic `<= 4,607` single-chunk `2048²` prefill, zero-spill `routed_f16_64` / scratch-free `routed_f16_wide` MoE, native `F16` head + `Q5_K`/`Q6_K`/`Q8_0` MoE fallback, paired-rail `RDMA_DEV=auto`, and default the Step 28 batched mini-tree **OFF**.
- **`b82` current HEAD (`v0.7.0`) — mixed-load riders, `layout 7`, ViT V5**: `TextMixedDecode::max_tokens` now rides `TpInstruction::BatchMember::token` so active decoders do not idle behind an in-flight prefill pass (PLD + DFly2 `1 + k_i` draft rows per rider inside the `96`-row verify budget, live cap `/tmp/hy4-mixed-rider-k` default `5`, `BesideDecodersSlice 512 -> 768`, adaptive `prefer_decode_rounds`), giving same-boot ABBA **`+14.9%`** concurrent prefill (`684–697 -> 782–805 tok/s`) **and** **`+57%..+81%`** 4-stream interactive decode (`18.7–25.3 -> 38.5–41.0 tok/s`, `9.6–10.2`/stream) at `16–24` verified rider tokens per `~750 ms` pass. Checkpoints switch to lossless FP16 `layout 7` (`4,607 -> 512` SWA rows trimmed, full-attention MLA rows `100%` FP16 at `1,152 B/row`, `-swatrim` `state_abi`): `4K` **`221.7 -> 88.0 MB`** (`-60.3%`), `8K` `-47.5%`, `16K` `-30.6%`, `48K` `-14.6%`, plus a `2 s -> 15 s` persistence yield that lifts `51.9K` cold prefill `1,472.3 -> 1,512.6 tok/s`. `FusedAttentionHy4WmmaV5` (8-VGPR global K/V prefetch, `seg`-major `sVt`, `VGPR=234, SGPR=17, LDS=38,144 B, PRIV=0, VSP=0, SSP=0`, `0`-bit diff vs V4) takes `2048²` cold TTFT `4,205.0 -> 4,074.3 ms` and `3072²` `12,295.8 -> 11,778.0 ms`; the fused multi-session batch-tree kernels stay opt-in (`HY4_STEP28_BATCH_TREE=1`, **OFF**) because the `T=30 -> 54` verify-row doubling still trails Linear `-3.1%..-5.1%` on `C=6` sampled stories, and `allow_pld = !has_grammar` keeps `SharedNgramCorpus` tokens out of grammar-constrained draft trees.
- **`b83` (`v0.8.0`) — FP16 AR `96`-row cap, ViT GEMM V2 + fused epilogues, sampled Top-4 tree**: the `kArAttnOut` / `kArLatent` FP16 all-reduce packet cap grows `64 -> 96` rows to match `kMaxVerifyRows = 96` while the `T = 97..255` FP32 prefill tails are preserved (so `4K-256` stays bit-exact), giving clean no-corpus ABBA `conc 12` **`253.6 -> 274.2 tok/s`** (**`+8.1%`**) and live Gate 3 `conc 12` **`299.3 tok/s`** (`25.2`/stream, `ttft_max=0.64 s`). `Bf16GemmWmmaHy4V2` adds a register K-prefetch and a peeled last tile (`LDS=20,480 B`, `VGPR=156/180`, `PRIV=0`) while six epilogues fuse into the GEMM (`kBiasGeluBf16`, `kBiasResidualF32`, `kInt8Group64` writing the `1,232`-byte TP2 INT8 packets through a width-16 butterfly, `kBiasErfGeluBf16`), dropping `rocprofv3` `2048²` GEMM+EPI **`673.70 -> 500.66 ms`** (**`-25.7%`**) and total **`2,179.18 -> 1,995.21 ms`** (**`-8.4%`**) at `0`-bit diff, with live TP2 `2048²` **`-72.7 ms`** and `3072²` **`-89.4 ms`** (Gate 1 cold `3072²` **`11,309.8 ms`** / `831.2 tok/s`). A new zero-spill `hy4_head_top4` plus the `TIGHT_1.0` sampled tree (`max_nodes=5`, `k=3`, `root_gap=1.0`, `branch_gap=1.2`, `min_accept=0.32`, strictly `uses_random_sampling() && !constraint`) lifts `temp=0.7` **`31.82 -> 32.35 tok/s`** (`+1.7%`) and `temp=0.9` **`30.94 -> 31.24 tok/s`** (`+1.0%`). Two honest rollbacks ship default **OFF**: `HY4_DFLY_Q4K=1` (`code +0.9%` but `story -1.7%`, `4K code -3.9%`, `conc 12 -3.1%`, `+434.5 MiB/rank`) and `HY4_STEP30_NPU_ARENA2=1` (`SHEXP_ONLY` `0.0%..+0.8%` while `ROUTED_UP -15.9%`, `WQA -9.8%`, `WQB -6.7%`; default OFF saves `2.53 GiB` host RAM and `~290 ms` upload, keeping Arena-0 `2,045 MiB` / `88` ops).

- **`b85` (Step 31) — mid-`T` lossless dispatch cliffs & fused ViT `kQkvSplitBf16`**: FP16 heads + WMMA `wv_b` for `T <= 127` (**`+4.0%`** at `conc 12` `T=84`), fused iHC `T <= 96` (`+1.4%`), `dense_f16_kernel` `m3/w3` triple `T <= 96` (`24/24` `PRIV=0`); `Bf16GemmWmmaHy4V2<kQkvSplitBf16>` (`VGPR=205`, `PRIV=0`, `0`-bit diff) removes `54` `QkvSplitHy4` launches (**`-70.8 ms`** live TP2 `2048²`, `-5.4%` `rocprofv3` GEMM+QKV).
- **`b86` (Step 32) — zero-split in-pass checkpoints & full zero-spill `MlaPrefillFastKernel`**: `kPrefillThrough` / `kBeginInPassCapture` / `kEndInPassCapture` unsplit prefix capture cuts TTFT **`-14.7%`** (`+17.1%` prefill `1,100.8 -> 1,288.6 tok/s`) at `~1.4K` and **`-12.0%`** TTFT (`+13.3%`: `1,260.2 -> 1,427.8 tok/s`) at `~2.94K`; `MlaPrefillFastKernel` closes the `heads=16` MLA and `kMulti` `heads=32` SWA (`T >= 65`) dispatch holes (`42/42` `PRIV=0`, `pf=72` sparse MLA **`-30.7%`**, `conc 12` `T=84` **`-28.0%`** MLA / `-4.72 ms/step`).
- **`b87` (Step 33) — sampled/constrained mixed riders, disk-to-RAM promotion & zero-spill indexer/router**: sampled and constrained decoders ride `PrefillBesideDecode[Through]` (`0% -> 100%` mixed eligibility; sampled `k=0` active decode **`34.1 -> 36.0 tok/s`** `+5.6%`, `max_itl` **`706 -> 662 ms`** `-6.2%`), hot disk checkpoints promote into L1 RAM (`0.79–1.7 ms`, repeat turns `35–125 ms -> 7.7–11.8 ms`), `T <= 128` fused MoE prep (`-1.79%`), zero-spill `prune_exact_occ_kernel` (`VGPR 254 -> 189`, `LDS 32 -> 16 KiB`, `69/69` `PRIV=0`) and 33-stride `router_topk_lds_kernel` (`PRIV 144 -> 0`, `5/5` `PRIV=0`); `16K` cold prefill peak **`1,566.6 tok/s`**.
- **`b88` (Step 34) — post-image multimodal Tree + PLD, ViT 64-row yield, TP2 half-vocab stitch & queue/L1 lending**: `PostImageTreeSafe` (16-node Tree + image-masked PLD + `rope_delta` commit pooling) lifts `MM_CODE` **`85.4 -> 90.9 tok/s`** (`+6.4%`, `0`-bit diff), `MM_TREE` cold **`39.5 -> 43.6 tok/s`** (`+10.4%`) / corpus-warm **`39.5 -> 70.9 tok/s`** (**`+79.5%`** / `1.79×`), `MM_BATCH_C4` **`101.1 -> 107.7 tok/s`** (`+6.5%`); prefix-aware `<= 64`-token ViT slice yield (`FirstUnencodedImageOffsetInSpan`) cuts `worst_itl` **`862.1 -> 771.2 ms`** (`-10.5%`) and lifts active text decode **`41.8 -> 51.7 tok/s`** (`+23.7%`); zero-spill `hy4_{gather,scatter}_rows_f32` & `hy4_stitch_tp2_vocab_f32` (`VGPR 9..20`, `PRIV=0`) add `M <= 4` half-vocab `197.2 MB` GEMM + `StartSliced` stitch and `M > 4` single `394.4 MB` head + pinned subset D2H (`-83%`, `6×` strict `json_schema` **`123.1 -> 124.8 tok/s`**, `10G+2JSON 240.6 -> 241.6`), `OutputHeadBatch`, stack zero-alloc `CollectLogprobs` (`49.6 tok/s` at `top_logprobs=20`), `--sessions > 8` queue auto-scaling (`max_pending=24`, `max_connections=44`, `36/36` & `48/48` bursts, `0` HTTP `503`) and symmetric L1 lending up to **`24.0 GiB/rank` (`+50%`)** (`TpPeerStore::Shed` + `set_shed`).
- **`b89` current HEAD (`v0.9.0`, Step 35) — zero-page-cache `O_DIRECT + io_uring` L2 NVMe & 8-lane pipelined Rank 1 restore**: `DirectIoRing` (`IORING_REGISTER_BUFFERS` `READ_FIXED`/`WRITE_FIXED` into `hipHostMallocCoherent` pinned staging, two-step `O_CREAT|O_EXCL` + `fcntl(F_SETFL, O_DIRECT)` `OpenAtDirect`, SQ/CQ error resync, `EINTR`-safe `Truncate`, runtime `EINVAL` fallback); Rank 0 tail zero-pad + `ftruncate` (`100%` `.bin` compatibility, zero cache wipe), `lcm(576, 4096) = 36,864 B` row+LBA alignment (`1,032,192 B` per `1 MiB` lane), skipping the 16-thread `POSIX_FADV_WILLNEED` storm, persistent `RestoreReaderPool`; Rank 1 single-DMA `[64B Header | Payload]` `.tps` `O_DIRECT + io_uring` + `ftruncate` (`208,670` entries / `67.38 GB` in `1.85 s`, `discarded=0`) with `8 × 4 MiB` parallel `DirectIoRing` prefetch + 4-deep pipelined SDMA `CopyRowsIn` (`noexcept` fallback + 1-stream livelock guard). Cold-flash ABBA (`--cache-ram-bytes off`, 12 slots, `40,960` tok, `0` resident pages): `cache_restore_ms` **`749.29 -> 293.48 ms`** (`2.55×`, `-60.8%`, `4.49` vs `1.76 GB/s`), page cache **`1,250.11 -> 0.00 MiB`**, `0`-bit parity.

### 3. `118 W` APU Roofline & Heterogeneous GPU + XDNA2 NPU Progression (`4,096` tok / chunk)

Each `4,096`-token prefill chunk executes **`58.1 TFLOP`** of WMMA math per rank (`4.59` proj + `7.88` attn + `16.10` out + `29.0` 512-expert MoE/dense FFN + `0.50` Engram). At the sustained **`118.03 W`** socket wall (`2,181 MHz` = `35.73 TFLOP/s` ideal peak; **`~2,850–2,950 ms`** GPU-only practical floor), `b56-step7` first compressed GPU-only chunk latency by **40%** (`~97%` of the GPU-only roofline), after which **`v0.4.0` (`b64-step15`)** offloaded **`88` `Q8_0` operators (`2.00 GiB` Tier-0 arena)** onto the orthogonal **50-TOPS XDNA2 NPU** (`~2,808 ms/chunk` = **`1,458.3 tok/s`** cold; **`1,109.6 tok/s`** mixed `4 dec + 16K`). **`v0.6.0` (`b76-step26`)** keeps the same `88`-op split and, on the now fused 12-session pool with zero-spill (`SGPR = 0` across all `144` `split_gemv` variants) kernels, mid-`T` SP2, the `320×64` ViT WMMA V4 attention and the `576`-head TP2 ViT on INT8 overlapped AllReduce, pushes the sustained ceiling to **`1,520.9 tok/s`** (`16K`) / **`1,514.3 tok/s`** (`48K`, all-time peak `1,526.0 tok/s` in `v0.5.1`), **`v0.7.0` (`b82-step29`)** held `1,498.7 tok/s` (`16K`) / `1,515.7 tok/s` (`48K`) on lossless `layout 7` checkpoints plus a `15 s` persistence yield, **`v0.8.0` (`b83-step30`)** keeps the same `88`-op Arena-0 split while the `96`-row FP16 AR verify cap (`+8.1%` on `conc 12`) and the register-prefetch ViT GEMM V2 with 6 fused epilogues (`-25.7%` GEMM+EPI) lift cold prefill to **`1,534.3 tok/s`** (`16K`) and hold live `conc 12` at **`299.3 tok/s`** (`25.2 tok/s`/stream, `ttft_max=0.64 s`), and **`v0.9.0` (`b89-step35`)** holds the same `88`-op Arena-0 split while zero-spill mid-`T`/indexer/router/ViT kernels, unsplit in-pass checkpoints and zero-page-cache `O_DIRECT + io_uring` L2 NVMe I/O hold `16K` cold prefill at **`1,533.8 tok/s`** (`b87` peak `1,566.6 tok/s`) and lift `1×4K` greedy decode to **`78.0 tok/s`**:

| Stage (`4,096` tok eq.) | Baseline `OFF` (`4 × T=1024`) | `b56-step7` GPU-Only (`T=4096`) | **`v0.4.0` GPU + XDNA2 NPU** | Key Mechanism |
|---|---:|---:|---:|---|
| `engram` | `222 ms` | `79.7–84.6 ms` | **`~52–60 ms`** | Input-space FP16 RS (`10×` less RDMA) + async XDNA2 `engram_kv` (`4` layers) |
| `attn.proj` | `588 ms` | `326.8–331.8 ms` | **`326–331 ms`** | SP2 halving + `absorb_q_128x512` single WG + `-O3 -g0` |
| `attn.core` | `672 ms` | `582.6–597.1 ms` | **`580–595 ms`** | `idx.prep 29ms -> 1.0ms`, 2-half `SwaPrefill128`, 32-wave `MlaPrefillFast` |
| `attn.out` | `1,356 ms` | `725.6–730.4 ms` | **`~615–640 ms`** | 84-op XDNA2 `attn_gate + wo` offload + single-pass `wv_b` + 1-launch `hc_step_fused` |
| `ffn` (MoE + Dense) | `2,084 ms` | `1,214.2–1,229.5 ms` | **`~1,175–1,200 ms`** | Asymmetric `GU160` + 2-WG/WGP `DN160` (`168 VGPR`) + `<128,128>` GEMM + `q_lat1` overlap |
| **Chunk Total** | **`~4,940 ms`** | **`2,980.6–3,028.6 ms`** | **`~2,750–2,810 ms`** | **Breaks GPU-only `118 W` ceiling (`1,458 tok/s` cold · `1,110 tok/s` mixed)** |

> [!TIP]
> **Automatic Online Adaptive Speculation & Deep-Dive Guides**: In `v0.6.0`, single-stream requests run Top-2 DFly2 tree speculation (`Q4_K` draft head) plus a 15-token Rank-0 PLD bypass parked on the same `k = 1` AllReduce, a `262,144`-token cross-session `SharedNgramCorpus` and grammar forced-prefix drafting, while `N >= 2` concurrent batches additionally run Hybrid Batch PLD and adapt `Spec-K` (`4 -> 3 -> 2 -> 0` with a `1/16` recovery probe, plus an online EMA controller for `uses_random_sampling()`); Rank 0 verifies every sampled token so speculation stays 100% lossless (**`385.9 tok/s`** `conc 12`, **`240.5 tok/s`** `conc 6`, **`109.5 tok/s`** `6× sampled`, **`257.1 tok/s`** `12×48K` shared-repo agents at `turn_p50=3.6 s` and `itl_p95=109 ms`). `PreviewFirstToken()` additionally publishes token #1 from Rank-0 host logits before the synchronous L1 `Capture()`, holding `50K` NVMe disk-hit TTFT at `222–338 ms` (`10.7×–22.4×`) at zero parity cost. `/tmp/hy4-spec-k` and `/tmp/hy4-batch-spec-k` remain available for live overrides. `v0.7.0` extends the same lossless contract to mixed load: active decoders ride in-flight prefill passes as speculative riders (`16–24` verified tokens per `~750 ms` pass, `/tmp/hy4-mixed-rider-k` default `5`, adaptive `/tmp/hy4-mixed-decode-rounds`) while `layout 7` trims SWA checkpoint rows `4,607 -> 512` and `/tmp/hy4-persist-yield-ms` holds the persistence yield at `15,000 ms`. `v0.8.0` adds a `96`-row FP16 AR verify cap (`/tmp/hy4-no-step30-ar-f16`, default ON, `+8.1%` on `conc 12`), the `Bf16GemmWmmaHy4V2` ViT GEMM with fused epilogues (`/tmp/hy4-no-step30-vit-gemm`), and a `hy4_head_top4` `TIGHT_1.0` sampled Top-4 tree (`/tmp/hy4-no-step30-sampled-tree`, live shape knobs `/tmp/hy4-sampled-{max-nodes,max-frontier,k,root-gap,branch-gap,min-accept}`); `HY4_DFLY_Q4K=1` and `HY4_STEP30_NPU_ARENA2=1` stay opt-in because both measured net-negative. `v0.9.0` adds the zero-page-cache `O_DIRECT + io_uring` L2 NVMe path (`HY4_NO_STEP35=1` opt-out), `8 × 4 MiB` pipelined Rank 1 restore, in-pass checkpoints, post-image multimodal Tree (`PostImageTreeSafe`), ViT slice yield, half-vocab TP2 stitch and symmetric `24.0 GiB/rank` L1 lending, all individually reversible via `HY4_NO_STEP31`..`HY4_NO_STEP35` and the matching `HY4_NO_STEP3x_*` / `/tmp/hy4-no-step3x-*` switches. `v1.0.0` adds `Hy4.1-Flash` + `DFly2.1`, `16 × 1M` lossless FP16, `C=16` single-pass `batched-w16`, sub-8K `256`-tok in-pass grids (`11.0×` warm turn), near-tail `PersistGrid`, opt-in `HY4_KV_Q8=auto` (`-q8kv` cache isolation) and thread-safe `Reset`/`Invalidate`, all reversible via `HY4_NO_STEP36`..`HY4_NO_STEP44` and the matching `HY4_NO_STEP3x_*` / `HY4_NO_STEP44_*` / `/tmp/hy4-no-step3x-*` switches. `v1.0.1` makes `16 × 512K` the default lossless FP16 `layout 7` pool (`full_context_sessions=2`, `shared_state_bytes=13,771,530,640` / `12.83 GiB`, `VmSwap: 0 kB` on both nodes), keeps `1M` opt-in via `HY4_CONTEXT=1048576`, extends `>=256K` solo tree isolation to `StepPrefillBesideDecode` (`512K` depth decode `30.9 tok/s`), caps `C=5..8` `verify_budget` at `T <= 32` (`C8 SLO max_streams=8`), raises `HY4_KV_Q8` auto `min_ctx` to `1048576`, and adds `HY4_NO_STEP44_STATE_CAP=1` / `HY4_STATE_CAPACITY_GIB`. Full kernel & architecture deep dives: [OPTIMIZATION.md](docs/hy4-flash/OPTIMIZATION.md) and the [Panoramic Operator & Kernel Guide](docs/hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.md).

---

## Architecture & Distributed Pipeline

<p align="center">
  <img src="assets/hy4/architecture.svg" alt="Dual Strix Halo TP2+SP2 Architecture" width="100%"/>
</p>

### Heterogeneous SP2 + XDNA2 NPU + Lock-Free RDMA Pipeline (Per Layer, `T = 4,096`; mid-`T` `T >= 256`)

```mermaid
sequenceDiagram
    autonumber
    participant NPU0 as "Rank 0 XDNA2 NPU (88-Op)"
    participant R0 as "Rank 0 GPU [0..2047]"
    participant RDMA as "USB4 RDMA (usb4_rdma0)"
    participant R1 as "Rank 1 GPU [2048..4095]"
    participant NPU1 as "Rank 1 XDNA2 NPU (88-Op)"

    Note over R0,R1: SP2 sequence split halves non-head ops (16-row balanced split for T >= 256); zero-mutex CQ completion + 2ms spin polling; input-space Engram FP16 RS cuts RDMA 10x + async NPU engram_kv
    R0->>R1: Async q_pack (own_qr_f16 + kv_f16 + idx weights)
    activate RDMA
    Note over R0,R1: GPU executes wq_b(own) + absorb_q(own) + idx_q_b(own) in parallel
    deactivate RDMA

    R0->>R1: Async q_norm (12 MiB)
    activate RDMA
    Note over R0,R1: GPU executes wq_b(peer) + absorb_q(peer) + 2-Half SWA / Sparse MLA Core
    deactivate RDMA

    R0->>NPU0: Offload attn_gate & wo tiles (WB coherent 4-thread staging)
    R1->>NPU1: Offload attn_gate & wo tiles in parallel with GPU wv_b
    R0-->>R1: Exchange wo(peer) FP16 shards overlapped with wo(own)
    Note over R0,R1: 1-launch hy4_hc_step_fused_f16 -> asymmetric GU160 / 2-WG DN160 MoE + q_lat1 overlap
    Note over R0,R1: Sampled / constrained traffic: Rank 0 SampleVerifier broadcasts 3 floats/session (lossless), grammar forced-prefix drafts ride the same k = 1 AllReduce
```

<details>
<summary><b>Zero-Spill <code>gfx1151</code> ELF Audit (<code>vsp=0, ssp=0</code> Across All Active Kernels) &amp; Native Model Capabilities</b></summary>

1. **Zero-Spill Device Audit**: Audited every active `gfx1151` kernel across all 25 offload bundles (`llvm-objcopy --dump-section=.hip_fatbin` + `llvm-readelf --notes`) — all active prefill, decode, MoE (`GU160`/`DN160-2WG`/`small512` 3-WG/WGP), attention, `Q4_K` draft head, batched DFly2 prep (`9 VGPR`), and XDNA2 NPU bridge kernels satisfy **`vsp = 0, ssp = 0`** and pass `hy4_ops_test` (`HY4_OPS_OK`). Steps 16–26 extend the same audit to all `144` `split_gemv` variants (**`0` SGPR spill**), `prune_thin` (**`VGPR 213 -> 70/74`**), the ViT `Bf16GemmWmmaHy4` (`128×128×32`, `VGPR=138`, `LDS=20480 B`, **`SCR=VSP=SSP=0`**) and the `64×64` `exp2f` `FusedAttentionHy4Wmma` (`VGPR=179`, `LDS=28928 B`) plus the Step-23 `256×64` `FusedAttentionHy4WmmaV3` (`VGPR=242`, `SGPR=23`, `LDS=35,072 B`, **`SCR=VSP=SSP=0`**), and the Step-25 TP2 ViT variant `FusedAttentionHy4WmmaV3<576>` (`VGPR=242`, `LDS=35,072 B`, **`SCR=0, VSP=0, SSP=0`**) with its `16`-aligned `Bf16GemmWmmaHy4` FFN split at `SCR=0`, the Step-26 `FusedAttentionHy4WmmaV4<320>` ViT attention (`VGPR=217`, `SGPR=17`, `LDS=38,144 B`, **`SCR=VSP=SSP=0`**) and the 40-kernel `hy4_mla_q8kv` suite (`40/40` **`SCR=0`**), for `65/65` audited Step 26 kernels (all `24/24` Hy4 LLM `.hip.cpp` kernels untouched); Step 30 re-audits the `Bf16GemmWmmaHy4V2` ViT GEMM (`LDS=20,480 B`, **`VGPR=156/180`**, **`PRIV=0`**), the six fused epilogues and the new `hy4_head_top4` head at **`PRIV=0 / VSP=0 / SSP=0`** (`19/19` kernels). See [OPERATOR_OPTIMIZATION_GUIDE.md](docs/hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.md#11-panoramic-operator-source-reference-table) and [OPTIMIZATION.md](docs/hy4-flash/OPTIMIZATION.md#4-zero-spill-gfx1151-elf-register-audit--precision-guards).
2. **Native 4-Gear Reasoning (`chat_template` verified in GGUF)**: Hy4-Flash natively defines `['max', 'high', 'low', 'no_think']` (default `'high'`; note `'medium'` is not native and maps to `'high'`). Both OpenAI `reasoning_effort` (`none/low/high/max`) and `thinking: {type: enabled|disabled}` are supported with clean `reasoning_content` / `content` separation.
3. **OpenAI & Anthropic Endpoints**: Serves `/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `/v1/messages`, tool calling, strict `json_schema` (keeping batched speculative decoding active, now `+5.0%–9.9%` faster via forced-prefix grammar drafting), and up to 8 images/request via WMMA-accelerated SigLIP ViT (`--vision-max-pixels 16777216` for 4K images).

</details>

---

## Quickstart

### 1. Prerequisites (Hardware, OS & USB4 RDMA)

1. **Two AMD Strix Halo Hosts**:
   - **2× AMD Ryzen AI MAX+ 395** (`gfx1151`, `128 GB` unified memory each; configure BIOS UMA Auto / Linux TTM GTT so `~120+ GiB` is GPU-accessible).
   - **2× USB4 / Thunderbolt 4 40 Gbps cables** between the hosts (`20.0 Gb/s × 2` lanes per cable for full 4-rail write striping) plus a **1GbE wired Ethernet** control link (`eno1`, `0.3 ms` RTT; avoid Wi-Fi).
   - Ubuntu 24.04 (`kernel 6.14+` / `7.0+`) with **ROCm 7.2+**.

2. **USB4/TB4 RDMA Write-Striping Stack (`usb4_rdma0`)** — turnkey scripts in **[kaka86mm/gufo-tp2-tb4-rdma](https://github.com/kaka86mm/gufo-tp2-tb4-rdma)**:
   - Build [`neuhaus/donnerkeule`](https://github.com/neuhaus/donnerkeule) (`main` branch — adds `native_write_striping`, missing from upstream `hellas-ai`) **against each host's own running kernel headers**.
   - Blacklist `thunderbolt_net` (prevents it from stealing USB4 DMA rings) and bring up dummy RoCE netdev `tbv0` (`10.77.0.1/24` on Rank 0, `10.77.0.2/24` on Rank 1).
   - Load `thunderbolt_ibverbs` with write striping + host exchange windows enabled:
     ```text
     profile=linux_perf bind_services=1 allocate_rings=1 start_rings=1 negotiate_native=1
     enable_tunnels=1 tbnet=prefer_rdma lanes=2 register_verbs=1 roce_netdev=tbv0
     native_write_striping=1 zcopy_min_bytes=0
     ```
     > `zcopy_min_bytes=0` enables pinned host exchange windows (`[tp] rdma exchange windows: host (USB4 write-striping eligible)`), sustaining `~2.8–3.0 GB/s` across all 4 USB4 rails. If `cat /sys/bus/thunderbolt/devices/*-*/rx_speed` shows a wedged or down-trained link, **physically re-plug the cable** (warm reboots do not reset Thunderbolt PHYs).
   - Verify on both hosts: `ibv_devinfo -d usb4_rdma0` reports `state: PORT_ACTIVE (4)` and `active_mtu: 4096`.

3. **OS Permissions, `memlock` & Passwordless SSH (Both Hosts)**:
   - Add your user to `render` and `video` groups for `/dev/kfd` and `/dev/dri/renderD*`, then add unlimited locked memory to `/etc/security/limits.conf` (required for the `512 MiB` `mlock` Engram ring and multi-GB RDMA buffers):
     ```text
     * soft memlock unlimited
     * hard memlock unlimited
     ```
     Open a fresh SSH login and verify `ulimit -l` prints `unlimited`.
   - Ensure passwordless SSH works from Rank 0 to Rank 1 for [`ops/check-prereqs.sh`](ops/check-prereqs.sh) and [`ops/start-pair.sh`](ops/start-pair.sh).

### 2. Model Weights & Per-Rank Memory Budget

Place identical weight files on fast NVMe on both hosts (e.g., `/data/hy4/` on both Rank 0 and Rank 1). Note that `dfly2.safetensors` is `model-00148-of-00148.safetensors` (`1,691,383,434` bytes, `sha256: 9e65e4e7...`) from [`tencent/Hy4-flash`](https://huggingface.co/tencent/Hy4-flash):

```bash
# On both Rank 0 and Rank 1 (under /data/hy4):
hf download AngelSlim/Hy4-flash-GGUF \
  Hy4-flash-Q4_K_M-00001-of-00002.gguf \
  Hy4-flash-Q4_K_M-00002-of-00002.gguf \
  --local-dir /data/hy4/Q4_K_M

hf download AngelSlim/Hy4-flash-GGUF \
  mmproj-Hy4-flash-bf16.gguf \
  --local-dir /data/hy4

hf download tencent/Hy4-flash \
  model-00148-of-00148.safetensors \
  --local-dir /data/hy4
mv /data/hy4/model-00148-of-00148.safetensors /data/hy4/dfly2.safetensors
```

| Artifact | Size | Role | Source |
|---|---:|---|---|
| `Hy4-flash-Q4_K_M-00001-of-00002.gguf` | `92.0 GB` | Trunk + MTP head | [`AngelSlim/Hy4-flash-GGUF`](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) |
| `Hy4-flash-Q4_K_M-00002-of-00002.gguf` | `63.4 GB` | `F8_E4M3` Engram table (NVMe-mapped) | [`AngelSlim/Hy4-flash-GGUF`](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) |
| `mmproj-Hy4-flash-bf16.gguf` | `1.0 GB` | SigLIP ViT + 2×2 merge vision sidecar | [`AngelSlim/Hy4-flash-GGUF`](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) |
| `dfly2.safetensors` | `1.7 GB` | 5-layer block-diffusion drafter (`model-00148-of-00148.safetensors`) | [`tencent/Hy4-flash`](https://huggingface.co/tencent/Hy4-flash) |

**Per-Rank Unified Memory Footprint (`16 × 512K` Pool)**:
- **Device GTT Weights**: `7.67 GiB` replicated (attention/embed/head/norm) + `45.05 GiB` routed MoE expert shard + `0.97 GiB` SigLIP + `0.50 GiB` `mlock` Engram ring cache + `~0.14 GiB` TP2 DFly2 shard ≈ **`54 GiB`** static + **`12.83 GiB`** shared state/KV pool (`shared_state_bytes=13,771,530,640`, `full_context_sessions=2`, freeing `~16.2 GiB/rank` vs `4×512K` and `-54.9%` vs `16×1M`'s `30.57 GB`, `VmSwap: 0 kB` on both nodes) + **`16 GiB`** L1 RAM prefix checkpoints.
- **Engram NVMe Shard**: `330,003,208` rows (`29.5 GiB` per rank) streamed asynchronously via `pread` without pinning full RAM.

### 3. Build Toolchain & Compile on Both Hosts

Install Ubuntu 24.04 dev packages, **ROCm 7.2+**, AMD **`xrt`** (`/opt/xrt`), and **Rust `1.88.0+` via `rustup`** (`Cargo.toml` uses Rust `edition = "2024"`, so apt's `rustc 1.75` is too old; `rust-toolchain.toml` auto-selects `1.88.0`, or use `nix develop`):

```bash
sudo apt-get update && sudo apt-get install -y \
  build-essential cmake ninja-build pkg-config git \
  libibverbs-dev rdma-core ibverbs-utils \
  libicu-dev libcurl4-openssl-dev libssl-dev \
  libpng-dev libjpeg-dev libwebp-dev libopus-dev zlib1g-dev uuid-dev
# Plus ROCm 7.2+ dev libs (hip, hipblas, hipblaslt, rocblas, hipcub, rocprim, rocwmma) & AMD xrt (/opt/xrt)
```

```bash
git clone https://github.com/kaka86mm/gufo-tp2-hy4-flash.git
cd gufo-tp2-hy4-flash

cmake -S . -B build-hy4-serve -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DENGINE_ENABLE_HIP=ON \
  -DBUILD_TESTING=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
  -DGUFO_ENABLE_TP2_RDMA=ON \
  -DGUFO_HY4_HIP=ON \
  -DGUFO_EXTENSIONS=hy4_flash \
  -DGUFO_NPU_XRT_STRICT=OFF

cmake --build build-hy4-serve --target gufo -j 8
```

*(Note: `CMakeLists.txt` auto-discovers `/opt/xrt` and `lib/x86_64-linux-gnu/libxrt_coreutil.so`; if installed elsewhere, pass `-DGUFO_XRT_INCLUDE_DIR=... -DGUFO_XRT_COREUTIL_LIBRARY=...`. You may either build on both hosts when running identical distros, or compile once on Rank 0 and `scp build-hy4-serve/gufo` to Rank 1 — setting `HY4_LD_LIBRARY_PATH_R1` in `ops/env.sh` if SONAMEs like `libicu` differ. Optional unit tests: add `-DBUILD_TESTING=ON` and run `ctest -R "hy4_flash|image_decode|png_decode|openai_chat|json_constraint|tp_executor"` plus `./build-*/extensions/build/hy4_flash/build/hy4_ops_test`.)*

### 4. Preflight Check, Configure & Launch TP2+SP2 Pair

> [!IMPORTANT]
> `--cache-disk` directories **must be real directories** (not symlinks). Ensure passwordless SSH works from Rank 0 to Rank 1 for [`ops/check-prereqs.sh`](ops/check-prereqs.sh) and [`ops/start-pair.sh`](ops/start-pair.sh).

```bash
cp ops/env.example.sh ops/env.sh
# Edit ops/env.sh on Rank 0 (and sync to Rank 1):
#   HY4_TP_HOST=<rank0-wired-ip>   HY4_PEER=<rank1-wired-ip>
#   HY4_BIN_R0 / HY4_BIN_R1 / HY4_MODEL_R0 / HY4_MODEL_R1 / HY4_CACHE_DIR_R0 / HY4_CACHE_DIR_R1

./ops/check-prereqs.sh   # Verifies RDMA, memlock, routes, matching binary hashes & weights
./ops/start-pair.sh      # Prints startup lines and waits for "pair up" on :8080
```

Or check status / stop cleanly (flushing L2 NVMe checkpoints before exit):
```bash
./ops/hy4-tp2.sh status 0
./ops/hy4-tp2.sh stop 0 && ssh "$HY4_PEER" "$PWD/ops/hy4-tp2.sh stop 1"
```

### 5. Verify & Benchmark

`hy4bench.py`, `mixed-bench.py`, `agent-bench.py`, and `baseline.py` use Python 3.10+ stdlib only; `verify-harness.py` requires `Pillow` (`pip install Pillow` or `sudo apt install python3-pil`) for Phase 2 image generation; `check_vit_parity.py` requires `gguf numpy torch`.

```bash
# 1. 49-item functional + vision regression gate (expected: 0 failures)
HY4_THINK=off python3 benchmarks/verify-harness.py

# 2. Bit-exact deterministic greedy parity gate (expected: sha256=6f6094b2c58153a6)
HY4_THINK=off HY4_CACHE_PROMPT=off python3 benchmarks/hy4bench.py text 4096 11 64 code

# 3. 16K/48K/128K cold prefill, mixed prefill-beside-decode & 1x48K / 6x48K coding agent suite
HY4_THINK=off python3 benchmarks/mixed-bench.py parallel 4 128 16000
HY4_THINK=off python3 benchmarks/agent-bench.py turns 48000 3 300 6 --shared --long
HY4_THINK=off python3 benchmarks/agent-bench.py turns 128000 1 128 1 --fresh
```

> [!TIP]
> **Clean-Clone Build & Dual-Host Verification (`2026-12-06`)**: Built from a fresh clone using the exact commands above (`GCC 13.3.0`, `ROCm 7.2.4 / Clang 22.0.0`, `Rustup 1.88+`, `/opt/xrt` auto-detected, `244/244` Ninja targets -> binary `sha256: c467880d074bb382...`), passed `./ops/check-prereqs.sh` across both nodes (`PORT_ACTIVE`, `MTU 4096`, `native_write_striping=Y`, `zcopy_min_bytes=0`, `0.118 ms` wired RTT), booted via `./ops/start-pair.sh` (`pair up`, `rdma exchange windows: host`), and reproduced greedy `sha256=6f6094b2c58153a6`, **`49/49 PASS`** in `124.3 s`, and `16K` cold prefill `1,337.7 tok/s`.

### 6. LiteLLM Gateway Integration

```yaml
model_list:
  - model_name: hy4-flash
    litellm_params:
      model: openai/hy4-flash
      api_base: http://<rank0-wired-ip>:8080/v1
      api_key: none
      request_timeout: 3600
      stream_timeout: 3600
    model_info:
      max_input_tokens: 524288
      max_output_tokens: 65536
      supports_vision: true
      supports_function_calling: true
      supports_reasoning: true

  - model_name: hy4-flash-max
    litellm_params:
      model: openai/hy4-flash
      api_base: http://<rank0-wired-ip>:8080/v1
      api_key: none
      reasoning_effort: max
      request_timeout: 3600
      stream_timeout: 3600
```

---

## Live Runtime Switches & Repository Map

<details>
<summary><b>Zero-Restart Runtime Switches (<code>/tmp/hy4-*</code>) &amp; Directory Layout</b></summary>

Touch these files while the cluster is running (on both ranks when profiling/switching execution paths; control switches that don't alter TP collectives can be toggled on Rank 0):

| Switch File | Effect |
|---|---|
| **`/tmp/hy4-no-step44`** (`HY4_NO_STEP44=1`) | Disable all Step 44 paths (zero-copy `BorrowRowsView`, sub-8K `256`-tok in-pass grids, `C=16` single-pass `batched-w16`, depth isolation, short-tail SP2, `HY4_KV_Q8=auto`, thread-safe `Reset`/`Invalidate`, and Step 44.1 state-cap/tree-isolation/verify-budget fixes; sub-toggles `HY4_NO_STEP44_*` / `/tmp/hy4-no-step44-*`) in one shot |
| **`/tmp/hy4-no-step43`** (`HY4_NO_STEP43=1`) | Disable all Step 43 paths (byte-aligned token-healing `SessionByteIndex` PLD, asymmetric `C=2..12` `k_s` batch scheduling, RDMA `spin=511/inline=256`, fused Indexer top-k remap; sub-toggles `HY4_NO_STEP43_*`) in one shot |
| **`/tmp/hy4-no-step42`** (`HY4_NO_STEP42=1`) | Disable all Step 42 paths (anti-jitter FP32 `T <= 16` verify AR, session-slot isolation, `shared_corpus_` OFF default, `mode=3` `5+2` dual-branch Y-tree PLD + soft cooldown, `N7_F3` Greedy DFly2.1 tree; sub-toggles `HY4_NO_STEP42_*`) in one shot |
| **`/tmp/hy4-no-step41`** (`HY4_NO_STEP41=1`) | Disable all Step 41 paths (`2-bit s^2/27` dithered output-head screen, XOR-swizzled F16 MLA LDS, `InstantiateGraph` fence, cache tail trim / `returns_memory` / `grid_reach`; sub-toggles `HY4_NO_STEP41_*`) in one shot; Track 41A RDMA IRQ/BlockingSync stays opt-in OFF (`HY4_STEP41_IRQ_AFFINITY=1`, `HY4_STEP41_BLOCKING_SYNC=1`, `HY4_STEP41_DEVICE_SEND_WINDOWS=1`) |
| **`/tmp/hy4-no-step40`** (`HY4_NO_STEP40=1`) | Disable all Step 40 paths (native `1M` context, zero-`userptr` `2 MiB` VMM `state_pages` L1 pool, `>512K` `PrefillBesideDecode` lookahead fix; sub-toggles `HY4_NO_STEP40_*`, `HY4_STEP40_BOOT_RESERVE_GIB` default `16`) in one shot |
| **`/tmp/hy4-no-step39`** (`HY4_NO_STEP39=1`) | Disable all Step 39 paths (default-ON lazy 64-probe-overflow `SessionSam`, `2 × 32,768`-token double-buffered online Suffix Automaton; sub-toggles `HY4_NO_STEP39_SAM=1`, eager `HY4_STEP39_SAM_EAGER=1`) in one shot; Rank-0 opt-ins `HY4_STEP39_LOCAL_DFLY=1`, `HY4_STEP39_LOCAL_SLOTS_ONLY=1`, `HY4_STEP39_MOE_PRUNE=1`, `HY4_STEP39_SAM_GRAFT=1` stay OFF |
| **`/tmp/hy4-no-step38`** (`HY4_NO_STEP38=1`) | Disable all Step 38 paths (`DflyDraftBatch` `B1/B2/B3` `hipGraph`, auto-scaled mlocked Engram RAM cache, default-ON DFly2.1 Q8 LC mirror; sub-toggles `HY4_NO_STEP38_ENGRAM_CACHE=1`, `HY4_NO_STEP38_BATCH_GRAPH=1`, `HY4_NO_STEP38_LC_Q8=1` / `HY4_DFLY21_LC_Q8=0`) in one shot |
| **`/tmp/hy4-no-step37`** (`HY4_NO_STEP37=1`) | Disable all Step 37 paths (`Hy4.1-Flash` + `DFly2.1` drafter; `HY4_VARIANT=hy4` rolls back to `Hy4-flash` + `DFly2`; `HY4_NO_STEP37_CAUSAL=1` / `/tmp/hy4-no-step37-causal` reverts causal block-8 MLA) in one shot |
| **`/tmp/hy4-no-step36`** (`HY4_NO_STEP36=1`) | Disable all Step 36 paths (zero-DFly2 PLD pre-bypass `19`-float TP2 packet + opt-in DFly2 `hipGraph` replay `96`-entry cache; sub-toggles `HY4_NO_STEP36_*`) in one shot |
| `HY4_ENGRAM_CACHE_MB` | Step 38 Engram hot-row mlocked RAM cache size override (auto: `6,672 MiB` / `67.1M` rows on `>= 96 GiB` hosts, `3,336 MiB` on `>= 64 GiB`, else `512 MiB`) |
| `HY4_KV_Q8=auto\|1` / `HY4_KV_Q8_AUTO_MIN_CTX=1048576` | Opt-in Q8_0 MLA KV (`layout 6`, `672 B/row`, `-41.7%` MLA KV): `auto` enables at context `>= HY4_KV_Q8_AUTO_MIN_CTX` (`1048576`, so default `512K` stays lossless FP16 `layout 7` and only opt-in `1M` auto-enables Q8), `1` forces it, unset/`0` keeps lossless FP16 `layout 7`; `ops/hy4-tp2.sh` appends `-q8kv` to the cache dir so layouts never mix |
| `HY4_VARIANT=hy4.1\|hy4` / `HY4_SESSIONS` / `HY4_CONTEXT` | Default `hy4.1` runs `Hy4.1-Flash + DFly2.1` at `16 × 512K` (`--served-model-name hy4-flash --served-model-name hy4.1-flash`); `HY4_CONTEXT=1048576` opts into `1M` (pair with `HY4_KV_Q8=auto` if desired); legacy `HY4_VARIANT=hy4` stays `Hy4-flash + DFly2` at `12 × 512K` |
| `HY4_STATE_CAPACITY_GIB` | Optional Step 44.1 shared-state capacity override in GiB; the default `Step44StateCapEnabled()` reserves `16 GiB` of L1-cache/Rank 1 headroom in `StateCapacityBytes()` and keeps `full_context_sessions=2` (`shared_state_bytes=13,771,530,640` / `12.83 GiB`, `VmSwap: 0 kB` on both nodes) |
| `HY4_NO_STEP44_STATE_CAP=1` | Disable only the Step 44.1 `Step44StateCapEnabled()` `16 GiB` headroom reservation in `StateCapacityBytes()` (`/tmp/hy4-no-step44-state-cap` sentinel); live A/B escape hatch |
| **`/tmp/hy4-no-step35`** (`HY4_NO_STEP35=1`) | Disable all Step 35 paths (zero-page-cache `O_DIRECT + io_uring` `DirectIoRing` L2 NVMe I/O + 8-lane pipelined Rank 1 restore; sub-toggles `HY4_NO_STEP35_*` / `/tmp/hy4-no-step35-*`) in one shot |
| **`/tmp/hy4-no-step34`** (`HY4_NO_STEP34=1`) | Disable all Step 34 paths (post-image multimodal Tree + PLD, ViT `<= 64`-row slice yield, half-vocab TP2 stitch + subset verify logits, queue auto-scaling and symmetric L1 lending; sub-toggles `HY4_NO_STEP34_*`, e.g. `HY4_NO_STEP34_L1_LEND=1`) in one shot |
| **`/tmp/hy4-no-step33`** (`HY4_NO_STEP33=1`) | Disable all Step 33 paths (sampled/constrained mixed riders, disk-to-RAM promotion, fused MoE prep, zero-spill indexer/router kernels; sub-toggles `HY4_NO_STEP33_*`) in one shot |
| **`/tmp/hy4-no-step32`** (`HY4_NO_STEP32=1`) | Disable all Step 32 paths (unsplit in-pass prefix checkpoints and `MlaPrefillFastKernel` hole fills; sub-toggles `HY4_NO_STEP32_*`) in one shot |
| **`/tmp/hy4-no-step31`** (`HY4_NO_STEP31=1`) | Disable all Step 31 paths (mid-`T` lossless dispatch cliffs and fused ViT `kQkvSplitBf16`; sub-toggles `HY4_NO_STEP31_*`) in one shot |
| **`/tmp/hy4-no-step30`** | Disable all Step 30 paths (FP16 AR `96`-row verify cap + `Bf16GemmWmmaHy4V2` + 6 fused ViT epilogues + `hy4_head_top4` sampled Top-4 tree) in one shot |
| `/tmp/hy4-no-step30-ar-f16` | Revert only the FP16 `96`-row all-reduce verify cap (back to `64` rows, dropping the `+8.1%` `conc 12` gain) |
| `/tmp/hy4-no-step30-sampled-tree` | Revert only the `hy4_head_top4` + `TIGHT_1.0` sampled Top-4 tree (back to the wide `N = 16` DFly2 tree) |
| `/tmp/hy4-no-step30-vit-gemm` | Revert only `Bf16GemmWmmaHy4V2` + the 6 fused ViT epilogues (`-25.7%` GEMM+EPI) |
| `/tmp/hy4-sampled-max-nodes` / `-max-frontier` / `-k` | Live sampled-tree shape (`max_nodes=5`, `max_frontier`, `k=3`) |
| `/tmp/hy4-sampled-root-gap` / `-branch-gap` / `-min-accept` | Live sampled-tree pruning gates (`1.0` / `1.2` / `0.32`) |
| `HY4_DFLY_Q4K=1` (opt-in, default OFF) | Step 30 Track 1B `Q4_K` DFly2 drafter backbone (`code +0.9%` but `story -1.7%`, `4K code -3.9%`, `conc 12 -3.1%`, `+434.5 MiB/rank` VRAM) |
| `HY4_STEP30_NPU_ARENA2=1` (opt-in, default OFF) | Step 30 Track 3 XDNA2 NPU Arena-2 (`207` ops / `1,296 MiB`; `SHEXP_ONLY` `0.0%..+0.8%` while `ROUTED_UP -15.9%`, `WQA -9.8%`, `WQB -6.7%`; OFF saves `2.53 GiB` host RAM and `~290 ms` upload) |
| `/tmp/hy4-no-step29` | Disable all Step 29 paths (mixed-load speculative riders + adaptive fairness + lossless `layout 7` SWA checkpoint trim + `15 s` persistence yield + `FusedAttentionHy4WmmaV5`) in one shot |
| `/tmp/hy4-no-step29-mixed-spec` | Revert only batched PLD + DFly2 rider drafting beside active prefills (decoders wait for the mixed pass again) |
| `/tmp/hy4-no-step29-mixed-sched` | Revert only the adaptive `prefer_decode_rounds` fairness policy (`step_ms >= 350 ms ? 2 : 1`) |
| `/tmp/hy4-no-step29-swa-trim` | Revert only the lossless `512`-row SWA checkpoint trim (resumes legacy untrimmed `layout 5` checkpoints) |
| `/tmp/hy4-no-step29-persist` | Revert only the persistence yield widening (`15 s -> 2 s`) |
| `/tmp/hy4-no-step29-fused-tree` | Revert only the fused multi-session batch-tree kernels (opt-in `HY4_STEP28_BATCH_TREE=1` path, default OFF) |
| `/tmp/hy4-no-step29-vit-v5` | Revert only `FusedAttentionHy4WmmaV5` to the V4 ViT attention |
| `/tmp/hy4-mixed-rider-k` | Live per-rider speculative draft cap beside active prefills (default `5`) |
| `/tmp/hy4-mixed-decode-rounds` | Live override for `prefer_decode_rounds` (absent/`0` = adaptive) |
| `/tmp/hy4-persist-yield-ms` | Live override for the checkpoint persistence yield window (default `15,000 ms`) |
| `/tmp/hy4-no-step26` | Disable all Step 26 paths (12-session fused pool + 15-token PLD / corpus / wide-tree / hybrid batch PLD + ViT INT8 AllReduce / WMMA V4 + opt-in Q8 KV) in one shot |
| `/tmp/hy4-no-step26-pld` | Revert only the 15-token PLD bypass chain (back to the `8`-token cap) |
| `/tmp/hy4-no-step26-corpus` | Disable only the Rank-0 cross-session `SharedNgramCorpus` (262,144-token ring) |
| `/tmp/hy4-no-step26-widetree` | Revert only the wide tree defaults (`max_tree_nodes 16 -> 12`, `max_frontier 6 -> 4`) |
| `/tmp/hy4-no-step26-batch-pld` | Disable only Hybrid Batch PLD inside `RunDecodeBatch` |
| `/tmp/hy4-no-step26-vitar` | Revert only the ViT INT8 per-group-64 overlapped TP2 AllReduce (back to BF16 partials) |
| `/tmp/hy4-no-step26-vitv4` | Revert only `FusedAttentionHy4WmmaV4<320>` to the `256×64` V3 attention |
| `/tmp/hy4-no-step26-kvq8` | Same as leaving `HY4_KV_Q8` unset: force the lossless FP16 MLA KV / checkpoint identity (now `layout 7` with the `512`-row SWA trim) |
| `/tmp/hy4-no-step25` | Disable all Step 25 paths (zero-capture-blocking first token + `4 GiB` boot pre-commit + single-image TP2 parallel ViT) in one shot |
| `/tmp/hy4-no-step25-preview` | Revert only `Hy4TextRunner::PreviewFirstToken()` (token #1 waits for the synchronous L1 `Capture()` again) |
| `/tmp/hy4-no-step25-bootres` | Revert only the boot-time backing pre-commit from `4.00 GiB` back to `512 MiB` |
| `/tmp/hy4-no-step25-tpvit` | Disable only the single high-res TP2 parallel ViT (back to single-rank ViT for `patches >= 8192`) |
| `/tmp/hy4-vit-tp-min-patches` | Override the TP2 parallel ViT patch gate live (default `8192`) |
| `/tmp/hy4-spec-k` / `/tmp/hy4-batch-spec-k` | Override single-stream / batch draft speculation depth (`0` disables speculation) |
| `/tmp/hy4-no-step24` | Disable all Step 24 paths (embedding LRU + multi-image TP2 DP ViT + 16K pool + per-worker scratch) in one shot |
| `/tmp/hy4-no-step24-vitcache` | Revert only the `256 MiB` cross-request image-embedding LRU |
| `/tmp/hy4-no-step24-imgdp` | Revert only `EncodeImagesDataParallel` (lockstep multi-image TP2 data-parallel ViT) |
| `/tmp/hy4-no-step24-vitpool` | Revert only the `16,384`-patch vision workspace pool (back to `8192` patches) |
| `/tmp/hy4-no-step23` | Disable all Step 23 paths (ViT WMMA V3 + 16-thread `::pread` loader) in one shot |
| `/tmp/hy4-no-step23-vitv3` | Revert only `FusedAttentionHy4WmmaV3` (`256×64`) to the `v0.5.0` `64×64` V2 attention |
| `/tmp/hy4-no-step23-pread` | Revert only the 16-thread direct `::pread` uploader (back to the `94.6–98.3 s` boot path) |
| `/tmp/hy4-no-step22-vit` | Live fallback of the whole ViT to the ROCm `hipblasGemmEx` scalar path (no WMMA) for A/B runs |
| `/tmp/hy4-no-step22-vitgemm` | Disable only `Bf16GemmWmmaHy4` GEMMs (keeps the `64×64` fused WMMA attention) |
| `/tmp/hy4-no-step22-sp2mid` / `/tmp/hy4-sp2-min-t` | Disable mid-`T` SP2 (`T >= 256`) or override its minimum row threshold live |
| `/tmp/hy4-no-step22-bggrow` | Disable async backing growth (back to the synchronous `prepare_prefill` backing path) |
| `/tmp/hy4-no-step22-fastload` | Disable `FastUploadPool` fast parallel cold boot (back to the `339.6 s` path) |
| `/tmp/hy4-no-step21-rdma` | Revert lock-free RDMA CQ completion + `2 ms` spin polling (`verbs.cpp`) |
| `/tmp/hy4-no-step20-sdma` | Disable hardware SDMA `restore_beside_decode` next to decoding |
| `/tmp/hy4-no-step18` | Disable lossless sampled / batched speculation (serial non-speculative fallback) |
| `/tmp/hy4-no-step15` / `/tmp/hy4-no-step14` | Live fallback for Step 15 (PLD/mixed-NPU/narrow-K) or Step 14 (`Q4_K` head/adaptive `Spec-K`) A/B runs |
| `/tmp/hy4-prefill-slice` | Override chunk slice width live (e.g., `1024` vs default `4096`) |
| `/tmp/hy4-no-step7` | Live fallback to pre-Step-7 kernels & `T=1024` slicing for matched A/B runs |
| `/tmp/hy4-no-step6` / `/tmp/hy4-no-step6-policy` | Disable Step 6 kernels / renewal-reward cutoffs live |
| `/tmp/hy4-no-mixed` / `/tmp/hy4-mixed-debug` | Disable or trace mixed prefill-beside-decode passes |
| `/tmp/hy4-prefill-timing` / `/tmp/hy4-batch-timing` / `/tmp/hy4-ar-profile` | Enable detailed per-stage kernel & RDMA wait profiling |

```text
.
├── README.md                              # English overview, v1.0.1 benchmarks & quickstart
├── README.zh-CN.md                        # 简体中文总览、实测数据与快速上手
├── assets/hy4/                            # SVG hero banner, benchmark charts & topology diagram
├── ops/
│   ├── check-prereqs.sh                   # Preflight check (RDMA, memlock, routes, hashes & weights)
│   ├── env.example.sh                     # Cluster configuration template (copy to ops/env.sh)
│   ├── hy4-tp2.sh                         # Single-rank start / stop / status launcher
│   ├── hy4-watchdog.sh                    # Production watchdog: /ready + wired Rank-1 liveness, maintenance pause
│   ├── start-pair.sh                      # Coordinated dual-host TP2+SP2 startup script
│   └── npu-designs/bfpgemm/               # Prebuilt XDNA2 NPU bfpgemm.xclbin & dispatch runtime
├── benchmarks/
│   ├── verify-harness.py                  # 49 API + multimodal vision regression tests
│   ├── hy4bench.py                        # Prefill / decode / conc / needle / deterministic hash gate
│   ├── mixed-bench.py                     # Interleaved cold prefill + concurrent decoding harness
│   ├── agent-bench.py                     # Multi-turn shared-repo coding agent simulator
│   ├── baseline.py                        # Reproducible 5-row before/after baseline runner
│   └── check_vit_parity.py                # SigLIP ViT numerical oracle (numpy/torch)
├── docs/
│   ├── hy4-flash/OPTIMIZATION.md          # Steps 1–25 roofline, SP2+XDNA2, TTFT, vision UX & speculation timeline (EN)
│   ├── hy4-flash/OPTIMIZATION.zh-CN.md    # Steps 1–25 异构预填、投机解码、视觉 UX 与缓存隔离演进全记录 (ZH)
│   ├── hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.md       # Panoramic ROCm/HIP + XDNA2 operator guide (EN)
│   ├── hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.zh-CN.md # 算子优化思路与内核工程全景指南 (ZH)
│   ├── models/hy4-flash.md                # Model guide & v0.5.3 (b75-step25) summary
│   ├── models/hy4-flash/PORTING.md        # Original geometry, GGUF tensors & porting log
│   └── UPSTREAM-GUFO.md                   # Original upstream Gufo README
└── src/models/hy4_flash/                  # Hy4-Flash engine, TP2+SP2+XDNA2 pipeline & ROCm/HIP kernels
```

</details>

---

## Related Projects & Attribution

- **Upstream Engine**: Built atop [Gufo](https://github.com/gufo-org/gufo) (`MIT`), the vertical inference engine for AMD Strix Halo.
- **Dual-Box RDMA Prerequisite**: [`kaka86mm/gufo-tp2-tb4-rdma`](https://github.com/kaka86mm/gufo-tp2-tb4-rdma) — USB4/TB4 RDMA bringup across Strix Halo hosts.
- **Sibling Strix Halo TP2 Port**: [`kaka86mm/gufo-tp2-mimo26`](https://github.com/kaka86mm/gufo-tp2-mimo26) & [`kaka86mm/gufo-mimo26`](https://github.com/kaka86mm/gufo-mimo26).
- **Model Weights**: Tencent Hunyuan [`tencent/Hy4-flash`](https://huggingface.co/tencent/Hy4-flash) and quantized GGUF [`AngelSlim/Hy4-flash-GGUF`](https://huggingface.co/AngelSlim/Hy4-flash-GGUF).

## License

All engine source code, ROCm/HIP kernels, deployment scripts, and benchmarks in this repository are released under the **[MIT License](LICENSE)**, matching upstream Gufo. The Hy4-Flash model weights retain Tencent's original licensing terms.
