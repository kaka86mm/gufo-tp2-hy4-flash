# Hy4-Flash

> **Release `v0.7.0` (`b82-step29`):** See the repository [README](../../README.md) ([简体中文](../../README.zh-CN.md)), [OPTIMIZATION.md](../hy4-flash/OPTIMIZATION.md), and the [Panoramic Operator & Kernel Guide](../hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.md) ([简体中文](../hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.zh-CN.md)) for the full heterogeneous `gfx1151` GPU + 88-op XDNA2 NPU TP2+SP2 prefill, dedicated `Q4_K` DFly2 drafter + neuro-symbolic PLD, 100% lossless sampled/constrained speculative decoding, hardware-SDMA cache restore, hand-written ViT WMMA kernels (`320×64` V4 + INT8 overlapped TP2 AllReduce + `256 MiB` embedding LRU + lockstep multi-image DP), 16-thread direct `::pread` weight loader, `mlock`-ed `288 MiB` RDMA chassis, `12 × 512K` fused session pool, and Step 27–28 concurrent TTFT & burst optimizations. **Step 27 (`v0.6.3`, `b79`)** introduces multi-request batched prefill (`kPrefillBatch = 23`, `kVersion = 25`, `Hy4Engine::PrefillBatchMulti`), immediate first-token SSE preview (`PublishImmediateFirstTokenPreview`), lone-token/SRPT scheduling, final-token mixed-pass logits, `64 -> 96`-row chunked `hy4_head_argmax` (`PRIV=0/VSP=0/SSP=0`) with per-session EMA adaptive `K`, `T >= 128` batch FP16 heads, and the long-context batched DFly2 tap fix — cutting concurrent TTFT by **`-58.5% .. -75.7%`** (Steady `C=12` `3,331 -> 811 ms`, 32K Warm Agent `3,960 -> 1,322 ms`, 1K Cold Burst `16,836 -> 6,296 ms`). **Step 28 (`v0.6.4`–`v0.6.5`, `b80`–`b81`)** extends `use_sp2_pipe` into `batch_mode` with tight per-`state_runs` `EnsureIndexerScores` sizing, widens pure-burst `StepPrefillBatch` to `2,048` tok/req / `4,096` total rows, auto-enables burst parallel async L1 RAM restore while fixing upstream TP2 `CreateComponentCacheResourcesForSessions` forwarding (`event_leases` `64 -> 217` on both ranks) and the `hy4_indexer` 96-row guard (`65/65` kernels zero-spill), ships lossless ZLIB V2 vision wire compression (`35.8×–36.0×` with a `48 KiB` incompressible fast probe) + `<= 4,607` elastic single-chunk `2048²` prefill, eliminates every spill in `routed_f16_64`/`routed_f16_wide` (`PRIV=0/VSP=0/SSP=0`), adds native zero-spill `F16` `output.weight`/`draft_head` support (`hy4_f16_to_q8_0` + `F16Stage` WMMA in `hy4_head_argmax`/`hy4_head_top2` + `HeadTop2Supports` safe fallback) and `Q5_K`/`Q6_K`/`Q8_0` routed MoE MMQ fallback (unlocking community `F16`-head `Q4_K_M`/`Q4_K_S`/`Q5_K_M` GGUFs), hardens `RDMA_DEV=auto` paired-rail selection, and keeps `C=2..6` batched mini-tree (`HY4_STEP28_BATCH_TREE=1`) and `Q8_0` MLA KV (`HY4_KV_Q8=1`) strictly opt-in while production stays 100% lossless FP16 (the `v0.7.0` full-protocol harness reports `48/49`, the single miss being a `max_tokens` truncation reproduced byte-identically with `HY4_NO_STEP29=1`). **Step 29 (`v0.7.0`, `b82`)** turns mixed load into a first-class fast path and shrinks every checkpoint: `TextMixedDecode::max_tokens` is packed into `TpInstruction::BatchMember::token` so `PrefillBesideDecode` can draft `1 + k_i` speculative rider rows per decoder (`LookupBatchPld` + DFly2 `DraftBatchNext` inside `kMaxVerifyRows = 96`, live cap `HY4_MIXED_RIDER_K`, default `5`) with `SyncRank0Int` + `SyncBatchSpec` rank-skew repair and exact greedy verification, the scheduler widens `BesideDecodersSlice 512 -> 768` with adaptive `prefer_decode_rounds`, and the new lossless `layout 7` checkpoint (`kCheckpointLayoutFp16Trim = 7`) trims only the SWA window rows (`4,607 -> 512`) while every MLA row stays exact FP16 (`1,152 B/row`) — together moving mixed `4×1024 + 16K cold` prefill by **`+14.9%`** (`782.4–805.3 tok/s`, Gate 3 re-check `831.5`), 4-stream decode by **`+57%..+81%`**, and `~4K` checkpoints from `221.7 MB` to **`88.0 MB`** (**`-60.3%`**). Also in Step 29: `FusedAttentionHy4WmmaV5` (8-VGPR global K/V prefetch + `seg`-major `sVt` staging + unconditional loop-bottom barrier, `VGPR=234/LDS=38,144 B/PRIV=0`, 0-bit diff, `-3.11%`/`-4.21%` E2E TTFT at `2048²`/`3072²`), three zero-spill fused batch-tree kernels (`hy4_mla_prefill_tree_multi_f16[_out_half]`, `hy4_compact_tree_kv_batch_f16`, `hy4_indexer_commit_tree_batch`, `HY4_OPS_OK` 0-bit diff, still opt-in behind `HY4_STEP28_BATCH_TREE=1`), a `2 s -> 15 s` persistence yield window with `3/4 -> 7/8` RAM pressure break-out, and a `!has_grammar` corpus-isolation fix that keeps cross-session n-gram tokens out of grammar-constrained draft trees.

Hy4-Flash (`hy_v4_flash`) is Tencent's sparse mixture-of-experts model: 42 trunk layers plus one MTP layer, latent attention (30 sliding-window + 12 sparse MLA/indexer layers), 512 routed experts of which 16 run per token, and a lookup-table side channel ("Engram") on four layers. It reads text and images and writes text, with a native context of 1,048,576 tokens and four native reasoning modes (`no_think`, `low`, `high`, `max`).

The `Q4_K_M` GGUF is `156.78 GiB` (`92.0 GB` trunk + `63.4 GB` Engram table), so a single 128 GB host cannot hold it alone: Gufo shards it across **two** AMD Strix Halo (Ryzen AI MAX+ 395, `gfx1151` + `RyzenAI-npu5` XDNA2 NPU, ROCm 7.2+) hosts using **TP2 + SP2** tensor/sequence parallelism over USB4/TB4 RDMA (`usb4_rdma0`).

中文文档见 [README.zh-CN.md](../../README.zh-CN.md)、[OPTIMIZATION.zh-CN.md](../hy4-flash/OPTIMIZATION.zh-CN.md) 与 [OPERATOR_OPTIMIZATION_GUIDE.zh-CN.md](../hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.zh-CN.md)。

## Files

| File | Size | Needed for |
| --- | --- | --- |
| `Hy4-flash-Q4_K_M-00001-of-00002.gguf` | 92.0 GB | Trunk weights, MTP head |
| `Hy4-flash-Q4_K_M-00002-of-00002.gguf` | 63.4 GB | `F8_E4M3` Engram table |
| `dfly2.safetensors` | 1.7 GB | Block-diffusion speculative drafter (`model-00148-of-00148.safetensors` from `tencent/Hy4-flash`) |
| `mmproj-Hy4-flash-bf16.gguf` | 1.0 GB | SigLIP ViT vision sidecar |

Place the files on each host's high-speed NVMe and configure paths in [`ops/env.sh`](../../ops/env.example.sh).

The GGUF carries no license field. The weights are Tencent's (`tencent/Hy4-flash`); verify model licensing before redistributing weights. Engine and tooling in this repo are MIT.

## Run

Each host runs one rank. Rank 1 reaches Rank 0's control port over wired Ethernet (`0.3 ms` RTT), while tensor/sequence collectives run over USB4/TB4 RDMA (`usb4_rdma0`). [`ops/start-pair.sh`](../../ops/start-pair.sh) brings up Rank 0, waits until its control port is listening, then launches Rank 1 over SSH.

```sh
cp ops/env.example.sh ops/env.sh   # edit IPs, binary & weight paths once
./ops/start-pair.sh
```

Under the hood, Rank 0 runs (leaving `HY4_BATCH_SPEC_K` unset enables online deterministic EMA adaptive batch `Spec-K`):

```sh
GUFO_NPU_DESIGNS=$PWD/ops/npu-designs \
GUFO_TP_LOAD_GRACE_SECONDS=2 \
HY4_MTP=1 HY4_DFLY_MODEL=/data/hy4/dfly2.safetensors \
HY4_SPEC_K=6 HY4_DRAFT_Q8=1 HY4_Q8_OUTPUT_HEAD=1 HY4_CHUNK_TOKENS=4096 \
./build-hy4-serve/gufo serve --host 0.0.0.0 --port 8080 llm \
  --model /data/hy4/Q4_K_M/Hy4-flash-Q4_K_M-00001-of-00002.gguf \
  --mmproj /data/hy4/mmproj-Hy4-flash-bf16.gguf \
  --vision-max-pixels 16777216 \
  --tp-world-size 2 --tp-rank 0 --tp-bootstrap-host 192.0.2.10 \
  --tp-bootstrap-port 18515 --tp-control-port 18516 --tp-control-token <control-token> \
  --tp-rdma-device usb4_rdma0 --cache-ram-bytes 17179869184 \
  --cache-disk /data/hy4-cache/hy4-cache-r0 \
  --cache-disk-bytes 68719476736 \
  --sessions 12 --context 524288 --think auto --speculative mtp
```

The shipped pool is **twelve** fused sessions (`--sessions 12`), which is what the pool was widened for (`kMaxBatchMembers 8 -> 16`, `kMaxBatchSessions`/`kDflyMaxSessions 6 -> 12`, `batched_multi_token_decode_max_width = 12`); the draft and verify widths follow it. Step 26 toggles (all default-on except the KV format):

| Toggle | Default | Effect |
|---|---|---|
| `HY4_NO_STEP26` (+ `/tmp/hy4-no-step26`) | off | disables the whole step |
| `HY4_NO_STEP26_PLD` | off | disables the `24`-token n-gram bypass |
| `HY4_NO_STEP26_CORPUS` | off | disables the Rank-0 `262,144`-token `SharedNgramCorpus` |
| `HY4_NO_STEP26_WIDETREE` | off | reverts the tree to `12` nodes / `4` frontier |
| `HY4_NO_STEP26_BATCH_PLD` | off | disables Hybrid Batch PLD |
| **`HY4_KV_Q8=1`** (+ `/tmp/hy4-kv-q8`) | **off** | opt-in `Q8_0` MLA KV (layout-6 checkpoints, `5 × 512K` slots, `46/49` harness) |
| `HY4_NO_STEP26_KVQ8` | off | hard-off switch for the Q8 KV path |
| `HY4_NO_STEP27` (+ `_TTFT`, `_MULTIPREFILL`, `_BATCH_PREFILL`, `_MIXED_FINAL`, `_VERIFY96`, `_BATCH_HALF`) | off | disables Step 27 concurrent TTFT / batched prefill / 96-row verify sub-features |
| `HY4_NO_STEP28` (+ `_BATCH_SP2`, `_ELASTIC_CHUNK`, `_VIS_COMP`, `_ASYNC_RESTORE`) | off | disables Step 28 `batch_mode` SP2 / elastic `4,607` vision / ZLIB V2 / burst async restore |
| **`HY4_STEP28_BATCH_TREE=1`** (+ `/tmp/hy4-step28-batch-tree`) | **off** | opt-in `C=2..6` batched mini-tree (default OFF; `-0.9%..-3.9%` net vs linear batch) |
| `HY4_NO_STEP29` (+ `/tmp/hy4-no-step29`) | off | disables the whole Step 29 set |
| `HY4_NO_STEP29_MIXED_SPEC` | off | disables the mixed-load speculative riders (`PrefillBesideDecode` `1 + k_i` drafting) |
| `HY4_NO_STEP29_MIXED_SCHED` (+ `/tmp/hy4-no-step29-mixed-sched`) | off | reverts `BesideDecodersSlice 768 -> 512` and the adaptive `prefer_decode_rounds` |
| `HY4_NO_STEP29_SWA_TRIM` | off | forces checkpoints back to `layout 5` (no SWA window trim) |
| `HY4_NO_STEP29_PERSIST` (+ `/tmp/hy4-persist-yield-ms`) | off | reverts the `15 s` persistence yield to `2 s` |
| `HY4_NO_STEP29_FUSED_TREE` | off | disables the fused batch-tree kernels even when `HY4_STEP28_BATCH_TREE=1` |
| `HY4_NO_STEP29_VIT_V5` | off | reverts ViT attention to `FusedAttentionHy4WmmaV4` (`320×64`) |

Twelve sessions of 512K need the Q8 format to reach five concurrent full-context slots; the lossless FP16 default runs `12 × 48K` in **`~7.6 GiB`** of the `23.4 GB` shared state, which is the shipped production shape. The `16 GiB/rank` L1 RAM prefix checkpoints (compact `64 KiB` block granularity, `54/54` hits under churn) plus `64 GiB/rank` L2 NVMe checkpoints are recovered in **`0.283 s`** (`67.49 GB` / `92,581` entries, `discarded = 0`, exact per-rank `MADV_WILLNEED`) together with `2.00 GiB/rank` of XDNA2 NPU `bfpgemm` weight arena (`88` operators). Step 29 makes the FP16 default itself cheaper to persist: `kCheckpointLayoutFp16Trim = 7` trims only the SWA window rows (`4,607 -> 512`, `rows_per_chunk = 512`) while every MLA row stays exact FP16 (`1,152 B/row`), so the same `~4K` checkpoint shrinks **`221.7 MB -> 88.0 MB`** (**`-60.3%`**) and `~8K`/`~16K`/`~48K` land at **`154.9` / `318.5` / `824.8 MB`** (`-47.5%` / `-30.6%` / `-14.6%`), fitting ~`2.5×` more `4K` sessions into the same `16 GiB` RAM / `64 GiB` NVMe budget. A dual-host cold boot now finishes `load_completed` in **`~60 s`** and reports `READY` in **`64 s`** (`63.85` / `59.91 s` across the two gate boots, with `backing_prepared = 4.00 GiB` pre-committed in `733 / 716 ms` during the idle boot window): the `16`-thread direct `::pread` loader no longer pays `mmap` faults, kernel readahead or TLB shootdowns, and the `288 MiB` fixed RDMA send/recv windows are pre-faulted, `MADV_DONTFORK`-ed and `mlock`-ed before registration (`Locked: 147456 kB × 2` per host, `VmFlags: lo dc`), so memory compaction can never tear a registration down mid-exchange.

## Speed (`v0.7.0` · `b82-step29`, Dual Strix Halo, `gfx1151` GPU + `XDNA2` NPU)

Verified on `v0.6.0`–`v0.7.0` (`--sessions 12`, zero `/tmp/hy4-no-*` flags; Step 27–28 concurrent TTFT & burst metrics from same-boot ABBA on `b79`/`b80`, and Step 29 mixed-load, `layout 7` checkpoint, persistence-yield and vision metrics from same-boot ABBA on `b82-step29`). Greedy decoding (`temperature 0`, `HY4_THINK=off`, trunk `Q4_K_M` 100% untouched, FP16 MLA KV) unless marked sampled or opt-in:

| Workload | Latest Verified (`v0.7.0` · `b82-step29`) | Notes |
| --- | --- | --- |
| **Mixed `4×1024 + 16K cold`** (same-boot ABBA) | prefill **`782.4–805.3 tok/s`** (**`+14.9%`**, `22.7–23.4 s`; Gate 3 re-check **`831.5 tok/s`**, `22.0 s`) + 4-stream decode **`38.5–41.0 tok/s`** (`9.6–10.2`/stream, **`+57% .. +81%`**) | Step 29 Track 1: `24` mixed passes at `rider_toks = 16–24` verified tokens per `~750 ms` pass (`BesideDecodersSlice 512 -> 768` + adaptive `2` decode rounds); baseline `684.2–697.1 tok/s` / `18.7–25.3 tok/s` |
| Greedy decode, `1×4K code 256` / `1×48K code 256` / `1×48K story 256` | **`64.1` / `50.8` / `28.7 tok/s`** | Gate 3 on `v0.7.0`; `50.8 tok/s` at `48K code` is a new all-time high |
| Warm decode aggregate, `12×0` / `12×48K` / `6×48K` distinct seeds | **`301.0`** (`25.1`/stream, `ttft_max = 0.16 s`) / **`220.4`** (`19.0–22.0`/stream, `ttft_max = 0.65 s`) / **`109.7 tok/s`** (`ttft_max = 0.26 s`) | Gate 3 on `v0.7.0`: zero-jitter warm bursts under the Step 29 scheduler |
| **`layout 7` checkpoint payload** | **`88.0 MB`** (`84.0 MiB`) at `~4K` (`4,197` tok) vs `layout 5`'s `221.7 MB` — **`-60.3%`**, `-133.7 MB`/checkpoint; `8K` **`154.9 MB`** (`-47.5%`), `16K` **`318.5 MB`** (`-30.6%`), `32K` **`531.1 MB`**, `48K` **`824.8 MB`** (`-14.6%`) | Step 29 Track 2 (`kCheckpointLayoutFp16Trim = 7`): SWA window rows `4,607 -> 512` (`rows_per_chunk = 512`), every MLA row still exact FP16 (`1,152 B/row`); fits ~`2.5×` more `4K` sessions in `16 GiB` RAM / `64 GiB` NVMe |
| **Persistence yield** (`51,869`-token cold prefill, `4/4 resident=1`) | `2 s` yield mean `1,472.3 tok/s` (`1,497.3` / `1,447.2`, `36.10 s`) -> **`15 s` yield mean `1,512.6 tok/s`** (`1,514.9` / `1,510.3`) | **`+2.74%` mean / `+4.5%` tail protection** (`-1.02 s`, `0.3%` variance, `max_yield = 15,001 ms`), RAM pressure break-out `3/4 -> 7/8` (`87.5%`) |
| **Cold vision TTFT**, `1024²` / `2048²` / `3072²` | `1,216–1,270 ms` / **`4,074.3 ms`** / **`11,778.0 ms`** cold; `917.4` / `2,685.7 ms` LRU hit | `FusedAttentionHy4WmmaV5` (default ON): `2048²` **`-130.7 ms` / `-3.11%`**, `3072²` **`-517.8 ms` / `-4.21%`** vs V4 (`8/8 clean=True`, `ans='Green'`) |
| **Steady `C=12` TTFT** (`~62 in / 256 out`) | **`811 ms`** P50 (`-75.7%` / `4.11×`), Agg **`141.5 tok/s`** (`+9.3%`) | Step 27 `PublishImmediateFirstTokenPreview` + `StepPrefillBatch` (`b79` ABBA vs `3,331 ms`) |
| **32K Warm Agent `C=12` TTFT** | **`1,372.7 ms`** P50 / **`1,376.0 ms`** P95 (`-20.4%` on top of Step 27 `-66.6%`) | Step 28 burst async RAM restore (`event_leases=217`) + `batch_mode` SP2 (`b80` ABBA vs `1,724.0 ms`) |
| **1K Cold Burst `C=12`** | P50 **`5,039.5 ms`** (`-8.1%`), **P95 `8,244.2 ms`** (`-27.1%` / `-3.06 s`), Agg **`64.2 tok/s`** (`+14.2%`) | Step 28 `4K` pure-burst coalescing + `batch_mode` SP2 (`b80` ABBA on top of Step 27 `-62.6%`) |
| **Mixed `4× Inter + 1× 16K Cold`** | 16K **`18,834.9 ms`** (`-9.4%`), Inter P50 **`336.2 ms`** (`-10.1%`), **ITL P95 `619.0 ms`** (`-9.4%`) | Step 28 `batch_mode` SP2 on `PrefillBesideDecode` (`b80` ABBA on top of Step 27 `-58.5%`) |
| **Cold Vision `2048×2048` (single-chunk, ZLIB V2)** | **`4,257.1 ms`** (`-124.7 ms` vs `4,381.8 ms`), `3072²` wire `-74.5 ms` | ZLIB V2 (`35.8×–36.0×` + `48 KiB` fast probe) + elastic `<= 4,607` single-chunk (`match=True`) |
| Cold prefill, `4K` / `16K` | **`1,459.6 tok/s`** (`2.965 s`) / **`1,498.7 tok/s`** (`11.440 s`) | Gate 2 on `v0.7.0`; 88-op XDNA2 NPU offload breaks the GPU-only `118 W` ceiling |
| Cold prefill, `48K` (`50,115` tok) | **`1,515.7 tok/s`** (`33.064 s`) | Gate 2 on `v0.7.0`; Q8 SP2 packing holds `1,539.9 tok/s` when opt-in |
| **`50K` NVMe disk-hit TTFT** (`48K code` / `48K story`) | **`338` / `233 ms`** | Gate 1 run; first-token preview before the blocking L1 capture (Step 25 path, unchanged) |
| **`conc 12` aggregate** | **`385.9 tok/s`** (`32.2`/stream, `ttft_max = 0.09–0.11 s`) | Twelve-session fused pool; Q8 KV is **slower** here (`312.3`) |
| `conc 6` aggregate | **`240.5 tok/s`** (`40.1`/stream) | Short-session saturated pool |
| **`12×48K` aggregate** | **`257.1 tok/s`** (`decode_med 27.4`, `warm_p50 0.77 s`, `itl_p95 109 ms`, `turn_p50 3.6 s`) | `+13.3%` from the `[8] -> [12]` DFly2 metadata widening alone; `~7.6 GiB` of the `23.4 GB` shared state |
| **`6×48K` aggregate** | **`190.1 tok/s`** (`decode_med 41.6`, `warm_p50 0.39 s`, `itl_p95 84 ms`, `turn_p50 2.2 s`) | `+4.2%` over the six-session metadata build |
| **`4K 256` greedy** | **`77.0 tok/s`** cold / **`120.1 tok/s`** corpus-warm | **`+20.5%`** cold against the `63.9 tok/s` baseline; **`2.00×`** once the corpus is warm; exact hash `bde5b43a5e7985b2` |
| **Code-edit** (`temp 0.0` / `temp 0.7`) | **`103.0` / `103.2 tok/s`** | **`+23.6%`** (100% char-identical) / **`+37.8%`** vs `83.3` / `74.9`; `6×` concurrent `136.3–138.0 tok/s` (`+4.5%`) |
| `4K 64` / `48K story` / fresh prose (corpus-warm ABBA) | **`146.2–149.0`** / **`60.1`** / **`35.6 tok/s`** | **`2.71×–2.76×`** / **`2.15×`** / `0` regression (100% char-identical); `4K 64` exact hash `6f6094b2c58153a6` |
| Mixed prefill, `4 dec + 16K` (`T=516`) | **`1,095.3–1,169.3 tok/s`** | Single-pass `T=512..1023` + `512`-row XDNA2 NPU split (`benchmarks/mixed-bench.py`) |
| Sampled (`temp=0.7`, `top_p=0.95`, same-boot ABBA) | **`36.1` / `56.4` / `57.2` / `109.5 tok/s`** (`1×` code / `2×` sampled / `2×` mixed / `6×` sampled) | **`+80% .. +440%`** vs the serial non-speculative fallback; `6×` sampled reaches `94.1%` of greedy (measured on `v0.5.0`, path unchanged) |
| Vision prefill, single `2048×2048` / `3072×3072` (cold ViT, LRU OFF) | **`4,445.8` / `12,319.3 ms`** | INT8 per-group-64 TP2 exchange + `FusedAttentionHy4WmmaV4` (`320×64`): **`-269.2 ms` / `-5.7%`** and **`-1,187.3 ms` / `-8.8%`** E2E TTFT (**`-15.3%`** / **`-16.7%`** ViT encode + RDMA) |
| Vision prefill, `1024×1024` / `2048×2048` (same-boot ABBA, KV cache MISS) | **`962.2` / `2,907.0 ms`** | `256 MiB` embedding LRU: **`-298.1 ms` / `-23.7%`** and **`-2,488.6 ms` / `-46.1%` / `1.86×`**, `exact_match=True` |
| Multi-image vision, `2×1024²` / `1024²+512²` / `2×2048²` (LRU OFF) | **`1,894.5` / `1,391.3` / `8,240.4 ms`** | Lockstep multi-image TP2 data-parallel ViT: **`-14.6%` / `-3.2%` / `-23.5%`**, all `exact_match=True` |
| Mid-T SP2 prefill (`T = 312..872`) | **`-11.3% .. -18.2%` TTFT** | `Step22Sp2MinTokens() = 256`, `sp2_align = 16` |
| Dual-host cold boot | **`READY 65–70 s`** on `v0.7.0` (Rank 0 weights `16.10 s` / `2,991 MiB/s`); earlier `~60 s` (`63.85` / `59.91 s`) | `backing_prepared = 4.00 GiB` (`733 / 716 ms`); 16-thread direct `::pread` loader + pre-faulted `mlock`-ed RDMA chassis (`Locked: 147456 kB × 2`, `swa_window=512 swa_trim=1`) |
| L2 NVMe cache recovery (`67.49 GB`, `92,581` entries) | **`283 ms`** | `entries.meta` + 16-thread `OpenAt` + exact `SendHello`, `discarded = 0` |
| API + multimodal regression | **`48/49 PASS` in `68.8 s`** (`v0.7.0`; `49/49` on `b80` `61.8 s` / `b81` `65.5 s`) | 30 text/tool/strict-JSON + 19 multimodal checks, plus `4/4` exact greedy hashes; the single `tools multi-turn roundtrip` miss is byte-identical to `HY4_NO_STEP29=1` (`max_tokens=512` falls 4 tokens short of `"24°C"`, clean at `600`) |
| Idle power (both hosts) | **`13.08 W`** / **`16.02 W`** settled on `v0.7.0` (earlier `14.26` / `15.15 W`) | Zero GPU page faults, zero toggle flips, watchdog active |
| **Opt-in `HY4_KV_Q8=1`** (`Q8_0` MLA KV, layout 6) | `12×48K` **`259.6 tok/s`**; `50K` disk-restore TTFT **`183.0 ms`** (`172.6 ms` restore); `512K` slots **`5`** (was `3`); `50K` checkpoints **`-47.0%`** (`999 -> 529.3 MB`) | **Not the default**: `46/49` harness (`'Red' -> 'Rust'` on burnt-orange BMP/GIF, strict-`json_schema` reasoning `673 -> 978..1,130` chars, non-SP2 `mixed-bench` `-20%`) and slower at `conc 12` (`312.3` vs `385.9`) |

Greedy hashes stay bit-exact (`6f6094b2c58153a6`, `bde5b43a5e7985b2`, plus the `b5b55958bb9d84e9` / `f666668cbdeaa821` disk-restore pair), the sampled sampler is unbiased across 30 trials, and the ViT parity oracle scores `cos = 0.9999676–0.9999971` with 0 NaNs (`rel_l2 = 7.88e-3` at `1024²`, `8.11e-3` at `2048²`). Losslessness is unchanged along every Step 26 path that ships by default: the Step 25 TP2 split keeps `hidden` bit-identical (commutative FP32 reduction of BF16 halves), Track 2's wide tree / PLD / corpus is verification-only so all exact hashes hold, and the Step 26 INT8 ViT exchange is strictly commutative (`MaterializeFp32` defeats `-ffast-math` contraction, 0-bit-diff between ranks) with a `2048²` invoice OCR check at 100% exact extraction. Earlier-checkpoint numbers are recorded in [OPTIMIZATION.md](../hy4-flash/OPTIMIZATION.md).

**Five-gate summary (`v0.7.0` · `b82-step29`, `--sessions 12`, zero `/tmp/hy4-no-*` flags):**

| Gate | `v0.7.0` Result | Notes |
| --- | --- | --- |
| Cold boot | **`READY 65–70 s`** | Rank 0 weights `16.10 s` / `2,991 MiB/s`, `swa_window=512 swa_trim=1`, zero stray `/tmp` flags |
| Gate 1 — quality & hashes | **`4/4` canonical greedy hashes BIT-EXACT**: `6f6094b2c58153a6` (cold `58.0 tok/s` / `layout 7` cached `152.9 tok/s`, `16 ms` TTFT) and `bde5b43a5e7985b2` (cold `76.6` / cached `140.5 tok/s`, `19 ms` TTFT) | FP16 MLA KV default, `layout 7` SWA trim lossless; trunk `Q4_K_M` untouched; strict `json_schema` passes after the `!has_grammar` corpus-isolation fix |
| Gate 2 — full-protocol regression | **`48/49 PASS` in `68.8 s`** | The one miss (`tools multi-turn roundtrip`) is byte-identical with `HY4_NO_STEP29=1` — it hits `max_tokens=512` four tokens short of `"24°C"` and finishes cleanly at `555` tokens with `600`; unit tests `sched_policy_test`, `tp_executor_test`, `hy4_ops_test` (`HY4_OPS_OK`), `hy4_vision_check` (`0-bit diff`) and the Step 29 scheduler tests all PASS |
| Gate 3 — cold prefill & decode | `4K` **`1,459.6`** (`2.965 s`), `16K` **`1,498.7`** (`11.440 s`), `48K` **`1,515.7 tok/s`** (`33.064 s`); decode `1×4K code 256` **`64.1`**, `1×48K code 256` **`50.8`**, `1×48K story 256` `28.7 tok/s`; warm `12×0` **`301.0`**, `12×48K` **`220.4`**, `6×48K` seeds `109.7 tok/s` | Mixed `4×1024 + 16K cold` runs `782.4–831.5 tok/s` prefill beside `38.5–41.0 tok/s` 4-stream decode (`9.6–10.2`/stream) |
| Gate 4 — vision | `1024²` `1,216–1,270 ms` cold / `917 ms` LRU hit; `2048²` **`4,074.3 ms`** cold / `2,686 ms` LRU hit; `3072²` **`11,778.0 ms`** cold | `FusedAttentionHy4WmmaV5` (`VGPR=234`, `LDS=38,144 B`, `PRIV=0`) + INT8 per-group-64 TP2 exchange |
| Gate 5 — health & power | `/health` ok, `/ready` ready, watchdog active, settled idle **`13.08 W`** / **`16.02 W`**, `Locked: 147456 kB × 2 (lo dc)` on both ranks, `0` errors on both rank logs | Zero GPU faults and zero `/tmp/hy4-no-*` flags |

See [OPTIMIZATION.md](../hy4-flash/OPTIMIZATION.md), [OPERATOR_OPTIMIZATION_GUIDE.md](../hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.md), and [internal/models/hy4-flash/BENCHMARKS.md](../internal/models/hy4-flash/BENCHMARKS.md) for roofline derivation, ablation controls, and earlier checkpoints.

## Images

Gufo discovers the sidecar next to the model or accepts `--mmproj PATH`. PNG, JPEG, WebP, BMP, and GIF (first frame) are supported, up to eight images per request (`detail: low` caps the longest edge at 512 px). At one token per 32 × 32 pixels, `--vision-max-pixels 16777216` preserves full 4K detail (16,512 tokens) via bilinear interpolation of SigLIP's 128 × 128 positional grid.

## Tests

```sh
ctest -R "hy4_flash|image_decode|png_decode|openai_chat|json_constraint|tp_executor|tp_peer_store"
```

Against a live TP2 pair, verification scripts live in [`benchmarks/`](../../benchmarks/):
- [`benchmarks/verify-harness.py`](../../benchmarks/verify-harness.py): 49 API checks (30 text/tool/strict-JSON + 19 multimodal image checks) — **`48/49 PASS` in `68.8 s`** on `v0.7.0` (**`49/49`** on `v0.6.0` in `62.4–64.4 s` (`64.0 s` on `v0.5.3`, `75.9 s` on `v0.5.2`, `70.6 s` on `v0.5.1`, `78.0 s` on `v0.5.0`, `2.36×`+ faster than `150.9 s` at `b48`). Run on the shipped default (FP16 MLA KV), so the `HY4_KV_Q8=1` opt-in is the only configuration that reports `46/49`.
- [`benchmarks/hy4bench.py`](../../benchmarks/hy4bench.py): deterministic greedy text gate (`sha256=6f6094b2c58153a6`), prefill/decode/conc/needle suites.
- [`benchmarks/agent-bench.py`](../../benchmarks/agent-bench.py): multi-turn shared-repository coding agent benchmarks.
- [`benchmarks/mixed-bench.py`](../../benchmarks/mixed-bench.py): interleaved cold prefill + concurrent decoding (`parallel` / `short` / `suite`) harness.
- [`benchmarks/check_vit_parity.py`](../../benchmarks/check_vit_parity.py): SigLIP ViT parity oracle (`cos = 0.9999676–0.9999971`, `rel_l2 = 7.88e-3` at `1024²` / `8.11e-3` at `2048²` on the `v0.5.1` `FusedAttentionHy4WmmaV3` kernels, 0 NaNs, newline tokens exact; the Step 26 `320×64` `FusedAttentionHy4WmmaV4` is bit-identical to V3 at `cos = 0.9999971`, and a `2048²` invoice OCR pass extracts every field 100% exactly through the INT8 TP2 exchange).

See [`internal/models/hy4-flash/QUALITY.md`](../internal/models/hy4-flash/QUALITY.md) for what these gates cover.

## Architecture & Limits

- Tuned specifically for `Q4_K_M`, 2-host TP2+SP2, and AMD Strix Halo (`gfx1151` + `RyzenAI-npu5` XDNA2 NPU).
- At `118 W` APU sustained socket limit (`sclk = 2,181 MHz`, `35.73 TFLOP/s` FP16 WMMA per rank), GPU-only cold prefill reaches `~2,981 ms / 4,096 tok` (~97% roofline), while heterogeneous 88-operator XDNA2 NPU offload pushes throughput past the GPU-only wall to **`1,515.7 tok/s`** (`48K`, `v0.7.0`; `1,498.7` at `16K`, `1,459.6` at `4K`). The pool itself now runs **twelve** fused sessions: the decode control plane widened to `kMaxBatchMembers 16`, and widening `Hy4DflyMlaMeta` / `Hy4DflySlotMeta` from `[8]` to `[12]` keeps `DflyMlaBlockKernel` (`177/178 VGPR`, `0/0/0` spill) and `dfly_slot_prep_batch_kernel` (`13 VGPR`) fused for all twelve, which alone moved `12×48K` by `+13.3%` and `conc 12` by `+7.1%`. Speculation is now 100% lossless **and** wide: a `24`-token n-gram cap, a `262,144`-token Rank-0 `SharedNgramCorpus`, a `16`-node / `6`-frontier tree, sampled PLD through `SampleVerifier` and Hybrid Batch PLD that skips constrained members (`4K 64` `2.71×–2.76×`, `4K 256` `2.00×`, `48K story` `2.15×`, code-edit `+23.6%` / `+37.8%`, all at exact hashes). Vision prefill is likewise bound by the `BF16` ViT kernels rather than the trunk: after replacing the `hipblasGemmEx` scalar-FMA fallback with `Bf16GemmWmmaHy4` / `FusedAttentionHy4Wmma` and re-tiling attention as `FusedAttentionHy4WmmaV3` (`256×64`, `18.1–19.0 TFLOPS`, `1.60×` over the `64×64` V2 kernel and `2.34×` over the scalar fallback, total ViT kernel time `2,522 ms` at `2048²`), `v0.5.2` stops paying it at all for a repeated image: the `256 MiB` embedding LRU puts a hit at `1.3–5.2 ms` with 0 GPU launches, and a two-image request splits its encodes across the two ranks (lockstep even/odd split with `<= 24 MiB` RDMA chunks). `v0.5.3` adds the shape that data parallelism cannot split — a **single** large image — by sharding each of the 27 ViT layers across both ranks (`8` attention heads/rank, a `2160 + 2144` 16-aligned FFN split, an 8-byte lockstep cache decision and a commutative BF16 AllReduce): `-13.5%` E2E TTFT at `2048²`, `-21.2%` at `3072²`, and exactly `0.0%` below the `8192`-patch gate. `v0.6.0` then compresses that exchange itself — per-group-64 symmetric INT8 (`1,232 B/patch`, `-46.5%`) behind a two-half overlapped `StartPartial`/`FinishPartial`, plus the `320×64` `FusedAttentionHy4WmmaV4` (`217 VGPR`, `LDS = 38,144 B`, `SCR = 0`, `7.9–8.1%` faster, bit-identical) — for `-5.7%` / `-8.8%` E2E at `2048²` / `3072²`. A `2×` `sP` double-buffered V3.5 attention (`LDS = 47,616 B`, `SCR = 0`), `POSIX_FADV_RANDOM` on the cold-boot reader, greedy adaptive `Spec-K` (`-1.0%`, plus a greedy-hash rebase across the verify `T` regime), a runtime `GrowAhead(2 GiB)` beside live `48K` prefill (`-34%`), the `256×64` and `128×64` ViT attention V4 candidates (`+2.1%` / `+4.9%`, both beaten by `320×64`), and `Q8_0` MLA KV as a **default** (`46/49`, slower at `conc 12`) were all measured and rejected.
- See [`hy4-flash/PORTING.md`](hy4-flash/PORTING.md), [`internal/models/hy4-flash/EXPERIMENTS.md`](../internal/models/hy4-flash/EXPERIMENTS.md), [OPTIMIZATION.md](../hy4-flash/OPTIMIZATION.md), and [OPERATOR_OPTIMIZATION_GUIDE.md](../hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.md) for geometry, zero-spill ELF register audits, and rejected experiments.
