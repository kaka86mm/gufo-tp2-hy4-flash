<p align="center">
  <img src="assets/hy4/hero-banner.svg" alt="gufo-tp2-hy4-flash — Hy4-Flash TP2+SP2 on Dual AMD Strix Halo" width="100%"/>
</p>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md"><strong>简体中文</strong></a>
</p>

<p align="center">
  <a href="https://github.com/kaka86mm/gufo-tp2-hy4-flash/releases"><img alt="Release" src="https://img.shields.io/github/v/release/kaka86mm/gufo-tp2-hy4-flash?style=flat-square&amp;label=release&amp;labelColor=0f172a&amp;color=10b981"/></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-MIT-38bdf8?style=flat-square&amp;labelColor=0f172a"/></a>
  <img alt="Hardware" src="https://img.shields.io/badge/hardware-2x%20Ryzen%20AI%20Max%2B%20395%20(256GB)-a78bfa?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="ROCm" src="https://img.shields.io/badge/ROCm-7.2.4%20%7C%20gfx1151-fbbf24?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Interconnect" src="https://img.shields.io/badge/interconnect-USB4%2FTB4%20RDMA-22d3ee?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Context" src="https://img.shields.io/badge/context-6%20%C3%97%20512K%20tokens-6366f1?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Verification" src="https://img.shields.io/badge/gates-49%2F49%20PASS%20%7C%20bit--exact-34d399?style=flat-square&amp;labelColor=0f172a"/>
</p>

<p align="center">
  Production <b>TP2 + SP2 + XDNA2 NPU</b> heterogeneous inference port and full-stack <code>gfx1151</code> kernel suite for <b>Tencent Hy4-Flash</b> (<code>156.8 GiB Q4_K_M</code>) across two <b>AMD Strix Halo</b> workstations over USB4/TB4 RDMA.<br/>
  Built on <a href="https://github.com/gufo-org/gufo">Gufo</a> (MIT) with <code>6 × 512K</code> concurrent sessions, 88-operator 50-TOPS XDNA2 NPU offload, 4-gear native reasoning (<code>no_think / low / high / max</code>), WMMA-accelerated 4K SigLIP vision with a <b>256 MiB cross-request image-embedding LRU</b> and <b>lockstep multi-image TP2 data-parallel ViT</b>, Top-2 DFly2 tree + <b>100% lossless sampled / batched / grammar speculative decoding</b>, and tiered L1 RAM (<code>64 KiB</code> blocks) + SDMA-restored L2 NVMe prefix caching.
</p>

---

## Why Dual Strix Halo + Why This Repo

- **Too large for one box, fast across two**: Hy4-Flash `Q4_K_M` weights span **`156.79 GiB`** (`92.0 GB` trunk + MTP head + `63.36 GB` `F8_E4M3` Engram lookup table), plus `1.7 GB` DFly2 drafter, `1.0 GB` SigLIP vision sidecar, and `~40 GB` for `6 × 512K` KV/indexer state. Splitting across two 128 GB Strix Halo hosts gives **`256 GB`** unified LPDDR5X and leaves **`16 GiB/rank`** for instant L1 RAM prefix checkpoints.
- **Heterogeneous GPU + XDNA2 NPU Cold & Mixed Prefill (`1,481 tok/s` cold 48K, `1,249 tok/s` mixed, `b74-step24-ux-vmm-vit`)**: Breaks past the GPU-only `118 W` socket ceiling (`~1,385 tok/s`) by uploading an **88-operator `2.00 GiB` Tier-0 arena** (`42` `attn_gate` + `4` `engram_kv` + `42` `wo`) onto each host's **50-TOPS XDNA2 NPU** (`RyzenAI-npu5`) alongside TP2+SP2 (`[0..2047]` | `[2048..4095]`), now on an all-zero-spill kernel stack (all `144` `split_gemv` variants `0` SGPR spill, `prune_thin` VGPR `213 -> 70/74`, register-direct `MlaPrefillFastKernel` across all `12` MLA + `30` SWA layers), plus mid-`T` SP2 (`T >= 256`, `16`-row balanced split), input-space Engram Reduce-Scatter (`10×` less RDMA traffic) and single-pass `T=512..1023` mixed prefill + `512`-row XDNA2 NPU offload — sustaining **`1,436.9 tok/s`** (`16K`, `1.67×` vs `b48`), **`1,481.1 tok/s`** (`48K`, `1.87×`, all-time peak `1,526.0 tok/s` in `v0.5.1`), and **`1,249.2 tok/s`** (`4 dec + 16K` mixed, **`+64%`** vs `b48`).
- **Vision UX: `256 MiB` Cross-Request Embedding LRU (`-46.1%` @ `2048²`) & Lockstep Multi-Image TP2 Data-Parallel ViT (`-23.5%`)**: A SHA-256 image-embedding LRU (decoupled from the KV prefix cache, keyed by `(width, height, pixel_bytes, output_width, kernel_flags)`) turns a repeat image into `1.3–5.2 ms` and **0 GPU launches** — same-boot ABBA with KV prefix cache **MISS** takes `2048×2048` **`5,395.7 -> 2,907.0 ms`** (**`-2,488.6 ms` / `-46.1%`** / `1.86×`) and `1024×1024` **`1,260.3 -> 962.2 ms`** (**`-23.7%`**), both `exact_match=True`. `EncodeImagesDataParallel` additionally splits a multi-image request across both ranks (Rank 0 even image, Rank 1 odd image, zero-padded chunked `ExchangePartial` + dual-rank LRU population), cutting cold `2 × 2048×2048` (`8,320` tok, 2 chunks) **`10,767.3 -> 8,240.4 ms`** (**`-23.5%`**), `2 × 1024×1024` **`2,217.7 -> 1,894.5 ms`** (**`-14.6%`**) and asymmetric `1024×1024 + 512×512` **`1,437.4 -> 1,391.3 ms`** (`-3.2%`); a `16,384`-patch vision workspace pool (`8192 -> 16384`) removes `6×` `hipMalloc`/`hipFree` + sync H2D per `2048²` image.
- **Chassis P0 (`MapFixedBuffer()`) & Upstream VMM/Cache UX (`#1363` + `#1894` + `#1938`)**: The `288 MiB` fixed RDMA send/recv windows (`0x6000_0000_0000..0x6000_1200_0000`) are `memset` pre-faulted, `MADV_DONTFORK`-marked and best-effort `mlock()`ed **before** `hipHostRegister(Mapped)` — both ranks report `Locked: 147456 kB × 2` (`VmFlags: lo dc`) and **0 GPU page faults** even across `1.76 s` / `0.89 s` memory compaction spikes. Upstream `#1363` makes `PagePool` watch `workingset_refault_file` (60 s reclaim brake, return surplus pages above `kHighPages`, `2× HostFreeFloorBytes()` for warm-up pages), `#1894` adds a mutex-protected underflow-safe `HostReserve`, and `#1938` gives `RetentionPolicy` `turn_reused` / `frontier_used` + a 6-tuple `PressureOrder` so resumed deep multi-turn conversations and recently restored retry copies outrank new short checkpoints under RAM pressure (`sizeof(RetentionPolicy)` still `11,392 B`).
- **100% Lossless Sampled, Batched & Grammar Speculation (`+80% .. +440%`)**: Full-config true batched decode and speculative decoding stay 100% mathematically lossless for **sampled (`temperature > 0`, `top_p`), penalized, constrained (`tools` / `json_schema` + reasoning), `reasoning_budget` and `logprobs`** requests — a Rank 0 authoritative `SampleVerifier` (+ temporary `SamplerState`) broadcasts 3 floats per session so Rank 1 skips the `394 MB` target head, eliminating the serial non-speculative fallback. Same-boot ABBA at `temp=0.7, top_p=0.95`: **`20.1 -> 36.1 tok/s`** (`1× code`, **`+80%`**), **`20.3 -> 56.4 tok/s`** (`2× sampled`, **`+178%`**), **`26.9 -> 57.2 tok/s`** (`2× mixed`, **`+113%`**) and **`20.3 -> 109.5 tok/s`** (`6× sampled`, **`+440%`**, 30-trial distribution unbiased); grammar forced-prefix speculation (`JsonConstraint::ForcedPrefix` + Viterbi DP + `DraftGrammarTokens`) adds **`+5.0%`** greedy / **`+6.1%`** sampled / **`+9.9%`** `4×` batch on strict `json_schema`, and the online EMA `Spec-K` controller plus lock-free `2 ms`-spin RDMA hold **`153.4 tok/s`** aggregate on `6×48K` shared-repo agents (**`2.60×`** vs `b48`).
- **ViT WMMA V3 + Vision Embed LRU, `0.10 s` Warm TTFT & `60.7 s` Cold Boot**: The `1024×1024`/`2048×2048` SigLIP ViT runs a zero-spill `Bf16GemmWmmaHy4` (`128×128×32`, `VGPR=138`, `LDS=20480 B`, `SCR=VSP=SSP=0`) plus `FusedAttentionHy4WmmaV3` (`256×64`, `512` threads / 16 waves, QK scores in VGPRs, `Exp2Fast`, wave-private `sP[16][16][24]`, zero `p_lds.f32`/`stats` LDS, `2` barriers per K-tile, `VGPR=242` / `LDS=35,072 B` / `SCR=VSP=SSP=0`) instead of ROCm 7.2.4's silently scalar-FMA `hipblasGemmEx` — `2048²` attention **`1,756.7–1,759.3 ms`** (`19.0 TFLOPS`, `1.60×` vs V2, `2.34×` vs scalar), total `2048²` ViT kernel time **`7,774.2 -> 2,522 ms`** (**`3.08×`** vs `b71`), end-to-end vision TTFT **`2,214.6 -> 1,323.8 ms`** (`-40.2%`) and **`10,835.2 -> 5,604.4 ms`** (`-48.3%` / `-5,231 ms`, `100%` identical outputs, `cos=0.9999676` / `0` NaN). Mid-`T` SP2 removes the `T = 256..1023` TTFT cliff (`-11.3% .. -18.2%`), `64 KiB` L1 RAM blocks + lendable `backing=state_pages` (`15.86 GiB`/rank) + hardware SDMA `restore_beside_decode` cut the concurrent `49K` NVMe restore decode stall **`371.4 -> 155.0 ms`** (`-58.3%`; cold `-96.6%` / `30×`), and the `16`-thread direct `::pread` `FastUploadPool` (+ `POSIX_FADV_DONTNEED` eviction) brings dual-host cold boot to **`59.3–61.7 s`** (`5.5×–5.7×`, `READY` in `63–65 s`) with `67.62 GB` (`92,943` entries) L2 recovery in **`0.285 s`**; Step 24 adds a `16,384`-patch workspace pool and a per-worker `FastUploadPool` scratch (~`7,200` fewer `mmap`/`munmap` pairs per boot), keeping boot at **`60.73 s`** (`READY` in `65 s`, L2 recovery `0.272 s` for `67.52 GB` / `93,903` entries) with `288 MiB` RDMA `mlock`ed and **0 GPU page faults**.
- **Zero-guess reproducibility**: Every benchmark row is backed by [`benchmarks/`](benchmarks/) harnesses, prebuilt XDNA2 `bfpgemm` NPU binaries in [`ops/npu-designs/`](ops/npu-designs/), deterministic greedy parity (`sha256=6f6094b2c58153a6`, `4/4` hashes bit-exact), ViT numerical parity (`cos=0.9999625–0.9999697`, `0` NaNs), and **`49/49 PASS`** API + multimodal regression checks in **`75.9 s`** (`2.0×` faster than `b48`, including 8-image data-parallel, `2048²`, `3072²` and the same-size anti-stale check).

---

## Measured Performance (`v0.5.2` · `b74-step24-ux-vmm-vit`)

<p align="center">
  <img src="assets/hy4/bench-en.svg" alt="Hy4-Flash TP2+SP2+XDNA2 Measured Benchmark Comparison" width="100%"/>
</p>

> [!NOTE]
> **Testbed & Methodology**: 2× AMD Ryzen AI MAX+ 395 (`40 CUs / gfx1151` + `RyzenAI-npu5` XDNA2 NPU per rank, 128 GB unified LPDDR5X, Ubuntu Linux, ROCm 7.2.4, XRT) linked by 2× USB4/TB4 RDMA (`usb4_rdma0`, 4-rail write striping `~2.8–3.0 GB/s`) + 1GbE wired control (`0.3 ms` RTT). Weights: `AngelSlim/Hy4-flash-GGUF` `Q4_K_M` (**100% untouched**), `--sessions 6 --context 524288`, `HY4_THINK=off`, `16 GiB/rank` L1 RAM + `64 GiB/rank` L2 NVMe cache. All timings are client wall-clock against `http://127.0.0.1:8080/v1`; same-boot ABBA pairs are used for every A/B row.

### 1. End-to-End Serving Benchmarks

| Workload | Specification | Initial Port (`b48` / `OFF`) | `v0.4.0` (`b64-step15`) | **`v0.5.2` (`b74-step24`)** | Speedup vs `b48` | Verification / Command |
|---|---|---:|---:|---:|---:|---|
| **Cold Prefill `16K`** | `15,738` tok (`HY4_CACHE_PROMPT=off`) | `859 t/s` | `1,458.3 t/s` | **`1,436.9 t/s`** | **`1.67×`** | GPU + 88-op XDNA2 NPU · `hy4bench.py prefill 16000` |
| **Cold Prefill `48K`** | `49,115` tok (`HY4_CACHE_PROMPT=off`) | `792 t/s` | `1,451.5 t/s` | **`1,481.1 t/s` (peak `1,526.0` in `v0.5.1`)** | **`1.87×`** | Zero-spill `split_gemv` + `prune_thin` · `hy4bench.py prefill 48000` |
| **Mixed `4 dec + 16K`** | `T=516` single-pass + `512`-row NPU | `759.8 t/s` | `1,109.6 t/s` (`15.8 s`) | **`1,249.2 t/s` (`14.3 s`)** | **`+64%`** | `mixed-bench.py parallel 4 128 16000` |
| **Mid-`T` Cold Text TTFT** | `T=256..1023` (`312` / `452` / `592` / `872` tok) | — | `508.8` / `591.1` / `709.7` / `902.5 ms` | **`431.7` / `483.8` / `629.7` / `755.4 ms`** (unchanged) | **`-11.3% .. -18.2%`** | Mid-`T` SP2 `T >= 256` (`16`-row balanced split) |
| **Vision End-to-End TTFT** | single `1024×1024` (`1,085` tok) / `2048×2048` (`4,189` tok) | — | `2,099.3` / `10,692.7 ms` | **`962.2` / `2,907.0 ms`** (embed LRU hit) | **`-23.7%` / `-46.1%`** | vs LRU-OFF `1,260.3` / `5,395.7 ms` · 256 MiB SHA-256 embedding LRU (`1.3–5.2 ms`, `0` GPU launches) |
| **Multi-Image Vision TTFT** | `2 × 1024×1024` / `2 × 2048×2048` (`8,320` tok, 2 chunks) / asym `1024² + 512²` | — | — | **`1,894.5` / `8,240.4` / `1,391.3 ms`** | **`-14.6%` / `-23.5%` / `-3.2%`** | vs LRU-OFF `2,217.7` / `10,767.3` / `1,437.4 ms` · `EncodeImagesDataParallel` lockstep TP2 DP ViT |
| **`1×4K` Greedy Code** | `4,350` tok prompt, `256` / `64` tok | `42.0 tok/s` | `60.0 tok/s` | **`63.2 tok/s`** | **`+50%`** | 4/4 bit-exact `6f6094b2c58153a6` / `bde5b43a5e7985b2` / `b5b55958bb9d84e9` / `f666668cbdeaa821` |
| **`1×48K` Microbench** | `256` tok greedy `code` (`hy4bench`) | `40.8 tok/s` | `48.0 tok/s` | **`49.1 tok/s` `code` / `28.8` `story`** (both all-time highs) | **`+20%`** | `hy4bench.py decode 256 48000 code` |
| **Warm `48K` Cache Restore** | L1 RAM hit / L2 NVMe disk restore | `1.61 s` (`warm p50`) | `1.54–3.96 s` (disk, pre-Step-22) | **`0.10–0.11 s` RAM · `0.513–0.695 s` disk** (unchanged) | **`14.6×` RAM / `3–6×` disk** | `64 KiB` L1 blocks + async backing growth (`await_capture` before `kStash`) |
| **Sampled Traffic** (`temp=0.7, top_p=0.95`) | `1× code` / `2× sampled` / `6× sampled` | — | `20.1` / `20.3` / `20.3 tok/s` (serial fallback) | **`36.1–36.7` / `56.4` / `109.5 tok/s`** (unchanged) | **`+80%` / `+178%` / `+440%`** | Rank-0 `SampleVerifier` (3 floats/session, lossless) |
| **`6×0` Saturated `code`** | `6 × 0` tok prompt, `256` tok greedy `code` | — | `195.1 tok/s` | **`232.1 tok/s` (`38.7`/stream)** | **`+19%`** | Grammar forced-prefix + SWA dead-row trim + lock-free RDMA |
| **`6×48K` Shared-Repo Agents** | `turns 48000 3 128 6 --shared` | `58.9 tok/s` | `135.0–136.4 tok/s` | **`153.4 tok/s` aggregate · `32.1 tok/s` per-stream** | **`2.60×` / `2.61×`** | `warm_p50=0.46 s`, `turn_p50=2.9 s`, `itl_p95=85 ms`, `100%` L1 RAM hit |
| **Concurrent `49K` NVMe Restore** | Max decode stall (warm / cold NVMe) | — | `371.4 ms` (`4,951 ms` cold, pre-SDMA) | **`155.0 ms` (`-58.3%`); cold `168.2 ms`** (unchanged) | **`-58.3%` / `-96.6%` (`30×`)** | SDMA `restore_beside_decode` + async `kLoadStashed`/`kValidate` |
| **Dual-Host Cold Boot** | Weights + `67.52 GB` L2 recovery | `143–420 s` (L2 boot) | `339.6 s` (pre-Step-21) | **`60.73 s` (`READY` in `65 s`)** | **`5.6×` vs `339.6 s`** | `FastUploadPool` direct `::pread` + per-worker scratch + `POSIX_FADV_DONTNEED` · L2 `93,903` entries in `0.272 s` |
| **Settled Idle Power** | Idle PPT after 10 min quiet (both ranks) | `~15–16 W` | `15–16 W` | **`13.02 W` / `14.09 W`** (all-time low) | **`-15%`** | `288 MiB` RDMA `mlock`ed (`lo dc`), `0` GPU page faults |
| **Quality & Parity Gates** | API + Vision + Greedy + ViT | `49/49` (`150.9 s`) | `49/49` (`120.6 s`) | **`49/49 PASS` (`75.9 s`)** | **`-50%`** | `sha256=6f6094b2c58153a6` · ViT `cos=0.9999625–0.9999697` · 8-image DP + `3072²` + anti-stale |

### 2. What Shipped in Steps 16–24 (`b65..b74`, all 100% lossless / bit-exact)

- **`b65` zero-spill kernels**: all `144` `split_gemv` variants `0` SGPR spill, `prune_thin` VGPR `213 -> 70/74` (saves `24` memsets), register-direct `MlaPrefillFastKernel` on all `12` MLA + `30` SWA layers (`grid.y = 8/4/2` head-dim split), FP16 attention output for `T=2..64` feeding `wv_b`, fused `hy4_kv_store_ring_f16_multi` + single `BatchKvTables` upload (saves `210` launches & `30+` H2D copies/step), and `hy4_f16_dense_triple` down to `T >= 9`.
- **`b66` compact cache**: `64 KiB` L1 RAM blocks (down from `1.125 MiB`; `52K` checkpoint `2.93 GB -> 1.06 GB`), lendable `backing=state_pages` (`15.86 GiB` usable/rank), in-flight prompt/frontier capture coalescing, `Persist` exact dedup + adaptive `2000 ms` yield, and Rank 1 `TpPeerStore` unlocked `Unlink` / batched `files.idx` / foreground `Load()` priority / `O(1)` dual-LRU / `sync_file_range` + deferred `DONTNEED` (`100%` L1 RAM hit under heavy churn).
- **`b67` lossless sampled spec**: true batched decode + speculation for sampled / penalized / constrained / `reasoning_budget` / `logprobs` traffic (see the `+80%..+440%` rows above), 30-trial distribution unbiased.
- **`b68` upstream P0/P2**: `RemapBarrier` / `DeviceWorkScope` / `FlushTranslations` eliminate the `gfx1151` + Linux 7.0 `PERMISSION_FAULTS: 0x5`, `ScratchArena::MapRun` & `PagePool::Run` fixes, fast-lane `/health` & `/ready` (`p50=0.33 ms` under load), HTTP/WebSocket hardening, JSON Schema `$ref`/`anyOf`/`oneOf` memoization, SSE `AppendEscapedJson`, `cache_capture: false`, Anthropic tool delta & default model fallback, and Rank 0 `DiskStore` `O(1)` + `syncfs(2)`.
- **`b69` P1 performance**: grammar forced-prefix speculation (`+5.0%` greedy / `+6.1%` sampled / `+9.9%` `4×` batch), hardware SDMA `restore_beside_decode` (`HsaCopyEngine`) + TP2 fully async `kLoadStashed`/`kValidate` + SWA dead-row trimming (concurrent `49K` restore stall `371.4 -> 155.0 ms`, cold `4,951 -> 168.2 ms`).
- **`b70`/`b71` TTFT & boot**: `3.35×` fast parallel cold boot (`FastUploadPool`), vision M-RoPE SP2 prefill + ViT workspace pool (`1024+2K` `+26.2%`), sampled adaptive `Spec-K` (`+4.7–5.1%`, `-44.4%` wasted drafts), lock-free RDMA completion + `2 ms` spin (`warm 6×48K` `+5.8%`, `attn-out` wait `-48.7%`, `latent` peak wait `-87.7%`, `0.0%` idle CPU / `15–16 W` idle PPT), and the production watchdog [`ops/hy4-watchdog.sh`](ops/hy4-watchdog.sh).
- **`b72`**: ViT full WMMA acceleration (`5.56×–6.09×` GEMM, `1.45×–1.54×` attention), mid-`T` SP2 TTFT, async backing growth (`0.513–0.695 s` warm `48K` disk restore), and exact per-rank `MADV_WILLNEED` (`94.6–98.3 s` cold boot, `0.239 s` L2 recovery).
- **`b73`**: `FusedAttentionHy4WmmaV3` (`256×64`, zero `p_lds.f32`/`stats` LDS, `2` barriers per K-tile, `VGPR=242` / `LDS=35,072 B` / `SCR=0`) lifts `2048²` attention to `19.0 TFLOPS` (`1.60×` vs V2, `1,756.7–1,759.3 ms`), cutting `2048²` vision TTFT `6,637.1 -> 5,604.4 ms` (`-15.6%`, `-48.3%` vs OFF) and `1024²` to `1,323.8 ms`; the `16`-thread direct `::pread` `FastUploadPool` (+ `POSIX_FADV_DONTNEED`) drops dual-host cold boot to `59.3–61.7 s` and lifts `48K` cold prefill to `1,526.0 tok/s` (`1,539.9` row peak); `49/49` gates ran in `70.6 s`.
- **`b73` honest rollback**: a mid-`T` small-tile (`16`/`32`-slot) MoE for `T = 65..512` was measured and **rejected** — same-boot ABBA regressed `+2.1%..+12.3%`, because MoE in `T = 72..504` is LPDDR5X expert-weight bandwidth bound and splitting hot experts across more tiles re-reads weights; cleanly reverted.
- **`b74` current HEAD (vision UX)**: a `256 MiB` SHA-256 cross-request image-embedding LRU (keyed by `(width, height, pixel_bytes, output_width, kernel_flags)`, `1.3–5.2 ms` per hit with `0` GPU launches) takes `2048²` TTFT `5,395.7 -> 2,907.0 ms` (`-46.1%` / `1.86×`) and `1024²` `1,260.3 -> 962.2 ms` (`-23.7%`), while `EncodeImagesDataParallel` runs a lockstep TP2 data-parallel ViT (Rank 0 even image, Rank 1 odd image, zero-padded chunked `ExchangePartial` + dual-rank LRU) for `2 × 2048×2048` `10,767.3 -> 8,240.4 ms` (`-23.5%`), `2 × 1024×1024` `2,217.7 -> 1,894.5 ms` (`-14.6%`) and asymmetric `1024² + 512²` `1,437.4 -> 1,391.3 ms` (`-3.2%`); `kWorkspacePoolMaxPatches` `8192 -> 16384` removes `6×` `hipMalloc`/`hipFree` + sync H2D per `2048²` image and `FastUploadPool` per-worker scratch removes ~`7,200` per-chunk `2 MiB` `mmap`/`munmap` pairs.
- **`b74` chassis, upstream VMM & cache UX**: `MapFixedBuffer()` now `memset` pre-faults, `MADV_DONTFORK`s and best-effort `mlock()`s the `288 MiB` fixed RDMA windows before `hipHostRegister(Mapped)` (`Locked: 147456 kB × 2`, `VmFlags: lo dc`, `0` GPU page faults across `1.76 s` / `0.89 s` compaction spikes, settled idle `13.02 W` / `14.09 W`); upstream `#1363` `PagePool` `workingset_refault_file` reclaim brake, `#1894` mutex-protected underflow-safe `HostReserve`, and `#1938` `RetentionPolicy` `turn_reused` / `frontier_used` + 6-tuple `PressureOrder` (`11,392 B` unchanged).
- **`b74` honest rollbacks**: ViT V3.5 (`2× sP` double-buffer, LDS `47,616 B`, `SCR=0`) measured `121.3–124.0 ms` vs V3 `113.9–115.5 ms` (`6–9%` slower) and was rejected, leaving the V3 kernel byte-identical; `POSIX_FADV_RANDOM` on cold-boot `::pread()` disabled async readahead overlap and regressed boot `+9 s` (`70.1 s` vs `60.7 s`), so it was rejected too.

### 3. `118 W` APU Roofline & Heterogeneous GPU + XDNA2 NPU Progression (`4,096` tok / chunk)

Each `4,096`-token prefill chunk executes **`58.1 TFLOP`** of WMMA math per rank (`4.59` proj + `7.88` attn + `16.10` out + `29.0` 512-expert MoE/dense FFN + `0.50` Engram). At the sustained **`118.03 W`** socket wall (`2,181 MHz` = `35.73 TFLOP/s` ideal peak; **`~2,850–2,950 ms`** GPU-only practical floor), `b56-step7` first compressed GPU-only chunk latency by **40%** (`~97%` of the GPU-only roofline), after which **`v0.4.0` (`b64-step15`)** offloaded **`88` `Q8_0` operators (`2.00 GiB` Tier-0 arena)** onto the orthogonal **50-TOPS XDNA2 NPU** (`~2,808 ms/chunk` = **`1,458.3 tok/s`** cold; **`1,109.6 tok/s`** mixed `4 dec + 16K`). **`v0.5.2` (`b74-step24-ux-vmm-vit`)** keeps the same `88`-op split and holds the sustained ceiling at **`1,436.9 tok/s`** (`16K`) / **`1,481.1 tok/s`** (`48K`, all-time peak `1,526.0 tok/s` in `v0.5.1`) with zero-spill (`SGPR = 0` across all `144` `split_gemv` variants) kernels, mid-`T` SP2 and the `256×64` ViT WMMA V3 attention:

| Stage (`4,096` tok eq.) | Baseline `OFF` (`4 × T=1024`) | `b56-step7` GPU-Only (`T=4096`) | **`v0.4.0` GPU + XDNA2 NPU** | Key Mechanism |
|---|---:|---:|---:|---|
| `engram` | `222 ms` | `79.7–84.6 ms` | **`~52–60 ms`** | Input-space FP16 RS (`10×` less RDMA) + async XDNA2 `engram_kv` (`4` layers) |
| `attn.proj` | `588 ms` | `326.8–331.8 ms` | **`326–331 ms`** | SP2 halving + `absorb_q_128x512` single WG + `-O3 -g0` |
| `attn.core` | `672 ms` | `582.6–597.1 ms` | **`580–595 ms`** | `idx.prep 29ms -> 1.0ms`, 2-half `SwaPrefill128`, 32-wave `MlaPrefillFast` |
| `attn.out` | `1,356 ms` | `725.6–730.4 ms` | **`~615–640 ms`** | 84-op XDNA2 `attn_gate + wo` offload + single-pass `wv_b` + 1-launch `hc_step_fused` |
| `ffn` (MoE + Dense) | `2,084 ms` | `1,214.2–1,229.5 ms` | **`~1,175–1,200 ms`** | Asymmetric `GU160` + 2-WG/WGP `DN160` (`168 VGPR`) + `<128,128>` GEMM + `q_lat1` overlap |
| **Chunk Total** | **`~4,940 ms`** | **`2,980.6–3,028.6 ms`** | **`~2,750–2,810 ms`** | **Breaks GPU-only `118 W` ceiling (`1,458 tok/s` cold · `1,110 tok/s` mixed)** |

> [!TIP]
> **Automatic Online Adaptive Speculation & Deep-Dive Guides**: In `v0.5.2`, single-stream requests run Top-2 DFly2 tree speculation (`Q4_K` draft head) + Rank-0 neuro-symbolic PLD + grammar forced-prefix drafting (`63.2 tok/s` `1×4K` code), while `N >= 2` concurrent batches automatically adapt `Spec-K` (`4 -> 3 -> 2 -> 0` with a `1/16` recovery probe, plus an online EMA controller for `uses_random_sampling()`) and Rank 0 verifies every sampled token so speculation stays 100% lossless (**`232.1 tok/s`** `6×0 code`, **`109.5 tok/s`** `6× sampled`, **`153.4 tok/s`** `6×48K` shared-repo agents at `turn_p50=2.9 s` and `itl_p95=85 ms`); `/tmp/hy4-spec-k` and `/tmp/hy4-batch-spec-k` remain available for live overrides. Full kernel & architecture deep dives: [OPTIMIZATION.md](docs/hy4-flash/OPTIMIZATION.md) and the [Panoramic Operator & Kernel Guide](docs/hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.md).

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

1. **Zero-Spill Device Audit**: Audited every active `gfx1151` kernel across all 25 offload bundles (`llvm-objcopy --dump-section=.hip_fatbin` + `llvm-readelf --notes`) — all active prefill, decode, MoE (`GU160`/`DN160-2WG`/`small512` 3-WG/WGP), attention, `Q4_K` draft head, batched DFly2 prep (`9 VGPR`), and XDNA2 NPU bridge kernels satisfy **`vsp = 0, ssp = 0`** and pass `hy4_ops_test` (`HY4_OPS_OK`). Steps 16–24 extend the same audit to all `144` `split_gemv` variants (**`0` SGPR spill**), `prune_thin` (**`VGPR 213 -> 70/74`**), the ViT `Bf16GemmWmmaHy4` (`128×128×32`, `VGPR=138`, `LDS=20480 B`, **`SCR=VSP=SSP=0`**) and the `64×64` `exp2f` `FusedAttentionHy4Wmma` (`VGPR=179`, `LDS=28928 B`) plus the Step-23 `256×64` `FusedAttentionHy4WmmaV3` (`VGPR=242`, `SGPR=23`, `LDS=35,072 B`, **`SCR=VSP=SSP=0`**; all `24/24` Hy4 LLM `.hip.cpp` kernels untouched; Step 24 adds no new device kernel, so the ViT attention binary stays byte-identical). See [OPERATOR_OPTIMIZATION_GUIDE.md](docs/hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.md#11-panoramic-operator-source-reference-table) and [OPTIMIZATION.md](docs/hy4-flash/OPTIMIZATION.md#4-zero-spill-gfx1151-elf-register-audit--precision-guards).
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

Place identical weight files on fast NVMe on both hosts (e.g., `/mnt/data4t/hy4/` on Rank 0 and `/mnt/data1t/hy4/` on Rank 1). Note that `dfly2.safetensors` is `model-00148-of-00148.safetensors` (`1,691,383,434` bytes, `sha256: 9e65e4e7...`) from [`tencent/Hy4-flash`](https://huggingface.co/tencent/Hy4-flash):

```bash
# On both Rank 0 (/mnt/data4t/hy4) and Rank 1 (/mnt/data1t/hy4):
hf download AngelSlim/Hy4-flash-GGUF \
  Hy4-flash-Q4_K_M-00001-of-00002.gguf \
  Hy4-flash-Q4_K_M-00002-of-00002.gguf \
  --local-dir /mnt/data4t/hy4/Q4_K_M

hf download AngelSlim/Hy4-flash-GGUF \
  mmproj-Hy4-flash-bf16.gguf \
  --local-dir /mnt/data4t/hy4

hf download tencent/Hy4-flash \
  model-00148-of-00148.safetensors \
  --local-dir /mnt/data4t/hy4
mv /mnt/data4t/hy4/model-00148-of-00148.safetensors /mnt/data4t/hy4/dfly2.safetensors
```

| Artifact | Size | Role | Source |
|---|---:|---|---|
| `Hy4-flash-Q4_K_M-00001-of-00002.gguf` | `92.0 GB` | Trunk + MTP head | [`AngelSlim/Hy4-flash-GGUF`](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) |
| `Hy4-flash-Q4_K_M-00002-of-00002.gguf` | `63.4 GB` | `F8_E4M3` Engram table (NVMe-mapped) | [`AngelSlim/Hy4-flash-GGUF`](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) |
| `mmproj-Hy4-flash-bf16.gguf` | `1.0 GB` | SigLIP ViT + 2×2 merge vision sidecar | [`AngelSlim/Hy4-flash-GGUF`](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) |
| `dfly2.safetensors` | `1.7 GB` | 5-layer block-diffusion drafter (`model-00148-of-00148.safetensors`) | [`tencent/Hy4-flash`](https://huggingface.co/tencent/Hy4-flash) |

**Per-Rank Unified Memory Footprint (`6 × 512K` Pool)**:
- **Device GTT Weights**: `7.67 GiB` replicated (attention/embed/head/norm) + `45.05 GiB` routed MoE expert shard + `0.97 GiB` SigLIP + `0.50 GiB` `mlock` Engram ring cache + `~0.14 GiB` TP2 DFly2 shard ≈ **`54 GiB`** static + **`~20 GiB`** shared state/KV pool (`67.9 GiB` active GTT before traffic growth) + **`16 GiB`** L1 RAM prefix checkpoints.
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
├── README.md                              # English overview, v0.5.2 benchmarks & quickstart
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
│   ├── hy4-flash/OPTIMIZATION.md          # Steps 1–24 roofline, SP2+XDNA2, TTFT, vision UX & speculation timeline (EN)
│   ├── hy4-flash/OPTIMIZATION.zh-CN.md    # Steps 1–24 异构预填、投机解码、视觉 UX 与缓存隔离演进全记录 (ZH)
│   ├── hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.md       # Panoramic ROCm/HIP + XDNA2 operator guide (EN)
│   ├── hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.zh-CN.md # 算子优化思路与内核工程全景指南 (ZH)
│   ├── models/hy4-flash.md                # Model guide & v0.5.2 (b74-step24) summary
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
