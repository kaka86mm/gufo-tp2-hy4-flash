<p align="center">
  <img src="assets/hy4/hero-banner.svg" alt="gufo-tp2-hy4-flash — Hy4-Flash TP2+SP2 on Dual AMD Strix Halo" width="100%"/>
</p>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md"><strong>简体中文</strong></a>
</p>

<p align="center">
  <a href="https://github.com/kaka86mm/gufo-tp2-hy4-flash/releases/tag/v1.0.2"><img alt="Version" src="https://img.shields.io/badge/version-v1.0.2%20%C2%B7%20b103--step45-10b981?style=flat-square&amp;labelColor=0f172a"/></a>
  <a href="https://github.com/kaka86mm/gufo-tp2-hy4-flash/releases"><img alt="Release" src="https://img.shields.io/github/v/release/kaka86mm/gufo-tp2-hy4-flash?style=flat-square&amp;label=release&amp;labelColor=0f172a&amp;color=10b981"/></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-MIT-38bdf8?style=flat-square&amp;labelColor=0f172a"/></a>
  <img alt="Hardware" src="https://img.shields.io/badge/hardware-2x%20Ryzen%20AI%20Max%2B%20395%20(256GB)-a78bfa?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="ROCm" src="https://img.shields.io/badge/ROCm-7.2.4%20%7C%20gfx1151-fbbf24?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Interconnect" src="https://img.shields.io/badge/interconnect-USB4%2FTB4%20RDMA-22d3ee?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Context" src="https://img.shields.io/badge/context-16%20%C3%97%20512K%20tokens-6366f1?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Verification" src="https://img.shields.io/badge/lcdb--v1.3%20PASS%20%7C%20bit--exact-34d399?style=flat-square&amp;labelColor=0f172a"/>
</p>

<p align="center">
Production <b>TP2 + SP2 + XDNA2 NPU</b> engine and full-stack <code>gfx1151</code> kernels for <b>Tencent Hy4.1-Flash + DFly2.1</b> on two AMD Strix Halo hosts over USB4/TB4 RDMA. Built on <a href="https://github.com/gufo-org/gufo">Gufo</a> (MIT), it serves a <code>16 × 512K</code> lossless FP16 pool with <code>VmSwap: 0 kB</code>, <code>C8 SLO 8/8</code>, <code>860</code> zero-spill kernels, and <code>--served-model-name hy4.1-flash</code>. <b>v1.0.2</b> adds Step 45 fast-lane scheduling, elastic tail absorption, and smart prefix caching (<code>Hard-20</code> TTFT <code>297 -> 99 ms</code>, <code>3.0×</code>).
</p>

---

## Why Dual Strix Halo + Why This Repo

- **`v1.0.2` (`b103-step45`) scheduling & smart prefix cache**: zero kernel/weight changes; true SJF among short peers + elastic tail absorption (`769..960` tok beside active decoders, warm ABBA `852.6` vs `1,152.4 ms`, `1.35×` faster TTFT), auto `system+tools` capture (`2.9×` faster), explicit `cache_control` validation (`HTTP 400`), `Hard-20` Think OFF `20/20` with `avg TTFT 99.2 ms` (`3.0×`) and Think ON `18/20` (`avg TTFT 58.4 ms`, `4.2×`), `C8 SLO 8/8`, `Distinct C16 158.1 agg`, `KL 0.00018` (excl. one overlapped trace), `0 Swap`.
- **`v1.0.1` (`b102-step44-512k`) default `16 × 512K` lossless FP16**: `--served-model-name hy4.1-flash`, `full_context_sessions=2`, `12.83 GiB` shared state, `VmSwap: 0 kB`, `C8 SLO 8/8` (`120.4 / 127.0 agg`), `512K` warm `2.188 s / 99.8%`, depth decode `30.9 tok/s`, `lcdb-v1.3` PASS.
- **`1M` opt-in with headroom**: Step 44.1 reserves `16 GiB` headroom and clamps to `max(22 GiB, 2 * session_bytes)`; `HY4_CONTEXT=1048576` supports `16 × 1M` FP16 (`>= 31.92 GiB` state cap on hosts with enough free RAM), or pair with `HY4_KV_Q8=auto` (`-q8kv`, `layout 6`) / `HY4_SESSIONS=1` / `HY4_NO_STEP44_STATE_CAP=1` on tighter hosts.
- **Heterogeneous GPU + XDNA2 NPU + USB4 RDMA**: 88-operator `2.00 GiB` XDNA2 NPU offload, TP2+SP2 overlap, input-space Engram Reduce-Scatter, and lock-free `usb4_rdma0`; `860` zero-spill kernels (`PRIV=0`), 4-gear reasoning, and OpenAI/Anthropic endpoints.
- **100% lossless speculation and vision**: 15-token PLD, cross-session suffix corpus, `DFly2.1` drafter, and grammar forced-prefix drafting; `256 MiB` embedding LRU, lockstep multi-image DP ViT, and TP2 parallel high-res ViT.
- **Zero-page-cache L2 NVMe cache**: `O_DIRECT + io_uring` restore (`2.55×`, `0.0 MiB` page cache), lossless FP16 `layout 7` checkpoints (`-60.3%` at `4K`), `16 GiB/rank` L1 RAM checkpoints, and `64 GiB/rank` L2 NVMe.
- **Two hosts fit what one cannot**: `156.79 GiB` `Q4_K_M` weights (`92.0 GB` trunk + `63.4 GB` Engram) plus `1.7 GB` `DFly2.1`, `1.0 GB` SigLIP, and session state; two `128 GB` Strix Halo hosts provide `256 GB` unified memory.

**Release History (`v0.4.0..v1.0.2`)**: full notes in [CHANGELOG.md](CHANGELOG.md) and roofline/ablation detail in [docs/hy4-flash/OPTIMIZATION.md](docs/hy4-flash/OPTIMIZATION.md).

| Release | Build | Highlights |
|---|---|---|
| **`v1.0.2`** | `b103-step45` | Fast-lane scheduling + elastic tail (`1.35×` TTFT), smart prefix cache (`2.9×` auto system+tools), `cache_control` validation, `Hard-20` OFF `20/20` (`avg TTFT 99.2 ms`, `3.0×`) / ON `18/20` (`58.4 ms`, `4.2×`), `C8 SLO 8/8`, `0 Swap`; Track 45C reverted. |
| `v1.0.1` | `b102-step44-512k` | `16 × 512K` lossless FP16 default, `VmSwap: 0 kB`, `C8 SLO 8/8`, `512K` warm `2.188 s`, depth decode `30.9 tok/s`; opt-in `1M` + Step 44.1 headroom. |
| `v1.0.0` | `b101-step44` | `Hy4.1-Flash + DFly2.1`, `16 × 1M` FP16, `C=16` `batched-w16`, sub-8K `256`-tok grids (`11.0×` warm turns), `860` zero-spill kernels, opt-in `HY4_KV_Q8=auto`. |
| `v0.9.0` | `b89-step35` | Zero-page-cache `O_DIRECT + io_uring` L2 NVMe restore (`2.55×`), post-image multimodal Tree + PLD (`+79.5%`), in-pass checkpoints (`+17.1%`), `100%` zero-spill. |
| `v0.8.1` | `b84-step30-fixes` | Step 30 boundary hardening: tree scratch ownership, sampled root-gap TP2 sync, branch min-accept, Arena-2 defaults. |
| `v0.8.0` | `b83-step30` | `96`-row FP16 AR verify cap (`+8.1%` `conc 12`), `Bf16GemmWmmaHy4V2` + 6 fused epilogues (`-25.7%`), sampled Top-4 tree. |
| `v0.7.0` | `b82-step29` | Mixed-load speculative riders (`+14.9%` prefill / `+57%..+81%` decode), lossless `layout 7` checkpoint trim (`-60.3%`), ViT attention V5. |
| `v0.6.5` | `b81-step28-fixes` | Batch-mode SP2, 4K multi-prefill coalescing, parallel async RAM restore, elastic single-chunk `2048²` vision. |
| `v0.6.4` | `b80-step28` | `batch_mode` SP2 overlap, `2,048` tok/req pure-burst prefill, ZLIB V2 vision wire, zero-spill routed MoE. |
| `v0.6.3` | `b79-step27-conc-ttft` | Concurrent TTFT `-58.5%..-75.7%`, multi-prefill coalescing, `96`-row adaptive verify. |
| `v0.6.2` | `b78-step26-tp2-2048fix` | Fixes the `2048×2048` rank-0 to rank-1 TCP deadlock and `jobs_pending_` underflow. |
| `v0.6.1` | `b77-step26-hardening` | `state_abi` handshake, lockstep `use_int8_ar` vote, asymmetric-PLD verify safety, truthful acceptance telemetry. |
| `v0.6.0` | `b76-step26` | 12-session fused pool, 15-token PLD, cross-session suffix corpus, wide-tree speculation, ViT INT8 AllReduce. |
| `v0.5.3` | `b75-step25-ttft-tpvit` | Zero-capture-blocking first token, single-image TP2 parallel ViT, `4 GiB` boot pre-commit. |
| `v0.5.2` | `b74-step24-ux-vmm-vit` | `256 MiB` embedding LRU, lockstep multi-image TP2 DP ViT, `16,384`-patch workspace pool. |
| `v0.5.1` | `b73-step23-ttft2` | `256×64` ViT WMMA V3, 16-thread direct `::pread` loader, `61.7 s` cold boot. |
| `v0.5.0` | `b72-step22-ttft` | ViT full WMMA, mid-`T` SP2 (`T >= 256`), async backing growth, exact `MADV_WILLNEED`. |
| `v0.4.0` | `b64-step15-lossless` | 88-operator XDNA2 NPU offload (`1,458.3 tok/s` cold `16K`), mixed prefill, `64 KiB` L1 cache blocks. |

---

## Measured Performance (`v1.0.2` · `b103-step45`)

<p align="center">
  <img src="assets/hy4/bench-en.svg" alt="Hy4-Flash TP2+SP2+XDNA2 Measured Benchmark Comparison" width="100%"/>
</p>

> [!NOTE]
> **Testbed & Methodology**: 2× AMD Ryzen AI MAX+ 395 (`40 CUs / gfx1151` + `RyzenAI-npu5` XDNA2 NPU per rank, 128 GB unified LPDDR5X, Ubuntu Linux, ROCm 7.2.4, XRT) linked by 2× USB4/TB4 RDMA (`usb4_rdma0`, 4-rail write striping `~2.8–3.0 GB/s`) + 1GbE wired control (`0.3 ms` RTT).
> Weights: `Hy4.1-Flash` `Q4_K_M` (**100% untouched**) + `DFly2.1` drafter, `--sessions 16 --context 524288` (default `16 × 512K` lossless FP16 `layout 7`, `full_context_sessions=2`, `shared_state_bytes=13,771,530,640` / `12.83 GiB`, `VmSwap: 0 kB` on both nodes; `1M` opt-in via `HY4_CONTEXT=1048576`), `HY4_THINK=off`, `--cache-ram-bytes 17179869184` (`16 GiB/rank` baseline L1 RAM, Step 34 lends symmetrically up to `24.0 GiB/rank` / `+50%`) + `64 GiB/rank` L2 NVMe cache with Step 35 zero-page-cache `O_DIRECT + io_uring` I/O (`--cache-ram-bytes off` for disk-only L2 ABBA).
> `HY4_KV_Q8` unset (production lossless FP16 `layout 7` KV: `512`-row SWA trim + full-attention MLA rows at `1,152 B/row`, `-swatrim` `state_abi`), zero `/tmp/hy4-no-*` toggles. All timings are client wall-clock against `http://127.0.0.1:8080/v1`; same-boot ABBA pairs are used for every A/B row. In the `v1.0.0` / `v1.0.1` columns, `—` means the row was not re-run under its identical harness for that release (see §1b for the full `v1.0.2` `lcdb-v1.3` & Step 45 snapshot alongside `v1.0.1`; earlier snapshots are in [CHANGELOG.md](CHANGELOG.md)).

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

### 1b. `v1.0.2` `lcdb-v1.3` (`b103-step45`) & Step 45 Snapshot

Default lossless FP16 `layout 7` on `Hy4.1-Flash` + `DFly2.1` at **`16 × 512K`** (`--sessions 16 --context 524288`, `--aligned --max-ctx 524288 --concurrency 1,4,8,16 --require-vision`, seed `20261221`, production `:8080`, `0` fairness warnings / leaks / violations, `full_context_sessions=2`, `shared_state_bytes=13,771,530,640` / `12.83 GiB`, **`VmSwap: 0 kB` on both nodes**). `HY4_CONTEXT=1048576` remains an explicit opt-in `1M` override (with optional `HY4_KV_Q8=auto`). All `lcdb-v1.3` rows below are from the same benchmark suite unless noted; `—` marks a section not re-run in that snapshot. Step 45 makes zero kernel or weight changes (`860` zero-spill kernels unchanged) and reverts Track 45C after ABBA falsification.

| Section | Metric / Workload | `b97` / baseline | `b100` | `v1.0.1` (`b102-step44-512k`) | **`v1.0.2` (`b103-step45`)** | Notes |
|---|---|---:|---:|---:|---:|---|
| `C1` Think OFF | single-stream decode | `40.61 tok/s` | `42.59 tok/s` | `41.39 tok/s` med (`33.27–51.27`, E2E `40.74`, `TPOT 24.16 ms`, `TTFT 224.46 ms`, `ITL p50/p95/p99 0.03 / 69.30 / 75.71 ms`) | **`40.85 tok/s`** med (`34.67–50.98`, E2E `40.24`, `TPOT 24.49 ms`, `TTFT 222.84 ms`, `ITL p50/p95/p99 0.03 / 67.96 / 73.80 ms`) | `v1.0.2`: `prose 35.86`, `code 43.82`, `json 48.40`, `chinese 38.98` |
| `C1` Think ON | single-stream decode | `45.68 tok/s` | `41.81 tok/s` | `41.17 tok/s` med (`TTFT 212.41 ms`, `ITL p99 75.35 ms`) | **`42.04 tok/s`** med (`TTFT 216.44 ms`, `TTFAT 24,542.9 ms`, `ITL p99 75.14 ms`) | `v1.0.2` slightly ahead of `v1.0.1` |
| `Concurrency` Distinct `C16` | 16 concurrent streams | — | `123.5 agg · 0.0 ovl · 20,549 ms TTFT p95` | `154.6 agg · 169.6 ovl · 10.4 med · TTFT p95 1,636 ms` | **`158.08 agg · 172.21 ovl · 10.86 med · TTFT p95 1,262 ms`** | `v1.0.2`: `C8 115.54 agg · 129.37 ovl · 16.34 med` (`p10 15.49`, `SLO max_streams=8`); `C1 41.20`, `C4 79.17` (`ovl 85.78`) |
| `Concurrency` Shared `C16` | 16 concurrent shared-prefix streams | — | `127.2 agg · 0.0 ovl · 19,899 ms TTFT p95` | `167.6 agg · 179.6 ovl · 11.0 med · TTFT p95 1,064 ms` | **`163.58 agg · 173.56 ovl · 10.57 med · TTFT p95 832 ms`** (`avg hit 99.57%`) | `v1.0.2`: `C8 124.18 agg · 134.25 ovl · 16.81 med · 712 ms` (`SLO max_streams=8`), `C1 39.04`, `C4 80.19` (`ovl 87.01`) |
| `Cold Prefill` 4K..1M | cold prefill (`tok/s`) | — | — | `4K 923.8`, `8K 989.2`, `16K 1,115.9`, `32K 702.9` (transient dip), `64K 1,358.9`, `128K 1,412.1`, `256K 1,313.1`, `512K 1,283.9`; `1M = SKIPPED_MAX_CTX` | `4K 1,072.1`, `8K 936.6`, `16K 1,184.8`, **`32K 1,278.6`**, `64K 1,375.3`, `128K 1,012.0`, `256K 998.8`, **`512K 1,277.3`**; `1M = SKIPPED_MAX_CTX` | `v1.0.2` `32K` fixes the `b102` transient `702.9`; `128K`/`256K` overlapped external traffic (`batched-w2` / external load) |
| `Warm Cache` 4K..1M | warm cache hit / latency | — | `4K 2.8744 s / 0.0%`; `256K 80.4953 s / 73.1%`; `512K 440.7867 s / 0.0%` | `4K 0.315 s / 96.9%`, `8K 0.437 s / 97.2%`, `16K 0.172 s / 99.8%`, `32K 0.317 s / 99.7%`, `64K 0.517 s / 99.7%`, `128K 0.671 s / 99.8%`, `256K 0.844 s / 99.9%`, `512K 2.188 s / 99.8%`; `1M = SKIPPED_MAX_CTX` | `4K 0.324 s / 96.9%`, `8K 0.483 s / 97.2%`, `16K 0.187 s / 99.8%`, `32K 0.330 s / 99.7%`, `64K 0.523 s / 99.7%`, `128K 1.046 s / 99.8%`, `256K 0.979 s / 99.9%`, **`512K 2.492 s / 99.8%`**; `1M = SKIPPED_MAX_CTX` | `v1.0.2` `128K` (`batched-w2`) and `256K` warm samples overlapped external traffic |
| `Depth Decode` | decode across depths | — | `256K 11.2 tok/s` | `4K 32.7`, `8K 32.6`, `16K 33.6`, `32K 36.0`, `64K 32.1`, `128K 32.1`, `256K 33.6`, `512K 30.9 tok/s`; `1M = SKIPPED_MAX_CTX` | `4K 33.1`, `8K 33.1`, `16K 33.4`, `32K 30.2`, `64K 36.5`, `256K 31.4`, **`512K 29.9 tok/s`**; `1M = SKIPPED_MAX_CTX` | `v1.0.2`: `256K` measured under external overlap |
| `Agent 6-turn` | 6-turn shared-repo agent | — | `avg hit 80.4%` | `avg hit 85.31%`, `avg TTFT 2,990.8 ms` | `avg hit 85.31%`, `avg TTFT 2,993.4 ms` | `v1.0.2`: `16K+5×3K` |
| `Hard-20` | 20 hard prompts | — | — | Think OFF **`20/20 (100%)`**; Think ON **`17/20 (85%)`** (`h17, h19, h20`) | Think OFF **`20/20 (100%)`**, **`avg TTFT 99.2 ms`** (`3.0×` vs `b102` `297.0 ms`), `med 68.08 tok/s`; Think ON **`18/20 (90%)`** (`h17, h19`; `h20 PASS`), **`avg TTFT 58.4 ms`** (`4.2×` vs `b102` `244.5 ms`), `med 55.09 tok/s` | `v1.0.2` flips `h20` to PASS and cuts TTFT `3.0×` / `4.2×` |
| `RULER 16K..256K` | 5 depths | — | — | `75.0%` (`4/4` NIAH at every depth) | `75.0%` all 5 depths (`4/4` NIAH, `q2_hit 98.4%..99.9%`) | `v1.0.2`: `agg_count` stays `False` (same as `b100`/`b101`/`b102`) |
| `Structured` | JSON / Tool / Refusal / 4K degen | — | — | `100.0%` all 4 regimes; `4K long_degen` `0` degenerate | `100.0%` all 4 regimes; `4K long_degen` **`0/3`** degenerate (`line_rep=1`) | — |
| `Logprobs KL` | `1,430` tok vs `b97` | — | — | **`KL vs b100 = 0.00025 nats`** (`First-tok 0.00000`, `Top-1 99.94%`) | **`Top-1 100.00%`**, `First-tok KL 0.000015`, `mean_kl 0.000955` (`1,767` prefix; excl. `long16k_03` external `batched-w4` overlap: **`0.000181`** across `1,666` matched), `mean_nll 0.1015`, `PPL 1.107` | `v1.0.2` reference `b102` |
| `Vision` | 6-case multimodal suite | — | — | **`6/6 (100%)`**, `med_ttft 509.4 ms` | **`6/6 (100%)`**, `med_ttft 578 ms`, `med_decode 55.85 tok/s`, `corrupt_400=True`, `text_iso=True` | — |

#### `HY4_KV_Q8` opt-in trade-off (`layout 6`)

| Setting | KV layout / size | Quality vs `b100` | `Hard-20` | `RULER` | `Structured` | 4K degen | Decision |
|---|---|---:|---:|---:|---:|---:|---|
| `HY4_KV_Q8=1` (opt-in) | `layout 6`, `672 B/row`, `-41.7%` MLA KV | `KL=0.00222` / `Top-1=99.51%` | OFF `18/20 (90.0%)` / ON `18/20 (90.0%)` | `75.0%` | `100.0%` | `0/3` | kept **opt-in**; `HY4_KV_Q8=auto` enables at `>= 1M` (`HY4_KV_Q8_AUTO_MIN_CTX=1048576`), so default `512K` stays lossless FP16 `layout 7`; `ops/hy4-tp2.sh` appends `-q8kv` to the cache dir so `layout 6`/`layout 7` never share checkpoints |
| unset / `0` (default) | lossless FP16 `layout 7` | production baseline | `20/20` Think OFF | `75.0%` | `100.0%` | `0/3` | production default on `16 × 512K` (`12.83 GiB/rank` shared state, `VmSwap: 0 kB` on both nodes) |

> **Reference note (`4x-DGX-Spark-lossless`)**: a 4× GB10 Pure-FP8 / 200G CX-7 reference box measured `C1 103.35 tok/s`, `C16 distinct 308.1 tok/s` (`350 ms`), and `1M` cold prefill `16,643.8 tok/s` (`59.98 s`); it is listed for scale context only and is not a like-for-like `Q4_K_M` dual-APU comparison.

#### Steps 36–45 shipped (all default-ON lossless unless noted)

- **Step 36 (`b90`/`b91`)**: zero-DFly2 PLD pre-bypass (`19`-float TP2 packet, env-symmetric self-PLD gate, `O(1)` newest-first lookup) + opt-in DFly2 `hipGraph` replay (`96`-entry cache, buffer invalidation, atomic ready flag).
- **Step 37 (`b92`/`b93`)**: `Hy4.1-Flash` + `DFly2.1` drafter (`tools/convert_dfly2_1.py`): causal block-8 MLA (`attn_causal`), `fuse012`, low-rank-128 Q8/BF16 `logit_correction` + `scale_and_conf` (3200-dim), compact batch `base_logits`.
- **Step 38 (`b94`)**: `DflyDraftBatch` `B1/B2/B3` `hipGraph` (`512`-entry cache), auto-scaled mlocked Engram RAM cache (`6,672 MiB` / `67.1M` rows on `>= 96 GiB` hosts, `HY4_ENGRAM_CACHE_MB` override), default-ON DFly2.1 Q8 LC mirror.
- **Step 39 (`b95`)**: default-ON lazy 64-probe-overflow `SessionSam` (`2 × 32,768 = 65,536`-tok double-buffered online Suffix Automaton, `5,735` oracle checks, `~8.7 MiB` active / `0 B` idle, `+19.75%` audit-log speedup); Rank-0-only DFly/MoE-prune/SAM-graft stay opt-in OFF.
- **Step 40 (`b97`)**: native `1M` (`1,048,576`) context + zero-`userptr` lendable `2 MiB` VMM `state_pages` L1 pool (`long_term_pinned_bytes=0`) + `>512K` `PrefillBesideDecode` lookahead fix.
- **Step 41 (`b98`)**: `2-bit s^2/27` dithered output-head screen (`56.0 MiB` sketch), XOR-swizzled F16 MLA LDS (`+1.43%` 8K prefill), `InstantiateGraph` fence fix, cache tail trim / `returns_memory` / `grid_reach`; Track 41A RDMA IRQ/BlockingSync stays opt-in OFF (`-9.0%` falsified).
- **Step 42 (`b99`)**: anti-jitter FP32 `T <= 16` verify AR alignment, session-slot isolation, `shared_corpus_` isolated OFF by default, `mode=3` `5+2` dual-branch Y-tree PLD + soft cooldown, calibrated `N7_F3` Greedy DFly2.1 tree.
- **Step 43 (`b100`)**: byte-aligned token-healing `SessionByteIndex` PLD (`byte_pld.hpp`), asymmetric `C=2..12` `k_s` batch scheduling, RDMA `spin=511/inline=256`, fused Indexer top-k remap; `AllReduceHostSpan` (`0.00%` neutral) and `>3`-tok GEMV stay opt-in OFF.
- **Step 36 (`b90`/`b91`)**: zero-DFly2 PLD pre-bypass (`19`-float TP2 packet, env-symmetric self-PLD gate, `O(1)` newest-first lookup) + opt-in DFly2 `hipGraph` replay (`96`-entry cache, buffer invalidation, atomic ready flag).
- **Step 37 (`b92`/`b93`)**: `Hy4.1-Flash` + `DFly2.1` drafter (`tools/convert_dfly2_1.py`): causal block-8 MLA (`attn_causal`), `fuse012`, low-rank-128 Q8/BF16 `logit_correction` + `scale_and_conf` (3200-dim), compact batch `base_logits`.
- **Step 38 (`b94`)**: `DflyDraftBatch` `B1/B2/B3` `hipGraph` (`512`-entry cache), auto-scaled mlocked Engram RAM cache (`6,672 MiB` / `67.1M` rows on `>= 96 GiB` hosts, `HY4_ENGRAM_CACHE_MB` override), default-ON DFly2.1 Q8 LC mirror.
- **Step 39 (`b95`)**: default-ON lazy 64-probe-overflow `SessionSam` (`2 × 32,768 = 65,536`-tok double-buffered online Suffix Automaton, `5,735` oracle checks, `~8.7 MiB` active / `0 B` idle, `+19.75%` audit-log speedup); Rank-0-only DFly/MoE-prune/SAM-graft stay opt-in OFF.
- **Step 40 (`b97`)**: native `1M` (`1,048,576`) context + zero-`userptr` lendable `2 MiB` VMM `state_pages` L1 pool (`long_term_pinned_bytes=0`) + `>512K` `PrefillBesideDecode` lookahead fix.
- **Step 41 (`b98`)**: `2-bit s^2/27` dithered output-head screen (`56.0 MiB` sketch), XOR-swizzled F16 MLA LDS (`+1.43%` 8K prefill), `InstantiateGraph` fence fix, cache tail trim / `returns_memory` / `grid_reach`; Track 41A RDMA IRQ/BlockingSync stays opt-in OFF (`-9.0%` falsified).
- **Step 42 (`b99`)**: anti-jitter FP32 `T <= 16` verify AR alignment, session-slot isolation, `shared_corpus_` isolated OFF by default, `mode=3` `5+2` dual-branch Y-tree PLD + soft cooldown, calibrated `N7_F3` Greedy DFly2.1 tree.
- **Step 43 (`b100`)**: byte-aligned token-healing `SessionByteIndex` PLD (`byte_pld.hpp`), asymmetric `C=2..12` `k_s` batch scheduling, RDMA `spin=511/inline=256`, fused Indexer top-k remap; `AllReduceHostSpan` (`0.00%` neutral) and `>3`-tok GEMV stay opt-in OFF.
- **Step 44 (`b101`)**: zero-copy `BorrowRowsView` + `512 MiB` unlent floor + idle long-slot reclaim + near-tail `PersistGrid` (`378K` persisted both `376,832`/`5.91 GB` and `378,180`/`5.94 GB` in `30 ms` chunk-shared, `0` `capture_refused`), `C=16` single-pass `batched-w16` (`16×1M`, `860` kernels `PRIV=0`), and thread-safe `Reset`/`Invalidate` (`current_` clobber removed, `reset_stream_`, `shared_corpus_mu_`, `STRESS_OK 11/11`, `0` errors).
- **Step 44 (`b101`) continued**: sub-8K `256`-tok in-pass grids (`pt=5975` warm turn `0.0% / 4.612 s -> 98.5% / 0.420 s`, **`11.0×`** faster), `>=128K/256K` depth isolation (`1×378K` + `4×685` coalesced at `32.8–35.2 t/s` in `9.86–10.21 s` vs `37–58 s`), `T=160..287` short-tail SP2 (`-30.1 ms` / `-6.1%` TTFT), and opt-in `HY4_KV_Q8=auto` (`>=512K`, `-41.7%` MLA KV) with `-q8kv` isolation.
- **Step 44.1 (`b102-step44-512k`, `v1.0.1`)**: `16 × 512K` default pool + `Step44StateCapEnabled()` (`16 GiB` L1-cache/Rank 1 headroom reservation in `StateCapacityBytes()`, keeps `full_context_sessions=2` instead of `4`, `VmSwap: 0 kB` on both nodes), and `>=256K` solo tree isolation extended to `StepPrefillBesideDecode` (`512K` depth decode `2.5 -> 30.9 tok/s`, `12.4×`; live `338K + 4×short` mixed load kept `plan=serial-fallback`, `batch_width=1`, `70.7 tok/s`).
- **Step 44.1 continued**: `C=5..8` `verify_budget` capped at `T <= 32` (`ema >= 460` row-cap promotion restricted to `C <= 4`; Distinct Cold `C8` `102.3 -> 120.4 agg`, `16.7 med`, `TTFT p95 765 ms`, `SLO max_streams 4 -> 8`), and `Step44AutoKvQ8Enabled` default `min_ctx` `524288 -> 1048576` (`512K` stays lossless FP16 `layout 7`; opt-in `HY4_CONTEXT=1048576` still supports `HY4_KV_Q8=auto` -> `-q8kv`).
- **Step 45 (`b103-step45`, `v1.0.2`, zero kernel/weight changes)**: 45A fast-lane scheduling + small-disk skip (true SJF among short peers, elastic tail absorption `769..960` tok -> `852.6` vs `1,152.4 ms`, `kMultiPrefillMaxRequests=16` + `PrefillBatch` cap `12 -> 16`, `<=128`-tok decode-round bypass with `>=256K` guard, `WarmDisk` skip `<=64 MiB`); 45B smart prefix cache (`system+tools` auto capture `2.9×`, `cache_control` validation with `HTTP 400`, `kSharedBranchMinTokens 192 -> 128`, long-prefix `PersistGrid`/`kContinuation` fix, ViT image-prefix skip); Track 45C (NPU `min_op_rows=256`, `T=65..255` coalesced MoE, `T=128..159` short SP2) reverted after ABBA falsification.

**Escape hatches**: `HY4_NO_STEP36`..`HY4_NO_STEP45` plus `HY4_NO_STEP44_STATE_CAP=1` and `HY4_NO_STEP45_SCHED=1` / `HY4_NO_STEP45_CACHE=1` (and matching `HY4_NO_STEP3x_*` / `HY4_NO_STEP44_*` / `HY4_NO_STEP45_*` sub-toggles and `/tmp/hy4-no-step36`..`/tmp/hy4-no-step45*` sentinels); `HY4_STATE_CAPACITY_GIB`, `HY4_CONTEXT=1048576`, and opt-ins `HY4_KV_Q8=auto|1`, `HY4_KV_Q8_AUTO_MIN_CTX=1048576`, `HY4_ENGRAM_CACHE_MB`, `HY4_STEP39_*`, `HY4_STEP41_{IRQ_AFFINITY,BLOCKING_SYNC,DEVICE_SEND_WINDOWS}=1`, `HY4_STEP43_DFLY=1`, `HY4_STEP43_HOST_AR=1`, `HY4_STEP43_HOST_AR_SLOTS=1`, `HY4_STEP30_NPU_ARENA2=1`, `HY4_DFLY_Q4K=1`, `HY4_STEP28_BATCH_TREE=1` remain explicit.

### 3. `118 W` APU Roofline & Heterogeneous GPU + XDNA2 NPU Progression (`4,096` tok / chunk)

Each `4,096`-token prefill chunk executes **`58.1 TFLOP`** of WMMA math per rank (`4.59` proj + `7.88` attn + `16.10` out + `29.0` 512-expert MoE/dense FFN + `0.50` Engram). At the sustained **`118.03 W`** socket wall (`2,181 MHz` = `35.73 TFLOP/s` ideal peak; **`~2,850–2,950 ms`** GPU-only practical floor), `b56-step7` first compressed GPU-only chunk latency by **40%** (`~97%` of the GPU-only roofline).
**`v0.4.0` (`b64-step15`)** then offloaded **`88` `Q8_0` operators (`2.00 GiB` Tier-0 arena)** onto the orthogonal **50-TOPS XDNA2 NPU** (`~2,808 ms/chunk` = **`1,458.3 tok/s`** cold; **`1,109.6 tok/s`** mixed `4 dec + 16K`); `v0.9.0` holds the same `88`-op Arena-0 split while zero-spill kernels, unsplit in-pass checkpoints, and zero-page-cache `O_DIRECT + io_uring` L2 NVMe I/O hold `16K` cold prefill at **`1,533.8 tok/s`** (`b87` peak `1,566.6 tok/s`) and `1×4K` greedy decode at **`78.0 tok/s`**.

| Stage (`4,096` tok eq.) | Baseline `OFF` (`4 × T=1024`) | `b56-step7` GPU-Only (`T=4096`) | **`v0.4.0` GPU + XDNA2 NPU** | Key Mechanism |
|---|---:|---:|---:|---|
| `engram` | `222 ms` | `79.7–84.6 ms` | **`~52–60 ms`** | Input-space FP16 RS (`10×` less RDMA) + async XDNA2 `engram_kv` (`4` layers) |
| `attn.proj` | `588 ms` | `326.8–331.8 ms` | **`326–331 ms`** | SP2 halving + `absorb_q_128x512` single WG + `-O3 -g0` |
| `attn.core` | `672 ms` | `582.6–597.1 ms` | **`580–595 ms`** | `idx.prep 29ms -> 1.0ms`, 2-half `SwaPrefill128`, 32-wave `MlaPrefillFast` |
| `attn.out` | `1,356 ms` | `725.6–730.4 ms` | **`~615–640 ms`** | 84-op XDNA2 `attn_gate + wo` offload + single-pass `wv_b` + 1-launch `hc_step_fused` |
| `ffn` (MoE + Dense) | `2,084 ms` | `1,214.2–1,229.5 ms` | **`~1,175–1,200 ms`** | Asymmetric `GU160` + 2-WG/WGP `DN160` (`168 VGPR`) + `<128,128>` GEMM + `q_lat1` overlap |
| **Chunk Total** | **`~4,940 ms`** | **`2,980.6–3,028.6 ms`** | **`~2,750–2,810 ms`** | **Breaks GPU-only `118 W` ceiling (`1,458 tok/s` cold · `1,110 tok/s` mixed)** |

> [!TIP]
> **Automatic Online Adaptive Speculation & Deep-Dive Guides**: single-stream requests run Top-2 DFly2 tree speculation plus a 15-token Rank-0 PLD bypass on the same `k = 1` AllReduce, a `262,144`-token cross-session `SharedNgramCorpus`, and grammar forced-prefix drafting; `N >= 2` batches add Hybrid Batch PLD and adapt `Spec-K` (`4 -> 3 -> 2 -> 0` with a `1/16` recovery probe and an online EMA controller for sampled traffic).
> Rank 0 verifies every sampled token so speculation stays 100% lossless; `PreviewFirstToken()` publishes token #1 from Rank-0 host logits before the synchronous L1 `Capture()`. `v1.0.2` keeps `16 × 512K` as the default lossless FP16 `layout 7` pool (`full_context_sessions=2`, `12.83 GiB`, `VmSwap: 0 kB`), `1M` opt-in via `HY4_CONTEXT=1048576` (optionally `HY4_KV_Q8=auto`), and adds Step 45 fast-lane scheduling + smart prefix caching with `HY4_NO_STEP45` / `HY4_NO_STEP45_SCHED` / `HY4_NO_STEP45_CACHE`.
> Full kernel and architecture deep dives: [OPTIMIZATION.md](docs/hy4-flash/OPTIMIZATION.md) and the [Panoramic Operator & Kernel Guide](docs/hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.md). Live overrides include `/tmp/hy4-spec-k`, `/tmp/hy4-batch-spec-k`, `/tmp/hy4-mixed-rider-k`, `/tmp/hy4-mixed-decode-rounds`, `/tmp/hy4-persist-yield-ms`, and the `HY4_NO_STEP31`..`HY4_NO_STEP45` escape hatches.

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

1. **Zero-Spill Device Audit**: Audited every active `gfx1151` kernel across all 25 offload bundles (`llvm-objcopy --dump-section=.hip_fatbin` + `llvm-readelf --notes`); active prefill, decode, MoE, attention, `Q4_K` draft head, batched DFly2 prep, and XDNA2 NPU bridges satisfy **`vsp = 0, ssp = 0`** and pass `hy4_ops_test` (`HY4_OPS_OK`). Steps 16–30 extend the audit to `144` `split_gemv` variants (**`0` SGPR spill**), `prune_thin` (**`VGPR 213 -> 70/74`**), ViT `Bf16GemmWmmaHy4`/`V2`, `FusedAttentionHy4Wmma` V3/V4/V5, the 40-kernel `hy4_mla_q8kv` suite (`40/40` **`SCR=0`**), and the fused epilogues plus `hy4_top4` head at **`PRIV=0 / VSP=0 / SSP=0`**.
   See [OPERATOR_OPTIMIZATION_GUIDE.md](docs/hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.md#12-panoramic-operator-source-reference-table) and [OPTIMIZATION.md](docs/hy4-flash/OPTIMIZATION.md#4-zero-spill-gfx1151-elf-register-audit--precision-guards).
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

Both scripts launch the default `hy4.1` variant with `--served-model-name hy4.1-flash` at `16 × 512K`; set `HY4_CONTEXT=1048576` for opt-in `1M` (see the runtime table below).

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
  - model_name: hy4.1-flash
    litellm_params:
      model: openai/hy4.1-flash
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

  - model_name: hy4.1-flash-max
    litellm_params:
      model: openai/hy4.1-flash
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
| **`/tmp/hy4-no-step45`** (`HY4_NO_STEP45=1`) | Disable all Step 45 paths (45A fast-lane scheduling + elastic tail absorption + small-disk skip, 45B smart prefix cache + `cache_control` validation; sub-toggles `HY4_NO_STEP45_SCHED=1` / `/tmp/hy4-no-step45-sched` and `HY4_NO_STEP45_CACHE=1` / `/tmp/hy4-no-step45-cache`) in one shot |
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
| `HY4_VARIANT=hy4.1\|hy4` / `HY4_SESSIONS` / `HY4_CONTEXT` | Default `hy4.1` runs `Hy4.1-Flash + DFly2.1` at `16 × 512K` (`--served-model-name hy4.1-flash`). `1M` is opt-in: Step 44.1 reserves `16 GiB` headroom and clamps to `max(22 GiB, 2 * session_bytes)`, so `HY4_CONTEXT=1048576` supports `16 × 1M` FP16 (`>= 31.92 GiB` state cap on hosts with enough free RAM); on tighter hosts pair with `HY4_KV_Q8=auto` (`-q8kv`, `layout 6`) / `HY4_SESSIONS=1` / `HY4_NO_STEP44_STATE_CAP=1`. Legacy `HY4_VARIANT=hy4` stays `Hy4-flash + DFly2` at `12 × 512K` |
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
├── README.md                              # English overview, v1.0.2 benchmarks & quickstart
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
│   ├── models/hy4-flash.md                # Model guide & v1.0.1 summary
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
