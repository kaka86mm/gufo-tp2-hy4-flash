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
  Built on <a href="https://github.com/gufo-org/gufo">Gufo</a> (MIT) with <code>6 × 512K</code> concurrent sessions, 88-operator 50-TOPS XDNA2 NPU offload, 4-gear native reasoning (<code>no_think / low / high / max</code>), 4K SigLIP vision, Top-2 DFly2 tree speculative decoding, and tiered L1 RAM + L2 NVMe prefix caching.
</p>

---

## Why Dual Strix Halo + Why This Repo

- **Too large for one box, fast across two**: Hy4-Flash `Q4_K_M` weights span **`156.79 GiB`** (`92.0 GB` trunk + MTP head + `63.36 GB` `F8_E4M3` Engram lookup table), plus `1.7 GB` DFly2 drafter, `1.0 GB` SigLIP vision sidecar, and `~40 GB` for `6 × 512K` KV/indexer state. Splitting across two 128 GB Strix Halo hosts gives **`256 GB`** unified LPDDR5X and leaves **`16 GiB/rank`** for instant L1 RAM prefix checkpoints.
- **Heterogeneous GPU + XDNA2 NPU Cold & Mixed Prefill (`1,458 tok/s` cold, `1,110 tok/s` mixed, `b64-step15-lossless`)**: Breaks past the GPU-only `118 W` socket ceiling (`~1,385 tok/s`) by uploading an **88-operator `2.00 GiB` Tier-0 arena** (`42` `attn_gate` + `4` `engram_kv` + `42` `wo`) onto each host's **50-TOPS XDNA2 NPU** (`RyzenAI-npu5`) alongside TP2+SP2 (`[0..2047]` | `[2048..4095]`), input-space Engram Reduce-Scatter (`10×` less RDMA traffic), single-pass `T=512..1023` mixed prefill + `512`-row XDNA2 NPU offload, and zero-spill `gfx1151` WMMA kernels — reaching **`1,458 tok/s`** (`16K`), **`1,452 tok/s`** (`48K`, `1.83×` vs initial SP1), and **`1,109.6 tok/s`** (`+46%` vs `b62`) under concurrent decoding.
- **Dedicated `Q4_K` DFly2 Drafter, Neuro-Symbolic PLD, Fused Batch Speculation & Lossless Decode**: Mirrors a dedicated `Q4_K` DFly2 draft head (`-47%` head bandwidth, `49–76 VGPR` `head_q4k_gemv_kernel`, keeping trunk `Q4_K_M` and `TargetHead()` `Q8_0` **100% untouched**), eliminates narrow-`K` GEMV empty slices (`0`-bit-diff), fuses `160`-WG `blk.0` SwiGLU and `96`-WG `routed_down` Split-K=2, collapses 6-session `DflyDraftBatch` feature prep from 18 launches to 2 (`9 VGPR` kernels + pinned async H2D, `-87.5%` host fuse stall), adds Rank-0-authoritative neuro-symbolic prompt-lookup drafting, isolates per-session `restored_logits`, and shrinks `67.5 GB` L2 cache startup recovery to **`1.42–2.09s` (`5.4s` ready)** — hitting **`60.0 tok/s`** (`4K code`), **`48.0 tok/s`** (`1×48K code`; **`65.3 tok/s`** `agent-bench --long` median), **`195.1 tok/s`** (`6×short code`, `+42.5%`), **`114.3 tok/s`** `6×48K conc-256 code` (**`135.0–136.4 tok/s`** warm 6-agent turns), and **`78.9 tok/s`** on `6×48K` prose.
- **Zero-guess reproducibility**: Every benchmark row is backed by [`benchmarks/`](benchmarks/) harnesses, prebuilt XDNA2 `bfpgemm` NPU binaries in [`ops/npu-designs/`](ops/npu-designs/), deterministic greedy parity (`sha256=6f6094b2c58153a6`), ViT numerical parity (`cos=0.9999856`), and **`49/49`** API + multimodal regression checks (`120.6 s`).

---

## Measured Performance (`v0.4.0` · `b64-step15-lossless`)

<p align="center">
  <img src="assets/hy4/bench-en.svg" alt="Hy4-Flash TP2+SP2+XDNA2 Measured Benchmark Comparison" width="100%"/>
</p>

> [!NOTE]
> **Testbed & Methodology**: 2× AMD Ryzen AI MAX+ 395 (`40 CUs / gfx1151` + `RyzenAI-npu5` XDNA2 NPU per rank, 128 GB unified LPDDR5X, Ubuntu Linux, ROCm 7.2.4, XRT) linked by 2× USB4/TB4 RDMA (`usb4_rdma0`, 4-rail write striping `~2.8–3.0 GB/s`) + 1GbE wired control (`0.3 ms` RTT). Weights: `AngelSlim/Hy4-flash-GGUF` `Q4_K_M` (**100% untouched**), `--sessions 6 --context 524288`, `HY4_THINK=off`, `16 GiB/rank` L1 RAM + `64 GiB/rank` L2 NVMe cache. All timings are client wall-clock against `http://127.0.0.1:8080/v1`.

### 1. End-to-End Serving Benchmarks

| Workload | Specification | Initial Port (`b48` / `OFF`) | `v0.3.0` (`b63-step14`) | **`v0.4.0` (`b64-step15`)** | Speedup vs `b48` | Verification / Command |
|---|---|---:|---:|---:|---:|---|
| **Cold Prefill `16K`** | `18,340` tok (`HY4_CACHE_PROMPT=off`) | `859 t/s` | `1,458.3 t/s` | **`1,458.3 t/s` (`12.15–12.61 s`)** | **`1.70×`** | GPU + 88-op XDNA2 NPU · `hy4bench.py text 16384` |
| **Cold Prefill `48K`** | `54,822` tok (`HY4_CACHE_PROMPT=off`) | `792 t/s` | `1,451.5 t/s` | **`1,451.5 t/s` (`36.69–37.79 s`)** | **`1.83×`** | Input-space Engram RS (`10×` less RDMA) |
| **Mixed `4 dec + 16K`** | `T=516` single-pass + `512`-row NPU | — | `1,061.8 t/s` (`15.8s`) | **`1,109.6 t/s` (`+46%` vs `b62`)** | **`+46%` vs `b62`** | `mixed-bench.py parallel 4 128 16000` |
| **`1×4K` Greedy Code** | `4,350` tok prompt, `256` / `64` tok | `42.0 tok/s` | `57.3 tok/s` | **`60.0 tok/s`** | **`+43%`** | Bit-exact `sha256=6f6094b2c58153a6` |
| **`1×48K` Agent Decode** | Multi-turn coding (`agent-bench --long`) | `35.4 tok/s` | `61.3 tok/s` | **`65.3 tok/s` med (`warm_p50=0.18 s`)** | **`+84%`** | Narrow-`K` GEMV + pinned H2D + PLD |
| **`1×48K` Microbench** | `256` tok greedy `code` (`hy4bench`) | `40.8 tok/s` | `48.0 tok/s` | **`48.0 tok/s`** (`+7.1%` vs `Q8` head) | **`+18%`** | `hy4bench.py decode 256 48000 code` |
| **`6×Short` Saturated `code`** | `6 × 256` tok greedy `code` (`ptok=0`) | — | `132.6 tok/s` | **`195.1 tok/s` (`window 7.84 s`)** | **`+42.5%` vs `b63`** | `18->2` DFly2 batch fuse + `96-WG` SK=2 |
| **`6×48K` Saturated `code`** | `6 × 256` tok greedy `code` (`k=3`) | `58.9 tok/s` | `114.3 tok/s` | **`114.3 tok/s` (`126.1` stream sum)** | **`1.94×`** | `hy4bench.py conc 6 256 48000 code` |
| **`6×48K` Saturated `story`** | `6 × 256` tok prose (adaptive `Spec-K`) | — | `78.9 tok/s` | **`78.9 tok/s` (`18.74 s` window)** | **`+41%` vs `b62`** | Per-state `restored_logits` + Narrow-`K` GEMV |
| **`6×48K` Shared-Repo Agents** | `turns 48000 3 128 6 --shared` | `58.9 tok/s` | `136.4 tok/s` | **`135.0–136.4 tok/s` (`itl_p95=99 ms`)** | **`2.32×`** | `warm_p50=0.56s`, `turn_p50=3.3s` (`100%` L1 RAM) |
| **`67 GB` L2 Cache Boot** | `82K–96K` `.tps` files + `SendHello` | `143–420 s` | `1.42 s` | **`1.42–2.09 s` recover (`5.4 s` ready)** | **`-97%` wait** | `entries.meta` + 16-thread `OpenAt` |
| **Quality & Parity Gates** | API + Vision + Greedy + ViT | — | `49/49` (`121.9s`) | **`49/49 PASS` (`120.6 s`, `-14%` vs `b62`)** | — | `sha256=6f6094b2c58153a6` · ViT `cos=0.9999856` |

### 2. `118 W` APU Roofline & Heterogeneous GPU + XDNA2 NPU Progression (`4,096` tok / chunk)

Each `4,096`-token prefill chunk executes **`58.1 TFLOP`** of WMMA math per rank (`4.59` proj + `7.88` attn + `16.10` out + `29.0` 512-expert MoE/dense FFN + `0.50` Engram). At the sustained **`118.03 W`** socket wall (`2,181 MHz` = `35.73 TFLOP/s` ideal peak; **`~2,850–2,950 ms`** GPU-only practical floor), `b56-step7` first compressed GPU-only chunk latency by **40%** (`~97%` of the GPU-only roofline), after which **`v0.4.0` (`b64-step15`)** offloaded **`88` `Q8_0` operators (`2.00 GiB` Tier-0 arena)** onto the orthogonal **50-TOPS XDNA2 NPU** (`~2,808 ms/chunk` = **`1,458.3 tok/s`** cold; **`1,109.6 tok/s`** mixed `4 dec + 16K`):

| Stage (`4,096` tok eq.) | Baseline `OFF` (`4 × T=1024`) | `b56-step7` GPU-Only (`T=4096`) | **`v0.4.0` GPU + XDNA2 NPU** | Key Mechanism |
|---|---:|---:|---:|---|
| `engram` | `222 ms` | `79.7–84.6 ms` | **`~52–60 ms`** | Input-space FP16 RS (`10×` less RDMA) + async XDNA2 `engram_kv` (`4` layers) |
| `attn.proj` | `588 ms` | `326.8–331.8 ms` | **`326–331 ms`** | SP2 halving + `absorb_q_128x512` single WG + `-O3 -g0` |
| `attn.core` | `672 ms` | `582.6–597.1 ms` | **`580–595 ms`** | `idx.prep 29ms -> 1.0ms`, 2-half `SwaPrefill128`, 32-wave `MlaPrefillFast` |
| `attn.out` | `1,356 ms` | `725.6–730.4 ms` | **`~615–640 ms`** | 84-op XDNA2 `attn_gate + wo` offload + single-pass `wv_b` + 1-launch `hc_step_fused` |
| `ffn` (MoE + Dense) | `2,084 ms` | `1,214.2–1,229.5 ms` | **`~1,175–1,200 ms`** | Asymmetric `GU160` + 2-WG/WGP `DN160` (`168 VGPR`) + `<128,128>` GEMM + `q_lat1` overlap |
| **Chunk Total** | **`~4,940 ms`** | **`2,980.6–3,028.6 ms`** | **`~2,750–2,810 ms`** | **Breaks GPU-only `118 W` ceiling (`1,458 tok/s` cold · `1,110 tok/s` mixed)** |

> [!TIP]
> **Automatic Online Adaptive Speculation & Deep-Dive Guides**: In `v0.4.0`, single-stream requests run Top-2 DFly2 tree speculation (`Q4_K` draft head) + Rank-0 neuro-symbolic PLD (`65.3 tok/s` `1×48K` agent), while `N >= 2` concurrent batches automatically adapt `Spec-K` (`4 -> 3 -> 2 -> 0` with a `1/16` recovery probe — achieving **`195.1 tok/s`** on `6×short code` and **`78.9 tok/s`** on `6×48K story` without manual tuning; `/tmp/hy4-spec-k` and `/tmp/hy4-batch-spec-k` remain available for live overrides). Full kernel & architecture deep dives: [OPTIMIZATION.md](docs/hy4-flash/OPTIMIZATION.md) and the [Panoramic Operator & Kernel Guide](docs/hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.md).

---

## Architecture & Distributed Pipeline

<p align="center">
  <img src="assets/hy4/architecture.svg" alt="Dual Strix Halo TP2+SP2 Architecture" width="100%"/>
</p>

### Heterogeneous SP2 + XDNA2 NPU + Single-Inflight RDMA Pipeline (Per Layer, `T = 4,096`)

```mermaid
sequenceDiagram
    autonumber
    participant NPU0 as "Rank 0 XDNA2 NPU (88-Op)"
    participant R0 as "Rank 0 GPU [0..2047]"
    participant RDMA as "USB4 RDMA (usb4_rdma0)"
    participant R1 as "Rank 1 GPU [2048..4095]"
    participant NPU1 as "Rank 1 XDNA2 NPU (88-Op)"

    Note over R0,R1: SP2 sequence split halves non-head ops; input-space Engram FP16 RS cuts RDMA 10x + async NPU engram_kv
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
```

<details>
<summary><b>Zero-Spill <code>gfx1151</code> ELF Audit (<code>vsp=0, ssp=0</code> Across All Active Kernels) &amp; Native Model Capabilities</b></summary>

1. **Zero-Spill Device Audit**: Audited every active `gfx1151` kernel across all 25 offload bundles (`llvm-objcopy --dump-section=.hip_fatbin` + `llvm-readelf --notes`) — all active prefill, decode, MoE (`GU160`/`DN160-2WG`/`small512` 3-WG/WGP), attention, `Q4_K` draft head, batched DFly2 prep (`9 VGPR`), and XDNA2 NPU bridge kernels satisfy **`vsp = 0, ssp = 0`** and pass `hy4_ops_test` (`HY4_OPS_OK`). See [OPERATOR_OPTIMIZATION_GUIDE.md](docs/hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.md#11-panoramic-operator-source-reference-table) and [OPTIMIZATION.md](docs/hy4-flash/OPTIMIZATION.md#4-zero-spill-gfx1151-elf-register-audit--precision-guards).
2. **Native 4-Gear Reasoning (`chat_template` verified in GGUF)**: Hy4-Flash natively defines `['max', 'high', 'low', 'no_think']` (default `'high'`; note `'medium'` is not native and maps to `'high'`). Both OpenAI `reasoning_effort` (`none/low/high/max`) and `thinking: {type: enabled|disabled}` are supported with clean `reasoning_content` / `content` separation.
3. **OpenAI & Anthropic Endpoints**: Serves `/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `/v1/messages`, tool calling, strict `json_schema` (keeping batched speculative decoding active), and up to 8 images/request via SigLIP ViT (`--vision-max-pixels 16777216` for 4K images).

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
| `/tmp/hy4-no-step15` / `/tmp/hy4-no-step14` | Live fallback for Step 15 (PLD/mixed-NPU/narrow-K) or Step 14 (`Q4_K` head/adaptive `Spec-K`) A/B runs |
| `/tmp/hy4-prefill-slice` | Override chunk slice width live (e.g., `1024` vs default `4096`) |
| `/tmp/hy4-no-step7` | Live fallback to pre-Step-7 kernels & `T=1024` slicing for matched A/B runs |
| `/tmp/hy4-no-step6` / `/tmp/hy4-no-step6-policy` | Disable Step 6 kernels / renewal-reward cutoffs live |
| `/tmp/hy4-no-mixed` / `/tmp/hy4-mixed-debug` | Disable or trace mixed prefill-beside-decode passes |
| `/tmp/hy4-prefill-timing` / `/tmp/hy4-batch-timing` / `/tmp/hy4-ar-profile` | Enable detailed per-stage kernel & RDMA wait profiling |

```text
.
├── README.md                              # English overview, v0.4.0 benchmarks & quickstart
├── README.zh-CN.md                        # 简体中文总览、实测数据与快速上手
├── assets/hy4/                            # SVG hero banner, benchmark charts & topology diagram
├── ops/
│   ├── check-prereqs.sh                   # Preflight check (RDMA, memlock, routes, hashes & weights)
│   ├── env.example.sh                     # Cluster configuration template (copy to ops/env.sh)
│   ├── hy4-tp2.sh                         # Single-rank start / stop / status launcher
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
│   ├── hy4-flash/OPTIMIZATION.md          # Steps 1–15 roofline, SP2+XDNA2 & speculation timeline (EN)
│   ├── hy4-flash/OPTIMIZATION.zh-CN.md    # Steps 1–15 异构预填、投机解码与缓存隔离演进全记录 (ZH)
│   ├── hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.md       # Panoramic ROCm/HIP + XDNA2 operator guide (EN)
│   ├── hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.zh-CN.md # 算子优化思路与内核工程全景指南 (ZH)
│   ├── models/hy4-flash.md                # Model guide & v0.4.0 (b64-step15) summary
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
