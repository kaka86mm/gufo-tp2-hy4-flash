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
  Production <b>TP2 + SP2</b> inference port and full-stack <code>gfx1151</code> kernel suite for <b>Tencent Hy4-Flash</b> (<code>156.8 GiB Q4_K_M</code>) across two <b>AMD Strix Halo</b> workstations over USB4/TB4 RDMA.<br/>
  Built on <a href="https://github.com/gufo-org/gufo">Gufo</a> (MIT) with <code>6 × 512K</code> concurrent sessions, 4-gear native reasoning (<code>no_think / low / high / max</code>), 4K SigLIP vision, DFly2 WMMA speculative decoding, and tiered L1 RAM + L2 NVMe prefix caching.
</p>

---

## Why Dual Strix Halo + Why This Repo

- **Too large for one box, fast across two**: Hy4-Flash `Q4_K_M` weights span **`156.79 GiB`** (`92.0 GB` trunk + MTP head + `63.36 GB` `F8_E4M3` Engram lookup table), plus `1.7 GB` DFly2 drafter, `1.0 GB` SigLIP vision sidecar, and `~40 GB` for `6 × 512K` KV/indexer state. Splitting across two 128 GB Strix Halo hosts gives **`256 GB`** unified LPDDR5X and leaves **`16 GiB/rank`** for instant L1 RAM prefix checkpoints.
- **2.03× faster 128K cold prefill (`b56-step7`)**: Combines explicit `-O3 -g0` HIP device codegen, **TP2 Sequence Parallelism (SP2)** (`[0..2047]` | `[2048..4095]`), single-inflight RDMA compute/transfer overlap, and zero-spill WMMA kernels (`32/32` ELF-audited symbols `vsp=0, ssp=0`) to hit **`1,385 tok/s`** (`16K`) and **`1,303 tok/s`** (`128K`) — **~97% of the `118 W` APU socket roofline**.
- **2.63× higher 6-agent coding throughput**: TP2-sharded 5-layer **DFly2** block-diffusion drafter (`DflyMlaBlockKernel`), fused zero-DRAM **`hy4_head_argmax`**, and renewal-reward acceptance thresholds deliver **`49.2 tok/s`** single-stream (`1×48K`) and **`155.0 tok/s`** aggregate (`28.2 tok/s`/stream, `11.2 s` turn P50) on `6×48K` coding agent traffic.
- **Zero-guess reproducibility**: Every benchmark row is backed by [`benchmarks/`](benchmarks/) harnesses, deterministic greedy parity (`sha256=6f6094b2c58153a6`), ViT numerical parity (`cos=0.9999856`), and **`49/49`** API + multimodal regression checks.

---

## Measured Performance (`b56-step7`)

<p align="center">
  <img src="assets/hy4/bench-en.svg" alt="Hy4-Flash TP2+SP2 Measured Benchmark Comparison" width="100%"/>
</p>

> [!NOTE]
> **Testbed & Methodology**: 2× AMD Ryzen AI MAX+ 395 (`40 CUs / gfx1151` per rank, 128 GB unified LPDDR5X, Ubuntu Linux, ROCm 7.2.4) linked by USB4/TB4 RDMA (`usb4_rdma0`, `~2.8–3.0 GB/s`) + 1GbE wired control (`0.3 ms` RTT). Under continuous cold prefill, APU socket power saturates at **`118.03 W`** (`sclk = 2,181 MHz` -> `35.73 TFLOP/s` FP16 WMMA peak/rank). Weights: `AngelSlim/Hy4-flash-GGUF` `Q4_K_M`, `--sessions 6 --context 524288`, `HY4_THINK=off`, `16 GiB/rank` L1 RAM + `64 GiB/rank` L2 NVMe cache. All timings are client wall-clock against `http://127.0.0.1:8080/v1`.

### 1. End-to-End Serving Benchmarks

| Workload | Specification | Initial Port (`b48` / `OFF`) | **`b56-step7` (`ON`)** | Speedup | Verification / Command |
|---|---|---:|---:|---:|---|
| **Cold Prefill `16K`** | `17,904` tok (`seed=7111`, `cached=0`) | `20.84 s` (`859 t/s`) | **`12.93 s` (`1,385 t/s`)** | **`1.61×`** | Bit-exact (`d7336584ec2f4cf8`) · `hy4bench.py prefill` |
| **Cold Prefill `48K`** | `52,845` tok (`agent-bench --fresh`) | `66.73 s` (`792 t/s`) | **`38.82 s` (`1,361 t/s`)** | **`1.72×`** | `cached=0` cold · `agent-bench.py --fresh` |
| **Cold Prefill `128K`** | `140,552` tok (`agent-bench --fresh`) | `218.49 s` (`643 t/s`) | **`107.84 s` (`1,303 t/s`)** | **`2.03×`** | Flat scaling · `agent-bench.py turns 128000 ...` |
| **Cold Prefill `510K`** | `509,950` tok (`b17` baseline) | — | **`~600 s` (`840–850 t/s`)** | — | L2 NVMe restore: `11.1–28.8 s` (`128K`: `1.3–1.7 s`) |
| **`1×48K` Agent Decode** | 300-tok coding turns, L1 RAM hit | `35.4 tok/s` | **`48.0–49.2 tok/s`** | **`+39%`** | `itl_p95=93 ms` · `agent-bench.py turns 48000 3 300 1` |
| **`1×48K` Microbench** | `code` / `count` / `story` (greedy) | `40.8` / `77.4` / `27.1` | **`45.5` / `82.0` / `26.6`** | **`+12%`** | `hy4bench.py decode 256 48000 code` |
| **`6×48K` 6-Agent Pool** | Aggregate / per-stream median | `58.9` / `12.3 tok/s` | **`155.0` / `28.2 tok/s`** | **`2.63×`** | `100%` L1 RAM (`warm p50=0.62s`) · `agent-bench.py ... 6 --shared --long` |
| **`6×48K` Turn Latency** | `turn_p50` / `turn_p95` (300 tok) | `19.3 s` / `27.5 s` | **`11.2 s` / `12.5 s`** | **`-42%`** | 0 stream errors across soak windows |
| **Quality & Parity Gates** | API + Vision + Greedy + ViT | — | **`49/49 PASS`** | — | `sha256=6f6094b2c58153a6` · ViT `cos=0.9999856` |

### 2. `118 W` APU Roofline & Per-Chunk (`4,096` tok) Stage Breakdown

Each `4,096`-token prefill chunk executes **`58.1 TFLOP`** of WMMA math per rank (`4.59` proj + `7.88` attn + `16.10` out + `29.0` 512-expert MoE/dense FFN + `0.50` Engram). At the sustained **`118.03 W`** socket wall (`2,181 MHz` = `35.73 TFLOP/s` ideal peak; **`~2,850–2,950 ms`** practical floor with quantized dequant + RDMA/Engram tail), `b56-step7` cuts per-chunk latency by **40%**:

| Stage (`4,096` tok eq.) | Baseline `OFF` (`4 × T=1024`) | **`b56-step7` (`T=4096`)** | Reduction | Key Mechanism |
|---|---:|---:|---:|---|
| `engram` | `222 ms` | **`79.7–84.6 ms`** | **`-62%`** | Cross-layer async NVMe gather hidden behind Dense FFN & `q_moe_in` |
| `attn.proj` | `588 ms` | **`326.8–331.8 ms`** | **`-44%`** | SP2 halving + `absorb_q_128x512` single WG + `-O3 -g0` |
| `attn.core` | `672 ms` | **`582.6–597.1 ms`** | **`-13%`** | `idx.prep 29ms -> 1.0ms`, `SwaPrefill128`, 32-wave `MlaPrefillFast` |
| `attn.out` | `1,356 ms` | **`725.6–730.4 ms`** | **`-46%`** | Single-pass `wv_b + attn_gate`, FP16 RS, 1-launch `hc_step_fused` |
| `ffn` (MoE + Dense) | `2,084 ms` | **`1,214.2–1,229.5 ms`** | **`-42%`** | Asymmetric `GU160` + `DN128` experts, `q_lat1` overlap (`wait -56.7%`) |
| **Chunk Total** | **`~4,940 ms`** | **`2,980.6–3,028.6 ms`** | **`-40%`** | **`~97%` of practical `118 W` roofline** |

> [!TIP]
> **Throughput vs. Single-User Latency Trade-off**: DFly2 speculation shines in single-user and balanced multi-agent turns (`1×48K`: `19.7 -> 49.2 tok/s`; `6×48K` with `batch_min_accept=0.15`: `155.0 tok/s`). If running pure max-saturation non-speculative throughput tests, set `HY4_SPEC_K=0` (`0` restart needed via `/tmp/hy4-spec-k`). Deep dive: [OPTIMIZATION.md](docs/hy4-flash/OPTIMIZATION.md).

---

## Architecture & Distributed Pipeline

<p align="center">
  <img src="assets/hy4/architecture.svg" alt="Dual Strix Halo TP2+SP2 Architecture" width="100%"/>
</p>

### SP2 Single-Inflight RDMA Overlap Pipeline (Per Layer, `T = 4,096`)

```mermaid
sequenceDiagram
    autonumber
    participant R0 as "Rank 0 GPU [0..2047]"
    participant RDMA as "USB4 RDMA (usb4_rdma0)"
    participant R1 as "Rank 1 GPU [2048..4095]"

    Note over R0,R1: SP2 sequence split halves all non-head ops (iHC, wq_a, wkv_a, Indexer, Router, Dense FFN)
    R0->>R1: Async q_pack (own_qr_f16 + kv_f16 + idx weights)
    activate RDMA
    Note over R0,R1: GPU executes wq_b(own) + absorb_q(own) + idx_q_b(own) in parallel
    deactivate RDMA

    R0->>R1: Async q_norm (12 MiB)
    activate RDMA
    Note over R0,R1: GPU executes wq_b(peer) + absorb_q(peer) + SWA/MLA Attention Core
    deactivate RDMA

    Note over R0,R1: Single-pass wv_b + attn_gate -> wo(peer) FP16 ReduceScatter
    R0-->>R1: Exchange wo(peer) shards overlapped with wo(own)
    Note over R0,R1: 1-launch hy4_hc_step_fused_f16 -> asymmetric GU160/DN128 MoE + q_lat1 overlap
```

<details>
<summary><b>Zero-Spill <code>gfx1151</code> ELF Audit (32/32 Symbols <code>vsp=0, ssp=0</code>) &amp; Native Model Capabilities</b></summary>

1. **Zero-Spill Device Audit**: Audited every compiled `gfx1151` kernel object (`clang-offload-bundler` + `llvm-readelf --notes`) — all 32 target symbols satisfy **`vsp = 0, ssp = 0`** and pass `hy4_ops_test` (`HY4_OPS_OK`). See [OPTIMIZATION.md](docs/hy4-flash/OPTIMIZATION.md#4-zero-spill-gfx1151-elf-register-audit--precision-guards) for the full VGPR/SGPR/LDS table.
2. **Native 4-Gear Reasoning (`chat_template` verified in GGUF)**: Hy4-Flash natively defines `['max', 'high', 'low', 'no_think']` (default `'high'`; note `'medium'` is not native and maps to `'high'`). Both OpenAI `reasoning_effort` (`none/low/high/max`) and `thinking: {type: enabled|disabled}` are supported with clean `reasoning_content` / `content` separation.
3. **OpenAI & Anthropic Endpoints**: Serves `/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `/v1/messages`, tool calling, strict `json_schema` (keeping batched speculative decoding active), and up to 8 images/request via SigLIP ViT (`--vision-max-pixels 16777216` for 4K images).

</details>

---

## Quickstart

### 1. Prerequisites
- Two AMD Strix Halo hosts (`Ryzen AI MAX+ 395`, `gfx1151`, 128 GB unified memory) running Ubuntu with **ROCm 7.2+** and **USB4/TB4 RDMA** (`usb4_rdma0`) plus a **wired Ethernet** control link (`0.3 ms` RTT).
- For USB4/TB4 RDMA kernel & interface setup, follow **[kaka86mm/gufo-tp2-tb4-rdma](https://github.com/kaka86mm/gufo-tp2-tb4-rdma)** and verify `ibv_devinfo -d usb4_rdma0` reports `PORT_ACTIVE`.

### 2. Model Weights & Per-Rank Memory Budget

Place the exact same files on fast NVMe on both hosts (for example `/mnt/data4t/hy4/` on Rank 0 and `/mnt/data1t/hy4/` on Rank 1):

| Artifact | Size | Role | Source |
|---|---:|---|---|
| `Hy4-flash-Q4_K_M-00001-of-00002.gguf` | `92.0 GB` | Trunk + MTP head | [`AngelSlim/Hy4-flash-GGUF`](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) |
| `Hy4-flash-Q4_K_M-00002-of-00002.gguf` | `63.4 GB` | `F8_E4M3` Engram table (NVMe-mapped) | [`AngelSlim/Hy4-flash-GGUF`](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) |
| `mmproj-Hy4-flash-bf16.gguf` | `1.0 GB` | SigLIP ViT + 2×2 merge vision sidecar | [`AngelSlim/Hy4-flash-GGUF`](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) |
| `dfly2.safetensors` | `1.7 GB` | 5-layer block-diffusion drafter | [`tencent/Hy4-flash`](https://huggingface.co/tencent/Hy4-flash) |

**Per-Rank Unified Memory Footprint (`6 × 512K` Pool)**:
- **Device GTT Weights**: `7.67 GiB` replicated (attention/embed/head/norm) + `45.05 GiB` routed MoE expert shard + `0.97 GiB` SigLIP + `0.50 GiB` `mlock` Engram ring cache + `~0.14 GiB` TP2 DFly2 shard ≈ **`54 GiB`** static + **`~20 GiB`** shared state/KV pool (`67.9 GiB` active GTT before traffic growth) + **`16 GiB`** L1 RAM prefix checkpoints.
- **Engram NVMe Shard**: `330,003,208` rows (`29.5 GiB` per rank) streamed asynchronously via `pread` without pinning full RAM.

### 3. Build on Both Hosts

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

*(Optional unit tests: add `-DBUILD_TESTING=ON` and run `ctest -R "hy4_flash|image_decode|png_decode|openai_chat|json_constraint|tp_executor"` plus `./build-*/extensions/build/hy4_flash/build/hy4_ops_test`.)*

### 4. Configure & Launch TP2+SP2 Pair

> [!IMPORTANT]
> `--cache-disk` directories **must be real directories** (not symlinks). Ensure passwordless SSH works from Rank 0 to Rank 1 for [`ops/start-pair.sh`](ops/start-pair.sh).

```bash
cp ops/env.example.sh ops/env.sh
# Edit ops/env.sh on Rank 0 (and sync to Rank 1):
#   HY4_TP_HOST=<rank0-wired-ip>   HY4_PEER=<rank1-wired-ip>
#   HY4_BIN_R0 / HY4_BIN_R1 / HY4_MODEL_R0 / HY4_MODEL_R1 / HY4_CACHE_DIR_R0 / HY4_CACHE_DIR_R1

./ops/start-pair.sh
# Prints startup lines and waits for "pair up" on http://127.0.0.1:8080/v1/models
```

Or check status / stop cleanly (flushing L2 NVMe checkpoints before exit):
```bash
./ops/hy4-tp2.sh status 0
./ops/hy4-tp2.sh stop 0 && ssh "$HY4_PEER" "$PWD/ops/hy4-tp2.sh stop 1"
```

### 5. Verify & Benchmark

```bash
# 1. 49-item functional + vision regression gate (expected: 0 failures)
HY4_THINK=off python3 benchmarks/verify-harness.py

# 2. Bit-exact deterministic greedy parity gate (expected: sha256=6f6094b2c58153a6)
HY4_THINK=off HY4_CACHE_PROMPT=off python3 benchmarks/hy4bench.py text 4096 11 64 code

# 3. 16K/48K/128K cold prefill & 1x48K / 6x48K coding agent suite
HY4_THINK=off python3 benchmarks/agent-bench.py turns 48000 3 300 6 --shared --long
HY4_THINK=off python3 benchmarks/agent-bench.py turns 128000 1 128 1 --fresh
```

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
| `/tmp/hy4-spec-k` / `/tmp/hy4-batch-spec-k` | Override draft speculation depth (`0` disables speculation for pure throughput) |
| `/tmp/hy4-prefill-slice` | Override chunk slice width live (e.g., `1024` vs default `4096`) |
| `/tmp/hy4-no-step7` | Live fallback to pre-Step-7 kernels & `T=1024` slicing for matched A/B runs |
| `/tmp/hy4-no-step6` / `/tmp/hy4-no-step6-policy` | Disable Step 6 kernels / renewal-reward cutoffs live |
| `/tmp/hy4-no-mixed` / `/tmp/hy4-mixed-debug` | Disable or trace mixed prefill-beside-decode passes |
| `/tmp/hy4-prefill-timing` / `/tmp/hy4-batch-timing` / `/tmp/hy4-ar-profile` | Enable detailed per-stage kernel & RDMA wait profiling |

```text
.
├── README.md                              # English overview, benchmarks & quickstart
├── README.zh-CN.md                        # 简体中文总览、实测数据与快速上手
├── assets/hy4/                            # SVG hero banner, benchmark charts & topology diagram
├── ops/
│   ├── env.example.sh                     # Cluster configuration template (copy to ops/env.sh)
│   ├── hy4-tp2.sh                         # Single-rank start / stop / status launcher
│   └── start-pair.sh                      # Coordinated dual-host TP2+SP2 startup script
├── benchmarks/
│   ├── verify-harness.py                  # 49 API + multimodal vision regression tests
│   ├── hy4bench.py                        # Prefill / decode / conc / needle / deterministic hash gate
│   ├── agent-bench.py                     # Multi-turn shared-repo coding agent simulator
│   ├── baseline.py                        # Reproducible 5-row before/after baseline runner
│   └── check_vit_parity.py                # SigLIP ViT numerical oracle (numpy/torch)
├── docs/
│   ├── hy4-flash/OPTIMIZATION.md          # Step 6 & 7 roofline, SP2 RDMA & ELF audit (EN)
│   ├── hy4-flash/OPTIMIZATION.zh-CN.md    # Step 6 & 7 功耗墙、SP2 流水线与零溢出审计 (ZH)
│   ├── models/hy4-flash.md                # Model guide & updated b56-step7 summary
│   ├── models/hy4-flash/PORTING.md        # Original geometry, GGUF tensors & porting log
│   └── UPSTREAM-GUFO.md                   # Original upstream Gufo README
└── src/models/hy4_flash/                  # Hy4-Flash engine, TP2+SP2 pipeline & ROCm/HIP kernels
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
