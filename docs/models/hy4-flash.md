# Hy4-Flash

> **Release `v0.5.3` (`b75-step25-ttft-tpvit`):** See the repository [README](../../README.md) ([简体中文](../../README.zh-CN.md)), [OPTIMIZATION.md](../hy4-flash/OPTIMIZATION.md), and the [Panoramic Operator & Kernel Guide](../hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.md) ([简体中文](../hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.zh-CN.md)) for the full heterogeneous `gfx1151` GPU + 88-op XDNA2 NPU TP2+SP2 prefill, dedicated `Q4_K` DFly2 drafter + neuro-symbolic PLD, 100% lossless sampled/constrained speculative decoding, hardware-SDMA cache restore, hand-written ViT WMMA kernels (the `256×64` V3 FlashAttention with zero LDS score round-trip), a 16-thread direct `::pread` weight loader, and multi-session cache state isolation optimizations. Step 24 then pins the `288 MiB` fixed RDMA windows with pre-fault + `MADV_DONTFORK` + `mlock`, ports the upstream VMM refault brake and multi-turn retention fixes, and makes vision cheap: a `256 MiB` cross-request image-embedding LRU (`-23.7%` / `-46.1%` ViT prefill at `1024²` / `2048²`), lockstep multi-image TP2 data-parallel ViT (`-14.6%` on `2×1024²`, `-23.5%` on `2×2048²`), and a `16,384`-patch workspace pool. Step 25 is a **latency** step: token #1 is now previewed from per-session host logits locally on Rank 0 ahead of the blocking L1 capture (`48K code` disk-hit TTFT `3,605.2 -> 329.8 ms`, `10.9×`; `48K story` `5,209.3 -> 222.1 ms`, `23.5×`; `6×52K` leader `8,746.5 -> 430.5 ms`), the L1 backing pre-commits `4.00 GiB` in an idle boot window instead of growing beside live prefill (runtime `GrowAhead(2 GiB)` during `48K` prefill measured `-34%` and was reverted), and a **single** high-resolution image now splits all 27 ViT layers across both ranks — 8 attention heads/rank, a `2160 + 2144` 16-aligned FFN split, and a commutative BF16 AllReduce (`-13.5%` E2E TTFT at `2048²`, `-21.2%` at `3072²`, `0.0%` below the `8192`-patch gate).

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
HY4_MTP=1 HY4_DFLY_MODEL=/mnt/data4t/hy4/dfly2.safetensors \
HY4_SPEC_K=6 HY4_DRAFT_Q8=1 HY4_Q8_OUTPUT_HEAD=1 HY4_CHUNK_TOKENS=4096 \
./build-hy4-serve/gufo serve --host 0.0.0.0 --port 8080 llm \
  --model /mnt/data4t/hy4/Q4_K_M/Hy4-flash-Q4_K_M-00001-of-00002.gguf \
  --mmproj /mnt/data4t/hy4/mmproj-Hy4-flash-bf16.gguf \
  --vision-max-pixels 16777216 \
  --tp-world-size 2 --tp-rank 0 --tp-bootstrap-host 192.168.100.10 \
  --tp-bootstrap-port 18515 --tp-control-port 18516 --tp-control-token tp2m \
  --tp-rdma-device usb4_rdma0 --cache-ram-bytes 17179869184 \
  --cache-disk /mnt/data4t/hy4-cache/hy4-cache-l5-r0 \
  --cache-disk-bytes 68719476736 \
  --sessions 6 --context 524288 --think auto --speculative mtp
```

Six sessions of 512K (`6 × 512K`) fill the pair's `40 GB` state pool while keeping `16 GiB/rank` of L1 RAM prefix checkpoints (compact `64 KiB` block granularity, `54/54` hits under churn) plus `64 GiB/rank` L2 NVMe checkpoints recovered in **`0.375 s`** (`67.35 GB` / `91,284` entries, `discarded = 0`, exact per-rank `MADV_WILLNEED`) and `2.00 GiB/rank` of XDNA2 NPU `bfpgemm` weight arena (`88` operators). A dual-host cold boot now finishes `load_completed` in **`61.71 s`** and reports `READY` in **`64.61 s`** (with `backing_prepared = 4.00 GiB` pre-committed in `743 / 730 ms` during the idle boot window): the `16`-thread direct `::pread` loader no longer pays `mmap` faults, kernel readahead or TLB shootdowns, and the `288 MiB` fixed RDMA send/recv windows are now pre-faulted, `MADV_DONTFORK`-ed and `mlock`-ed before registration (`Locked: 147456 kB × 2` per host, `VmFlags: lo dc`), so memory compaction can never tear a registration down mid-exchange.

## Speed (`v0.5.3` · `b75-step25-ttft-tpvit`, Dual Strix Halo, `gfx1151` GPU + `XDNA2` NPU)

Verified on the final `v0.5.3` build (five-gate release run). Greedy decoding (`temperature 0`, `HY4_THINK=off`, trunk `Q4_K_M` 100% untouched) unless marked sampled:

| Workload | `v0.5.3` (`b75-step25-ttft-tpvit`) Measured | Notes |
| --- | --- | --- |
| Cold prefill, `16K` | **`1,433.8 tok/s`** (`prefill_tps 1,448.1`) | 88-op XDNA2 NPU offload breaks the GPU-only `118 W` ceiling |
| Cold prefill, `48K` | **`1,431.1 tok/s`** (`prefill_tps 1,467.5`, single-run peak `1,515.6`) | Peak `1,526.0 tok/s` was set by `v0.5.1`; input-space Engram RS (`10×` less RDMA) |
| Cold prefill, `128K` (`140,552` tok) | **`1,303+ tok/s`** (`107.8 s` @ `b56`) | **`2.03×`** vs baseline (`218.49 s`) |
| **`50K` NVMe disk-hit TTFT** (`48K code` / `48K story` / `6×52K` leader) | **`329.8` / `222.1` / `430.5 ms`** | First-token preview before the blocking L1 capture: **`10.9×` / `23.5×` / `20.3×`** (`cache_restore_ms = 317.7 / 208.7 ms`, `ttft - queue = 0.0 / 0.1 ms`, `6×52K` wall `15.34 -> 5.47 s`) |
| Warm TTFT (`48K code` RAM hit / `6×48K` `warm_p50` / `conc 6` `ttft_max`) | **`70 ms`** / **`0.38 s`** / **`0.05 s`** | **`-43.5%`** (same exact hash `b5b55958bb9d84e9`) / **`-20.8%`** (`p95 0.39 s`) / **`3.2×`** (`0.16 -> 0.05 s`) |
| Mixed prefill, `4 dec + 16K` (`T=516`) | **`1,176.4 tok/s`** (`15.2 s`, `mixed_passes = 7`) | Single-pass `T=512..1023` + `512`-row XDNA2 NPU split (`benchmarks/mixed-bench.py`) |
| `1×4K` greedy code decode | **`63.9 tok/s`** (Gate 1 run) | Single-stream tree speculation + `Q4_K` draft head; the `48K code` / `48K story` decode structure is unchanged from `v0.5.2` (`49.1` / `28.8 tok/s`) |
| Warm `6×48K` shared-repo agent decode | **`155.2 tok/s`** (`31.2`/stream) | `warm_p50/p95 = 0.38/0.39 s`, `turn_p50/p95 = 2.9/3.1 s`, `itl_p95 = 86 ms`, `wall = 9 s`, `cached = 100%` |
| Concurrency-6 decode (`6×0` code) | **`231.8 tok/s`** (`38.6`/stream, `ttft_max = 0.05 s`) | Short-session saturated pool |
| Sampled (`temp=0.7`, `top_p=0.95`, same-boot ABBA) | **`36.1` / `56.4` / `57.2` / `109.5 tok/s`** (`1×` code / `2×` sampled / `2×` mixed / `6×` sampled) | **`+80% .. +440%`** vs the serial non-speculative fallback; `6×` sampled reaches `94.1%` of greedy (measured on `v0.5.0`, path unchanged since) |
| Vision prefill, single `2048×2048` / `3072×3072` (cold ViT, LRU OFF) | **`4,769.1` / `13,351.4 ms`** | Single-image TP2 parallel ViT: **`-745.5 ms` / `-13.5%`** and **`-3.58 s` / `-21.2%`** E2E TTFT (pure ViT `-28.1%` at `2048²`); `1024×1024` stays `1,231.9 -> 1,233.9 ms` (**`0.0%`**, below the `8192`-patch gate) |
| Vision prefill, `1024×1024` / `2048×2048` (same-boot ABBA, KV cache MISS) | **`962.2` / `2,907.0 ms`** | `256 MiB` embedding LRU: **`-298.1 ms` / `-23.7%`** and **`-2,488.6 ms` / `-46.1%` / `1.86×`**, `exact_match=True` (measured on `v0.5.2`, path unchanged) |
| Multi-image vision, `2×1024²` / `1024²+512²` / `2×2048²` (LRU OFF) | **`1,894.5` / `1,391.3` / `8,240.4 ms`** | Lockstep multi-image TP2 data-parallel ViT: **`-14.6%` / `-3.2%` / `-23.5%`**, all `exact_match=True` |
| Mid-T SP2 prefill (`T = 312..872`) | **`-11.3% .. -18.2%` TTFT** | `Step22Sp2MinTokens() = 256`, `sp2_align = 16` |
| Dual-host cold boot | **`61.71 s`** (`READY` at `64.61 s`) | Rank 0 `15.75 s` / `3,058 MiB/s`, Rank 1 `52.52 s` / `917 MiB/s`; `backing_prepared = 4.00 GiB` (`743 / 730 ms`); 16-thread direct `::pread` loader + pre-faulted `mlock`-ed RDMA chassis |
| L2 NVMe cache recovery (`67.35 GB`, `91,284` entries) | **`0.375 s`** | `entries.meta` + 16-thread `OpenAt` + exact `SendHello`, `discarded = 0` |
| API + multimodal regression | **`49/49 PASS` in `64.0 s`** | 30 text/tool/strict-JSON + 19 multimodal checks, plus `4/4` exact greedy hashes (`essay decode 40.99 tok/s`) |
| Idle power (both hosts) | **`15.65 W`** (min `13.08 W`) / **`13.64 W`** (min `13.00 W`) | Zero GPU page faults, zero toggle flips |

Greedy hashes stay bit-exact (`6f6094b2c58153a6`, `bde5b43a5e7985b2`, `b5b55958bb9d84e9`, `f666668cbdeaa821`), the sampled sampler is unbiased across 30 trials, and the ViT parity oracle scores `cos = 0.9999676–0.9999697` with 0 NaNs (`rel_l2 = 7.88e-3` at `1024²`, `8.11e-3` at `2048²`). The Step 25 single-image TP2 split keeps `hidden` bit-identical across both ranks (commutative FP32 reduction of BF16 halves), so it changes scheduling, never numerics. Earlier-checkpoint numbers are recorded in [OPTIMIZATION.md](../hy4-flash/OPTIMIZATION.md).

See [OPTIMIZATION.md](../hy4-flash/OPTIMIZATION.md), [OPERATOR_OPTIMIZATION_GUIDE.md](../hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.md), and [internal/models/hy4-flash/BENCHMARKS.md](../internal/models/hy4-flash/BENCHMARKS.md) for roofline derivation, ablation controls, and earlier checkpoints.

## Images

Gufo discovers the sidecar next to the model or accepts `--mmproj PATH`. PNG, JPEG, WebP, BMP, and GIF (first frame) are supported, up to eight images per request (`detail: low` caps the longest edge at 512 px). At one token per 32 × 32 pixels, `--vision-max-pixels 16777216` preserves full 4K detail (16,512 tokens) via bilinear interpolation of SigLIP's 128 × 128 positional grid.

## Tests

```sh
ctest -R "hy4_flash|image_decode|png_decode|openai_chat|json_constraint|tp_executor|tp_peer_store"
```

Against a live TP2 pair, verification scripts live in [`benchmarks/`](../../benchmarks/):
- [`benchmarks/verify-harness.py`](../../benchmarks/verify-harness.py): 49 API checks (30 text/tool/strict-JSON + 19 multimodal image checks) — **`49/49 PASS` in `64.0 s`** on `v0.5.3` (`75.9 s` on `v0.5.2`, `70.6 s` on `v0.5.1`, `78.0 s` on `v0.5.0`, `2.36×` faster than `150.9 s` at `b48`; `essay decode 40.99 tok/s`).
- [`benchmarks/hy4bench.py`](../../benchmarks/hy4bench.py): deterministic greedy text gate (`sha256=6f6094b2c58153a6`), prefill/decode/conc/needle suites.
- [`benchmarks/agent-bench.py`](../../benchmarks/agent-bench.py): multi-turn shared-repository coding agent benchmarks.
- [`benchmarks/mixed-bench.py`](../../benchmarks/mixed-bench.py): interleaved cold prefill + concurrent decoding (`parallel` / `short` / `suite`) harness.
- [`benchmarks/check_vit_parity.py`](../../benchmarks/check_vit_parity.py): SigLIP ViT parity oracle (`cos = 0.9999676–0.9999697`, `rel_l2 = 7.88e-3` at `1024²` / `8.11e-3` at `2048²` on the `v0.5.1` `FusedAttentionHy4WmmaV3` kernels, 0 NaNs, newline tokens exact).

See [`internal/models/hy4-flash/QUALITY.md`](../internal/models/hy4-flash/QUALITY.md) for what these gates cover.

## Architecture & Limits

- Tuned specifically for `Q4_K_M`, 2-host TP2+SP2, and AMD Strix Halo (`gfx1151` + `RyzenAI-npu5` XDNA2 NPU).
- At `118 W` APU sustained socket limit (`sclk = 2,181 MHz`, `35.73 TFLOP/s` FP16 WMMA per rank), GPU-only cold prefill reaches `~2,981 ms / 4,096 tok` (~97% roofline), while heterogeneous 88-operator XDNA2 NPU offload pushes throughput past the GPU-only wall to **`1,431.1 tok/s`** (`48K`, `v0.5.3`; peak `1,526.0` in `v0.5.1`). Vision prefill is likewise bound by the `BF16` ViT kernels rather than the trunk: after replacing the `hipblasGemmEx` scalar-FMA fallback with `Bf16GemmWmmaHy4` / `FusedAttentionHy4Wmma` and re-tiling attention as `FusedAttentionHy4WmmaV3` (`256×64`, `18.1–19.0 TFLOPS`, `1.60×` over the `64×64` V2 kernel and `2.34×` over the scalar fallback, total ViT kernel time `2,522 ms` at `2048²`), `v0.5.2` stops paying it at all for a repeated image: the `256 MiB` embedding LRU puts a hit at `1.3–5.2 ms` with 0 GPU launches, and a two-image request splits its encodes across the two ranks (lockstep even/odd split with `<= 24 MiB` RDMA chunks). `v0.5.3` adds the shape that data parallelism cannot split — a **single** large image — by sharding each of the 27 ViT layers across both ranks (`8` attention heads/rank, a `2160 + 2144` 16-aligned FFN split, an 8-byte lockstep cache decision and a commutative BF16 AllReduce): `-13.5%` E2E TTFT at `2048²`, `-21.2%` at `3072²`, and exactly `0.0%` below the `8192`-patch gate. A `2×` `sP` double-buffered V3.5 attention (`LDS = 47,616 B`, `SCR = 0`), `POSIX_FADV_RANDOM` on the cold-boot reader, greedy adaptive `Spec-K` (`-1.0%`, plus a greedy-hash rebase across the verify `T` regime) and a runtime `GrowAhead(2 GiB)` beside live `48K` prefill (`-34%`) were all measured slower and rejected.
- See [`hy4-flash/PORTING.md`](hy4-flash/PORTING.md), [`internal/models/hy4-flash/EXPERIMENTS.md`](../internal/models/hy4-flash/EXPERIMENTS.md), [OPTIMIZATION.md](../hy4-flash/OPTIMIZATION.md), and [OPERATOR_OPTIMIZATION_GUIDE.md](../hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.md) for geometry, zero-spill ELF register audits, and rejected experiments.
