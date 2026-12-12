# Hy4-Flash

> **Release `v0.5.2` (`b74-step24-ux-vmm-vit`):** See the repository [README](../../README.md) ([简体中文](../../README.zh-CN.md)), [OPTIMIZATION.md](../hy4-flash/OPTIMIZATION.md), and the [Panoramic Operator & Kernel Guide](../hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.md) ([简体中文](../hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.zh-CN.md)) for the full heterogeneous `gfx1151` GPU + 88-op XDNA2 NPU TP2+SP2 prefill, dedicated `Q4_K` DFly2 drafter + neuro-symbolic PLD, 100% lossless sampled/constrained speculative decoding, hardware-SDMA cache restore, hand-written ViT WMMA kernels (the `256×64` V3 FlashAttention with zero LDS score round-trip), a 16-thread direct `::pread` weight loader, and multi-session cache state isolation optimizations. Step 24 then pins the `288 MiB` fixed RDMA windows with pre-fault + `MADV_DONTFORK` + `mlock`, ports the upstream VMM refault brake and multi-turn retention fixes, and makes vision cheap: a `256 MiB` cross-request image-embedding LRU (`-23.7%` / `-46.1%` ViT prefill at `1024²` / `2048²`), lockstep multi-image TP2 data-parallel ViT (`-14.6%` on `2×1024²`, `-23.5%` on `2×2048²`), and a `16,384`-patch workspace pool.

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

Six sessions of 512K (`6 × 512K`) fill the pair's `40 GB` state pool while keeping `16 GiB/rank` of L1 RAM prefix checkpoints (compact `64 KiB` block granularity, `54/54` hits under churn) plus `64 GiB/rank` L2 NVMe checkpoints recovered in **`0.272 s`** (`67.52 GB` / `93,903` entries, `discarded = 0`, exact per-rank `MADV_WILLNEED`) and `2.00 GiB/rank` of XDNA2 NPU `bfpgemm` weight arena (`88` operators). A dual-host cold boot now finishes `load_completed` in **`60.73 s`** and reports `READY` in **`65 s`**: the `16`-thread direct `::pread` loader no longer pays `mmap` faults, kernel readahead or TLB shootdowns, and the `288 MiB` fixed RDMA send/recv windows are now pre-faulted, `MADV_DONTFORK`-ed and `mlock`-ed before registration (`Locked: 147456 kB × 2` per host, `VmFlags: lo dc`), so memory compaction can never tear a registration down mid-exchange.

## Speed (`v0.5.2` · `b74-step24-ux-vmm-vit`, Dual Strix Halo, `gfx1151` GPU + `XDNA2` NPU)

Verified on the final `v0.5.2` build (five-gate release run). Greedy decoding (`temperature 0`, `HY4_THINK=off`, trunk `Q4_K_M` 100% untouched) unless marked sampled:

| Workload | `v0.5.2` (`b74-step24-ux-vmm-vit`) Measured | Notes |
| --- | --- | --- |
| Cold prefill, `16K` | **`1,436.9 tok/s`** | 88-op XDNA2 NPU offload breaks the GPU-only `118 W` ceiling |
| Cold prefill, `48K` | **`1,481.1 tok/s`** | Peak `1,526.0 tok/s` was set by `v0.5.1`; input-space Engram RS (`10×` less RDMA) |
| Cold prefill, `128K` (`140,552` tok) | **`1,303+ tok/s`** (`107.8 s` @ `b56`) | **`2.03×`** vs baseline (`218.49 s`) |
| Mixed prefill, `4 dec + 16K` (`T=516`) | **`1,249.2 tok/s`** (`14.3 s`) | Single-pass `T=512..1023` + `512`-row XDNA2 NPU split (`benchmarks/mixed-bench.py`) |
| `1×4K` greedy code decode | **`63.2 tok/s`** (`48K code 49.1`, `48K story 28.8`) | Single-stream tree speculation + `Q4_K` draft head; both `48K` figures are all-time highs |
| Warm `6×48K` shared-repo agent decode | **`153.4 tok/s`** (`32.1`/stream) | `turn_p50 = 2.9 s`, `itl_p95 = 85 ms` |
| Concurrency-6 decode (`6×0` code) | **`232.1 tok/s`** (`38.7`/stream) | Short-session saturated pool |
| Sampled (`temp=0.7`, `top_p=0.95`, same-boot ABBA) | **`36.1` / `56.4` / `57.2` / `109.5 tok/s`** (`1×` code / `2×` sampled / `2×` mixed / `6×` sampled) | **`+80% .. +440%`** vs the serial non-speculative fallback; `6×` sampled reaches `94.1%` of greedy (measured on `v0.5.0`, path unchanged since) |
| Vision prefill, `1024×1024` / `2048×2048` (same-boot ABBA, KV cache MISS) | **`962.2` / `2,907.0 ms`** | `256 MiB` embedding LRU: **`-298.1 ms` / `-23.7%`** and **`-2,488.6 ms` / `-46.1%` / `1.86×`**, `exact_match=True` |
| Multi-image vision, `2×1024²` / `1024²+512²` / `2×2048²` (LRU OFF) | **`1,894.5` / `1,391.3` / `8,240.4 ms`** | Lockstep multi-image TP2 data-parallel ViT: **`-14.6%` / `-3.2%` / `-23.5%`**, all `exact_match=True` |
| Mid-T SP2 prefill (`T = 312..872`) | **`-11.3% .. -18.2%` TTFT** | `Step22Sp2MinTokens() = 256`, `sp2_align = 16` |
| Dual-host cold boot | **`60.73 s`** (`READY` at `65 s`) | Rank 0 `15.87 s` / `3,035 MiB/s`, Rank 1 `53.07 s` / `907 MiB/s`; 16-thread direct `::pread` loader + pre-faulted `mlock`-ed RDMA chassis |
| L2 NVMe cache recovery (`67.52 GB`, `93,903` entries) | **`0.272 s`** | `entries.meta` + 16-thread `OpenAt` + exact `SendHello`, `discarded = 0` |
| API + multimodal regression | **`49/49 PASS` in `75.9 s`** | 30 text/tool/strict-JSON + 19 multimodal checks, plus `4/4` exact greedy hashes (`essay decode 40.81 tok/s`) |
| Idle power (both hosts) | **`13.02 W` / `14.09 W`** | Zero GPU page faults |

Greedy hashes stay bit-exact (`6f6094b2c58153a6`, `bde5b43a5e7985b2`, `b5b55958bb9d84e9`, `f666668cbdeaa821`), the sampled sampler is unbiased across 30 trials, and the ViT parity oracle scores `cos = 0.9999676–0.9999697` with 0 NaNs (`rel_l2 = 7.88e-3` at `1024²`, `8.11e-3` at `2048²`). Earlier-checkpoint numbers are recorded in [OPTIMIZATION.md](../hy4-flash/OPTIMIZATION.md).

See [OPTIMIZATION.md](../hy4-flash/OPTIMIZATION.md), [OPERATOR_OPTIMIZATION_GUIDE.md](../hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.md), and [internal/models/hy4-flash/BENCHMARKS.md](../internal/models/hy4-flash/BENCHMARKS.md) for roofline derivation, ablation controls, and earlier checkpoints.

## Images

Gufo discovers the sidecar next to the model or accepts `--mmproj PATH`. PNG, JPEG, WebP, BMP, and GIF (first frame) are supported, up to eight images per request (`detail: low` caps the longest edge at 512 px). At one token per 32 × 32 pixels, `--vision-max-pixels 16777216` preserves full 4K detail (16,512 tokens) via bilinear interpolation of SigLIP's 128 × 128 positional grid.

## Tests

```sh
ctest -R "hy4_flash|image_decode|png_decode|openai_chat|json_constraint|tp_executor|tp_peer_store"
```

Against a live TP2 pair, verification scripts live in [`benchmarks/`](../../benchmarks/):
- [`benchmarks/verify-harness.py`](../../benchmarks/verify-harness.py): 49 API checks (30 text/tool/strict-JSON + 19 multimodal image checks) — **`49/49 PASS` in `75.9 s`** on `v0.5.2` (`70.6 s` on `v0.5.1`, `78.0 s` on `v0.5.0`, `2.14×` faster than `150.9 s` at `b48`; `essay decode 40.81 tok/s`).
- [`benchmarks/hy4bench.py`](../../benchmarks/hy4bench.py): deterministic greedy text gate (`sha256=6f6094b2c58153a6`), prefill/decode/conc/needle suites.
- [`benchmarks/agent-bench.py`](../../benchmarks/agent-bench.py): multi-turn shared-repository coding agent benchmarks.
- [`benchmarks/mixed-bench.py`](../../benchmarks/mixed-bench.py): interleaved cold prefill + concurrent decoding (`parallel` / `short` / `suite`) harness.
- [`benchmarks/check_vit_parity.py`](../../benchmarks/check_vit_parity.py): SigLIP ViT parity oracle (`cos = 0.9999676–0.9999697`, `rel_l2 = 7.88e-3` at `1024²` / `8.11e-3` at `2048²` on the `v0.5.1` `FusedAttentionHy4WmmaV3` kernels, 0 NaNs, newline tokens exact).

See [`internal/models/hy4-flash/QUALITY.md`](../internal/models/hy4-flash/QUALITY.md) for what these gates cover.

## Architecture & Limits

- Tuned specifically for `Q4_K_M`, 2-host TP2+SP2, and AMD Strix Halo (`gfx1151` + `RyzenAI-npu5` XDNA2 NPU).
- At `118 W` APU sustained socket limit (`sclk = 2,181 MHz`, `35.73 TFLOP/s` FP16 WMMA per rank), GPU-only cold prefill reaches `~2,981 ms / 4,096 tok` (~97% roofline), while heterogeneous 88-operator XDNA2 NPU offload pushes throughput past the GPU-only wall to **`1,481.1 tok/s`** (`48K`, `v0.5.2`; peak `1,526.0` in `v0.5.1`). Vision prefill is likewise bound by the `BF16` ViT kernels rather than the trunk: after replacing the `hipblasGemmEx` scalar-FMA fallback with `Bf16GemmWmmaHy4` / `FusedAttentionHy4Wmma` and re-tiling attention as `FusedAttentionHy4WmmaV3` (`256×64`, `18.1–19.0 TFLOPS`, `1.60×` over the `64×64` V2 kernel and `2.34×` over the scalar fallback, total ViT kernel time `2,522 ms` at `2048²`), `v0.5.2` stops paying it at all for a repeated image: the `256 MiB` embedding LRU puts a hit at `1.3–5.2 ms` with 0 GPU launches, and a two-image request splits its encodes across the two ranks (lockstep even/odd split with `<= 24 MiB` RDMA chunks). A `2×` `sP` double-buffered V3.5 attention (`LDS = 47,616 B`, `SCR = 0`) and `POSIX_FADV_RANDOM` on the cold-boot reader were both measured slower (`6–9%` and `+9 s`) and rejected.
- See [`hy4-flash/PORTING.md`](hy4-flash/PORTING.md), [`internal/models/hy4-flash/EXPERIMENTS.md`](../internal/models/hy4-flash/EXPERIMENTS.md), [OPTIMIZATION.md](../hy4-flash/OPTIMIZATION.md), and [OPERATOR_OPTIMIZATION_GUIDE.md](../hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.md) for geometry, zero-spill ELF register audits, and rejected experiments.
