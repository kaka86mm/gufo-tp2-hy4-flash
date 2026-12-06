# Hy4-Flash

> **Release `v0.2.0` (`b62-step13-decode`):** See the repository [README](../../README.md) ([简体中文](../../README.zh-CN.md)) and [OPTIMIZATION.md](../hy4-flash/OPTIMIZATION.md) for the full heterogeneous `gfx1151` GPU + 88-op XDNA2 NPU TP2+SP2 prefill and 3-WG/WGP Top-2 DFly2 decode optimizations.

Hy4-Flash (`hy_v4_flash`) is Tencent's sparse mixture-of-experts model: 42 trunk layers plus one MTP layer, latent attention (30 sliding-window + 12 sparse MLA/indexer layers), 512 routed experts of which 16 run per token, and a lookup-table side channel ("Engram") on four layers. It reads text and images and writes text, with a native context of 1,048,576 tokens and four native reasoning modes (`no_think`, `low`, `high`, `max`).

The `Q4_K_M` GGUF is `156.78 GiB` (`92.0 GB` trunk + `63.4 GB` Engram table), so a single 128 GB host cannot hold it alone: Gufo shards it across **two** AMD Strix Halo (Ryzen AI MAX+ 395, `gfx1151`, ROCm 7.2+) hosts using **TP2 + SP2** tensor/sequence parallelism over USB4/TB4 RDMA (`usb4_rdma0`).

中文文档见 [README.zh-CN.md](../../README.zh-CN.md) 与 [OPTIMIZATION.zh-CN.md](../hy4-flash/OPTIMIZATION.zh-CN.md)。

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

Under the hood, Rank 0 runs:

```sh
GUFO_NPU_DESIGNS=$PWD/ops/npu-designs \
HY4_MTP=1 HY4_DFLY_MODEL=/mnt/data4t/hy4/dfly2.safetensors \
HY4_SPEC_K=6 HY4_BATCH_SPEC_K=3 HY4_Q8_OUTPUT_HEAD=1 HY4_CHUNK_TOKENS=4096 \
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

Six sessions of 512K (`6 × 512K`) fill the pair's `40 GB` state pool while keeping `16 GiB/rank` of L1 RAM prefix checkpoints (plus `64 GiB/rank` L2 NVMe checkpoints) and `2.00 GiB/rank` of XDNA2 NPU `bfpgemm` weight arena (`88` operators).

## Speed (`b62-step13-decode`, Dual Strix Halo, Heterogeneous `gfx1151` GPU + `XDNA2` NPU)

Greedy decoding (`temperature 0`, `HY4_THINK=off`):

| Workload | `b62-step13-decode` Measured | Notes |
| --- | --- | --- |
| Cold prefill, `16K` (`18,340` tok) | **`1,458 tok/s`** (`12.61 s`) | `1.70×` vs baseline SP1 (`20.84 s`), breaks GPU-only `118 W` ceiling via XDNA2 NPU |
| Cold prefill, `48K` (`54,822` tok) | **`1,452 tok/s`** (`37.79 s`) | `1.83×` vs baseline (`66.73 s`), input-space Engram RS (`10×` less RDMA) |
| Cold prefill, `128K` (`140,552` tok) | **`1,303+ tok/s`** (`107.8 s` @ `b56`) | **`2.03×`** vs baseline (`218.49 s`) |
| Cold prefill, `510K` (`509,950` tok) | **`840–850 tok/s`** (`600–607 s`, `b17`) | L2 NVMe restore: `11–29 s` (`128K`: `1.3–1.7 s`) |
| Decode, `1×48K` agent / microbench | **`59.2–60.4 tok/s` med** / **`47.9 tok/s` `code`** | `4K code 64`: **`57.3 tok/s`** (`sha256=6f6094b2c58153a6`) |
| Decode, `6×48K` concurrent | **`114.3 tok/s` `conc-256`** (**`136.4 tok/s`** warm agent) | `19.1–20.1 tok/s`/stream (`conc-64` burst `121.4 tok/s`), `itl_p95 = 100 ms` |

See [OPTIMIZATION.md](../hy4-flash/OPTIMIZATION.md) and [internal/models/hy4-flash/BENCHMARKS.md](../internal/models/hy4-flash/BENCHMARKS.md) for roofline derivation, ablation controls, and earlier checkpoints.

## Images

Gufo discovers the sidecar next to the model or accepts `--mmproj PATH`. PNG, JPEG, WebP, BMP, and GIF (first frame) are supported, up to eight images per request (`detail: low` caps the longest edge at 512 px). At one token per 32 × 32 pixels, `--vision-max-pixels 16777216` preserves full 4K detail (16,512 tokens) via bilinear interpolation of SigLIP's 128 × 128 positional grid.

## Tests

```sh
ctest -R "hy4_flash|image_decode|png_decode|openai_chat|json_constraint|tp_executor"
```

Against a live TP2 pair, verification scripts live in [`benchmarks/`](../../benchmarks/):
- [`benchmarks/verify-harness.py`](../../benchmarks/verify-harness.py): 49 API checks (30 text/tool/strict-JSON + 19 multimodal image checks) — **`49/49 PASS`**.
- [`benchmarks/hy4bench.py`](../../benchmarks/hy4bench.py): deterministic greedy text gate (`sha256=6f6094b2c58153a6`), prefill/decode/needle suites.
- [`benchmarks/agent-bench.py`](../../benchmarks/agent-bench.py): multi-turn shared-repository coding agent benchmarks.
- [`benchmarks/check_vit_parity.py`](../../benchmarks/check_vit_parity.py): SigLIP ViT parity oracle (`cos = 0.9999856`, newline tokens exact).

See [`internal/models/hy4-flash/QUALITY.md`](../internal/models/hy4-flash/QUALITY.md) for what these gates cover.

## Architecture & Limits

- Tuned specifically for `Q4_K_M`, 2-host TP2+SP2, and AMD Strix Halo (`gfx1151`).
- At `118 W` APU sustained socket limit (`sclk = 2,181 MHz`, `35.73 TFLOP/s` FP16 WMMA per rank), per-chunk (`4,096` tokens) cold prefill reaches **`2,981 ms`** (`~97%` of the practical quantized WMMA + RDMA roofline).
- See [`hy4-flash/PORTING.md`](hy4-flash/PORTING.md), [`internal/models/hy4-flash/EXPERIMENTS.md`](../internal/models/hy4-flash/EXPERIMENTS.md), and [OPTIMIZATION.md](../hy4-flash/OPTIMIZATION.md) for geometry, kernel ELF register audits (`32/32` zero-spill), and rejected experiments.
