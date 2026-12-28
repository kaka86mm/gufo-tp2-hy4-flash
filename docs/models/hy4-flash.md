# Hy4.1-Flash

Hy4.1-Flash is Tencent's sparse mixture-of-experts model with 42 trunk layers, one MTP layer, 512 routed experts, 30 sliding-window plus 12 sparse MLA/indexer layers, and a four-layer Engram table. It supports a native 1,048,576-token context and four reasoning modes, and this page covers the dual-host TP2+SP2 files, quick start, runtime toggles, and verified v1.0.2 results.

## Hardware & Files

The `Hy4.1-Flash` `Q4_K_M` GGUF is `156.78 GiB` (`92.0 GB` trunk + `63.4 GB` Engram table), so Gufo shards it across two AMD Strix Halo hosts (Ryzen AI MAX+ 395, `gfx1151` + `RyzenAI-npu5` XDNA2 NPU, ROCm 7.2+) using TP2 + SP2 over USB4/TB4 RDMA (`usb4_rdma0`). Place identical files on each host's NVMe and configure paths in [`ops/env.sh`](../../ops/env.example.sh).

| File | Size | Role |
|---|---:|---|
| `Hy4.1-flash-Q4_K_M-00001-of-00002.gguf` | 92.0 GB | `Hy4.1-Flash` trunk weights and MTP head |
| `Hy4.1-flash-Q4_K_M-00002-of-00002.gguf` | 63.4 GB | `Hy4.1-Flash` `F8_E4M3` Engram table |
| `mmproj-Hy4.1-flash-bf16.gguf` | 1.0 GB | SigLIP ViT vision sidecar |
| `dfly2_1.safetensors` | 1.7 GB | `DFly2.1` block-diffusion speculative drafter (`tools/convert_dfly2_1.py`) |

The GGUF carries no license field; the weights are Tencent's (`tencent/Hy4-flash`) and engine tooling in this repository is MIT.

## Quick Start

Each host runs one rank; [`ops/start-pair.sh`](../../ops/start-pair.sh) starts Rank 0 and launches Rank 1 over SSH, serving `--served-model-name hy4.1-flash`.

```sh
cp ops/env.example.sh ops/env.sh   # edit IPs, binary and weight paths once
./ops/start-pair.sh
```

Rank 0 runs the following command under the hood:

```sh
GUFO_NPU_DESIGNS=$PWD/ops/npu-designs \
GUFO_TP_LOAD_GRACE_SECONDS=2 \
HY4_MTP=1 HY4_DFLY_MODEL=/data/hy4.1/dfly2_1.safetensors \
HY4_SPEC_K=6 HY4_DRAFT_Q8=1 HY4_Q8_OUTPUT_HEAD=1 HY4_CHUNK_TOKENS=4096 \
./build-hy4-serve/gufo serve --host 0.0.0.0 --port 8080 llm \
  --model /data/hy4.1/Hy4.1-flash-Q4_K_M-00001-of-00002.gguf \
  --mmproj /data/hy4.1/mmproj-Hy4.1-flash-bf16.gguf \
  --vision-max-pixels 16777216 \
  --tp-world-size 2 --tp-rank 0 --tp-bootstrap-host 192.0.2.10 \
  --tp-bootstrap-port 18515 --tp-control-port 18516 --tp-control-token <control-token> \
  --tp-rdma-device usb4_rdma0 --cache-ram-bytes 17179869184 \
  --cache-disk /data/hy4.1-cache/hy4-cache-r0 \
  --cache-disk-bytes 68719476736 \
  --sessions 16 --context 524288 \
  --served-model-name hy4.1-flash \
  --think auto --speculative mtp
```

`v1.0.2` (`b103-step45`) ships sixteen fused sessions at the `512K` default context in lossless FP16 (`layout 7`, `mla_row_bytes=1152`, `swa_window=512`, `swa_trim=1`), keeping Step 44.1 `Step44StateCapEnabled()` headroom reservation (`full_context_sessions = 2`, `shared_state_bytes = 13,771,530,640` = `12.83 GiB`, `state_reserved_mib=13133`, `VmSwap: 0 kB` on both ranks). Step 45 adds Track 45A short-request fast-lane scheduling (SJF, elastic tail absorption, `<=128`-token decode-round bypass, 16-way prefill packing, `<=64 MiB` `WarmDisk` skip) and Track 45B smart prefix cache + explicit `cache_control` (automatic `system+tools` capture, `kSharedBranchMinTokens=128`, 5 deep-review fixes), with 0 kernel/weight/`engine.cpp` changes and Track 45C reverted after ABBA falsification.

Opt-in `1M` context: Step 44.1 reserves `16 GiB` headroom and clamps to `max(22 GiB, 2 * session_bytes)`, so `HY4_CONTEXT=1048576` supports `16 × 1M` FP16 (`>= 31.92 GiB` state cap on hosts with enough free RAM); on tighter hosts pair it with `HY4_KV_Q8=auto` (`-q8kv`, `layout 6`) or `HY4_SESSIONS=1` / `HY4_NO_STEP44_STATE_CAP=1`.

```sh
# Opt-in 1M context: lossless FP16 layout 7
HY4_CONTEXT=1048576 ./ops/start-pair.sh
# Optional 1M density profile: -q8kv isolated layout 6
HY4_CONTEXT=1048576 HY4_KV_Q8=auto ./ops/start-pair.sh
# Tighter hosts: one session or disable the Step 44.1 state cap
HY4_CONTEXT=1048576 HY4_SESSIONS=1 ./ops/start-pair.sh
```

## Key Runtime Toggles

| Toggle | Default | Effect |
|---|---|---|
| `HY4_VARIANT=hy4.1 / hy4` | `hy4.1` | Default `Hy4.1-Flash + DFly2.1`; `hy4` rolls back to `Hy4-flash + DFly2` |
| `HY4_CONTEXT` | `524288` | Context length; `1048576` opts into `1M` |
| `HY4_KV_Q8=auto / 0 / 1` | `0` | Opt-in `Q8_0` MLA KV (`layout 6`, `672 B/row`, `-41.7%` MLA KV) with `-q8kv` cache isolation |
| `HY4_KV_Q8_AUTO_MIN_CTX` | `1048576` | Context threshold for `HY4_KV_Q8=auto`; `16 × 512K` stays lossless FP16 |
| `HY4_STATE_CAPACITY_GIB` | unset (auto) | Explicit `GiB` override for `StateCapacityBytes()` |
| `HY4_NO_STEP44_STATE_CAP=1` | off | Disables the Step 44.1 `16 GiB` headroom reservation in `StateCapacityBytes()` |
| `HY4_ENGRAM_CACHE_MB` | auto (`6,672 MiB` / `67.1M` rows on `>= 96 GiB` hosts, `3,336 MiB` on `>= 64 GiB`, else `512 MiB`) | Overrides the auto-scaled mlocked Engram hot-row RAM cache |
| `HY4_NO_STEP45=1` or `/tmp/hy4-no-step45` | off | Master opt-out for all of Step 45 (45A + 45B) |
| `HY4_NO_STEP45_SCHED=1` or `/tmp/hy4-no-step45-sched` | off | Disables Track 45A short-request fast-lane scheduling |
| `HY4_NO_STEP45_CACHE=1` or `/tmp/hy4-no-step45-cache` | off | Disables Track 45B smart prefix cache and explicit `cache_control` |
| `HY4_NO_STEP31`..`HY4_NO_STEP45` | off | Master opt-outs for Steps 31–45 (with matching `HY4_NO_STEP3x_*` / `HY4_NO_STEP44_*` / `HY4_NO_STEP45_*` sub-toggles and `/tmp/hy4-no-step3x*` sentinels) |

## Verified `v1.0.2` Summary

Verified on `v1.0.2` (`b103-step45`, `lcdb-v1.3`, seed `20261221`, `--aligned --max-ctx 524288 --concurrency 1,4,8,16 --require-vision`, zero `/tmp/hy4-no-*` flags).

| Workload | Verified Result | Notes |
| --- | --- | --- |
| `lcdb-v1.3` C1 single-stream (`b103`) | Think OFF pure decode med **`40.85 tok/s`** (`34.67–50.98`, IQR `9.08`), TTFT `222.84 ms`, ITL p99 `73.80 ms`; Think ON **`42.04 tok/s`** (`38.44–49.69`, IQR `4.20`), TTFT `216.44 ms`, TTFAT `24,542.9 ms`, ITL p99 `75.14 ms` | Categories OFF `35.86 / 43.82 / 48.40 / 38.98`; ON `38.98 / 39.89 / 48.68 / 42.07 tok/s`; `16 × 512K` lossless FP16 default |
| `lcdb-v1.3` C8 concurrency (`b103`) | Distinct **`115.5 agg · 129.4 ovl · 16.3 med`** (`TTFT p95 1,202 ms`); Shared **`124.2 agg · 134.3 ovl · 16.8 med · 712 ms TTFT p95`** | Both SLO `max_streams=8`; Shared avg cache hit **`99.57%`** |
| `lcdb-v1.3` C16 concurrency (`b103`) | Distinct **`158.1 agg · 172.2 ovl · 10.9 med · 1,262 ms TTFT p95`**; Shared **`163.6 agg · 173.6 ovl · 10.6 med · 832 ms TTFT p95`** | SLO `max_streams=8` both; improves over `b102` `C16` |
| `lcdb-v1.3` Cold prefill `4K..512K` (`b103`) | `4K 1,072.1`, `8K 936.6`, `16K 1,184.8`, **`32K 1,278.6`**, **`64K 1,375.3`**, `128K 1,012.0`, `256K 998.8`, **`512K 1,277.3 tok/s` (`404.96 s`)**; `1M = SKIPPED_MAX_CTX` | Honest caveat: 17 live external production completions overlapped `128K`/`256K` cold windows (`batched-w2`); reported as measured |
| `lcdb-v1.3` Warm cache `4K..512K` (`b103`) | `4K 0.324 s / 96.9%`, `8K 0.483 s / 97.2%`, `16K 0.187 s / 99.8%`, `32K 0.330 s / 99.7%`, `64K 0.523 s / 99.7%`, `128K 1.046 s / 99.8%`, `256K 0.979 s / 99.9%`, **`512K 2.492 s / 99.8%`** | `1M` skipped by max-ctx |
| `lcdb-v1.3` Depth decode `4K..512K` (`b103`) | `4K 33.1`, `8K 33.1`, `16K 33.4`, `32K 30.2`, **`64K 36.5`**, `128K 20.2`, `256K 31.4`, **`512K 29.9 tok/s` (`33.42 ms`)** | `128K` decode overlapped by `batched-w2` |
| `lcdb-v1.3` Multi-turn Agent (`b103`) | avg follow-up hit **`85.31%`**, avg follow-up TTFT **`2,993.4 ms`** (`Turn 2..6`: `80.4% / 83.6% / 85.9% / 87.6% / 89.0%`, final `36,471 ptok`) | `16K` init + `3K` append × 5 |
| `lcdb-v1.3` Hard-20 (`b103`) | Think OFF **`20/20 = 100.0%`** (`med 68.08 tok/s`, avg TTFT **`99.2 ms`** — `3.0×` faster vs `b102` `297.0 ms`); Think ON **`18/20 = 90.0%`** (`med 55.09 tok/s`, avg TTFT **`58.4 ms`** — `4.2×` faster vs `b102` `244.5 ms`, fails `h17, h19`, `h20 PASS`) | Step 45B prefix cache drives TTFT gains |
| `lcdb-v1.3` RULER / Structured / Degeneration (`b103`) | RULER `16K..256K` **`75.0%`** at all 5 depths (`4/4` NIAH, `var=True`, `multihop=True`, `agg=False`, `q2_hit 98.4%..99.9%`); Structured **`100.0%`** all 4 regimes (`JSON 5/5`, `Tool 5/5`, `Refusal OK`); 4K `long_degen` **`0/3` degenerate** (`tech_handbook_en dup4=0.51%`, `code_system_en dup4=12.09%`, `tech_guide_zh dup4=4.22%`, all `line_rep=1`) | `0` thinking leaks / `0` cold violations / `0` usage missing |
| `lcdb-v1.3` Logprobs KL vs `b102` (`b103`) | **`Top-1 = 100.00%`** (`1,770/1,770` matched), First-tok KL `0.000015`, JSD `0.000221`, `PREFIX MATCHED = 1,767`, **`mean_kl = 0.000955`** full prefix | Excluding `long16k_03` (overlapped external `batched-w4` traffic): `1,666` matched, **`mean_kl = 0.000181`**; `mean_nll = 0.1015`, `PPL = 1.107` vs `b102` `0.1040 / 1.110` |
| `lcdb-v1.3` Vision (`b103`) | **`6/6 = 100.0%`**, `med_ttft = 578 ms`, `med_decode = 55.85 tok/s`, corrupt image `HTTP 400`, post-vision text isolation PASS | vs `b102` `med_ttft 509.4 ms` / `med_decode 53.28 tok/s` |
| Opt-in `HY4_KV_Q8=auto / 1` (`b101-kvq8`, `layout 6`) | Matched-prefix vs `b100` FP16: `Forward KL=0.00222 nats`, `JSD=0.00042`, `Top-1=99.51%`; Hard-20 Think OFF **`18/20 = 90.0%`** (fails `h09, h19`) vs FP16 `20/20`; RULER `75.0%`, Structured `100.0%` | **Not default**: default stays lossless FP16 (`layout 7`, `16 × 512K`); `-41.7%` MLA KV (`672 B/row`) with `-q8kv` cache-dir isolation; `auto` only `>=1048576` (`HY4_KV_Q8_AUTO_MIN_CTX` default `1048576`) |

**Five-gate summary (`v1.0.2` · `b103-step45`, `--sessions 16 --context 524288`, zero `/tmp/hy4-no-*` flags):**

| Gate | `v1.0.2` Result | Notes |
| --- | --- | --- |
| Gate 1 — lossless parity | Logprobs KL vs `b102` reference: **`Top-1 = 100.00%`** (`1,770/1,770` matched), First-tok KL `0.000015`, JSD `0.000221`, **`mean_kl = 0.000181`** excluding `long16k_03` (`0.000955` full prefix), `PPL 1.107` vs `1.110` | **Lossless/Near-Exact**; `16 × 512K` FP16 `layout 7` (`mla_row_bytes=1152`, `swa_window=512`, `swa_trim=1`), `0` kernel/weight/`engine.cpp` changes |
| Gate 2 — quality | Hard-20 Think OFF **`20/20 (100.0%)`** (avg TTFT `99.2 ms`, `3.0×`); Think ON **`18/20 (90.0%)`** (`h20 PASS`, avg TTFT `58.4 ms`, `4.2×`); RULER `16K..256K` **`75.0%`** all depths; Structured **`100.0%`** all 4 regimes; 4K `long_degen` **`0/3`** degenerate | Agent follow-up hit **`85.31%`** / TTFT `2,993.4 ms`; JSON `5/5`, Tool `5/5`, Refusal OK |
| Gate 3 — `lcdb-v1.3` performance | C1 Think OFF **`40.85 tok/s`** / ON **`42.04 tok/s`**; Distinct `C8` **`115.5 · 129.4 · 16.3`** / `C16` **`158.1 · 172.2 · 10.9 · 1,262 ms`**; Shared `C8` **`124.2 · 134.3 · 16.8 · 712 ms`** / `C16` **`163.6 · 173.6 · 10.6 · 832 ms`** (`99.57%` hit); `32K 1,278.6`, `64K 1,375.3`, **`512K 1,277.3 tok/s`**, warm **`2.492 s / 99.8%`**, depth decode **`29.9 tok/s`** | `--aligned --max-ctx 524288 --concurrency 1,4,8,16 --require-vision`, seed `20261221`; honest caveat: `128K`/`256K` cold and `128K` decode overlapped live external traffic (`batched-w2`); warm ABBA: Elastic Tail **`1.35×`**, Auto `system+tools` **`2.9×`** |
| Gate 4 — multimodal vision | **`6/6 (100.0%)`**, `med_ttft = 578 ms`, `med_decode = 55.85 tok/s`, corrupt image `HTTP 400`, post-vision text isolation PASS | `--require-vision` |
| Gate 5 — memory, isolation & health | `full_context_sessions = 2`, `shared_state_bytes = 13,771,530,640` (`12.83 GiB`), `state_reserved_mib=13133`, **`VmSwap: 0 kB`** on BOTH nodes throughout full `lcdb-v1.3`; Rank 0 `VmRSS 12.14 GB`, Rank 1 `11.20 GB`; zero HIP/NPU/RDMA errors | Step 44.1 headroom reservation retained; live production `mem_hits=87, disk_hits=71` |

Greedy hashes stay bit-exact (`6f6094b2c58153a6`, `bde5b43a5e7985b2`, plus `b5b55958bb9d84e9` / `f666668cbdeaa821`); the ViT parity oracle scores `cos = 0.9999676–0.9999971` with `0` NaNs (`rel_l2 = 7.88e-3` at `1024²`, `8.11e-3` at `2048²`).

## Related Docs

- English: [PORTING.md](hy4-flash/PORTING.md) · [OPTIMIZATION.md](../hy4-flash/OPTIMIZATION.md) · [OPERATOR_OPTIMIZATION_GUIDE.md](../hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.md) · [BENCHMARKS.md](../internal/models/hy4-flash/BENCHMARKS.md) · [QUALITY.md](../internal/models/hy4-flash/QUALITY.md) · [EXPERIMENTS.md](../internal/models/hy4-flash/EXPERIMENTS.md)
- 中文: [OPTIMIZATION.zh-CN.md](../hy4-flash/OPTIMIZATION.zh-CN.md) · [OPERATOR_OPTIMIZATION_GUIDE.zh-CN.md](../hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.zh-CN.md) · [README.zh-CN.md](../../README.zh-CN.md)

Tests: `ctest -R "hy4_flash|image_decode|png_decode|openai_chat|json_constraint|tp_executor|tp_peer_store"`; live-pair harnesses live in [`benchmarks/`](../../benchmarks/).
