# Hy4.1-Flash

Hy4.1-Flash is Tencent's sparse mixture-of-experts model with 42 trunk layers, one MTP layer, 512 routed experts, 30 sliding-window plus 12 sparse MLA/indexer layers, and a four-layer Engram table. It supports a native 1,048,576-token context and four reasoning modes, and this page covers the dual-host TP2+SP2 files, quick start, runtime toggles, and verified v1.0.1 results.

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

`v1.0.1` (`b102-step44-512k`) ships sixteen fused sessions at the `512K` default context in lossless FP16 (`layout 7`, `mla_row_bytes=1152`, `swa_window=512`, `swa_trim=1`), with Step 44.1 `Step44StateCapEnabled()` headroom reservation (`full_context_sessions = 2`, `shared_state_bytes = 13,771,530,640` = `12.83 GiB`, `state_reserved_mib=13133`, `VmSwap: 0 kB` on both ranks).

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
| `HY4_NO_STEP31`..`HY4_NO_STEP44` | off | Master opt-outs for Steps 31–44 (with matching `HY4_NO_STEP3x_*` / `HY4_NO_STEP44_*` sub-toggles and `/tmp/hy4-no-step3x*` sentinels) |

## Verified `v1.0.1` Summary

Verified on `v1.0.1` (`b102-step44-512k`, `lcdb-v1.3`, seed `20261221`, `--aligned --max-ctx 524288 --concurrency 1,4,8,16 --require-vision`, zero `/tmp/hy4-no-*` flags).

| Workload | Verified Result | Notes |
| --- | --- | --- |
| `lcdb-v1.3` C1 Think OFF (`b102`, `16 × 512K`) | pure decode med **`41.39 tok/s`** (`33.27–51.27`, IQR `8.32`), E2E `40.74`, TPOT `24.16 ms`, TTFT `224.46 ms`, ITL p50/p95/p99 `0.03 / 69.30 / 75.71 ms`; `prose 34.63`, `code 43.75`, `json 50.12`, `chinese 38.47 tok/s` | `b97 -> b100 -> b101 -> b102`: `40.61 -> 42.59 -> 43.29 -> 41.39 tok/s`; `16 × 512K` lossless FP16 default |
| `lcdb-v1.3` C1 Think ON (`b102`) | pure decode med **`41.17 tok/s`** (`35.97–48.83`, IQR `2.35`), TTFT `212.41 ms`, ITL p50/p95/p99 `0.03 / 67.88 / 75.35 ms`, TTFAT `25,052.0 ms` | — |
| `lcdb-v1.3` C8 concurrency (`b102`) | Distinct **`120.4 agg · 130.7 ovl · 16.7 med · 765 ms TTFT p95`** (`p10 15.98`, `min 15.69`); Shared **`127.0 agg · 138.6 ovl · 17.2 med · 691 ms TTFT p95`** | Both SLO `max_streams=8`: Distinct `agg 120.37`, `per_stream 16.68`, `ttft_p95 0.765 s`, `rps 0.47`; Shared `agg 127.00`, `per_stream 17.17`, `ttft_p95 0.691 s`, `rps 0.50`, avg cache hit `99.27%`; fixes `b101` `102.3 agg / 13.8 med` (`max_streams=4`) |
| `lcdb-v1.3` C16 concurrency (`b102`) | Distinct **`154.6 agg · 169.6 ovl · 10.4 med · 1,636 ms TTFT p95`**; Shared **`167.6 agg · 179.6 ovl · 11.0 med · 1,064 ms TTFT p95`** | SLO `max_streams=8` both; `512K` mixed-pass isolation restored depth decode |
| `lcdb-v1.3` Cold prefill `4K..512K` (`b102`) | `4K 923.8` (`4.328 s`), `8K 989.2` (`8.291 s`), `16K 1115.9` (`14.514 s`), `32K 702.9` (`46.062 s`, transient post-reboot sample while Rank 1 Engram warmed), `64K 1358.9` (`48.044 s`), `128K 1412.1` (`91.585 s`), `256K 1313.1` (`196.869 s`), **`512K 1283.9 tok/s` (`402.888 s`)**; `1M = SKIPPED_MAX_CTX` | `--aligned --max-ctx 524288`; `32K` caveat reported as measured |
| `lcdb-v1.3` Warm cache `4K..512K` (`b102`) | `4K 0.3152 s / 96.9%`, `8K 0.4372 s / 97.2%`, `16K 0.1719 s / 99.8%`, `32K 0.3170 s / 99.7%`, `64K 0.5168 s / 99.7%`, `128K 0.6714 s / 99.8%`, `256K 0.8444 s / 99.9%`, **`512K 2.1884 s / 99.8%`** (restore `507.4 ms` — **`9.9×` faster than `b101`'s `21.75 s`, `201×` faster than `b100`'s `440.79 s`**) | `1M` skipped by max-ctx |
| `lcdb-v1.3` Depth decode `4K..512K` (`b102`) | `4K 32.7` (`30.59 ms`), `8K 32.6` (`30.67 ms`), `16K 33.6` (`29.73 ms`), `32K 36.0` (`27.77 ms`), `64K 32.1` (`31.20 ms`), `128K 32.1` (`31.19 ms`), `256K 33.6` (`29.78 ms`), **`512K 30.9 tok/s` (`32.32 ms`)** | `512K` **`12.4×` faster than `b101`'s `2.5 tok/s`** (`TPOT 405.94 -> 32.32 ms`) |
| `lcdb-v1.3` Mixed load isolation (`b102`) | `338,493`-tok active request + `4 × 2,133`-tok cold arrivals: `338K` completed `plan=serial-fallback` (`batch_width=1`, `decode_tps=70.7`, `draft_accepted=18/26`, `draft_rounds=3`, `prefill_tps=1427.2 tok/s`) while all 4 short arrivals completed concurrently | `>=256K` solo tree isolation in `StepPrefillBesideDecode`; unit test `ALL_4_STEP44_SUBTESTS_PASSED` |
| `lcdb-v1.3` Multi-turn Agent (`b102`) | avg follow-up hit **`85.31%`**, avg follow-up TTFT **`2,990.8 ms`** (`Turn 2..6`: `80.4% / 83.6% / 86.0% / 87.6% / 89.0%`, final `36,482 ptok`) | `16K` init + `3K` append × 5 |
| `lcdb-v1.3` Hard-20 (`b102`) | Think OFF **`20/20 = 100.0%`** (`med 65.00 tok/s`, avg TTFT `297.0 ms`); Think ON **`17/20 = 85.0%`** (fails `h17, h19, h20`) | Think ON identical to `b100` and `b101` |
| `lcdb-v1.3` RULER / Structured / Degeneration / Logprobs (`b102`) | RULER `16K..256K` **`75.0%`** at every depth (`4/4` NIAH, `var=True`, `multihop=True`, `agg=False`, `q2_hit 98.4%..99.9%`); Structured **`100.0%`** across all 4 regimes (`JSON 5/5`, `Tool 5/5`, `Refusal OK`); 4K `long_degen` `0` degenerate (`tech_handbook_en dup4=0.50%`, `code_system_en dup4=9.63%`, `tech_guide_zh dup4=4.63%`); Logprobs KL vs `b100` `1,784` matched, First-tok KL **`0.00000`**, Forward KL mean **`0.00025 nats`**, JSD **`0.00006 nats`**, Top-1 **`99.94%`**, PPL **`1.110` vs `1.111`** | **Lossless/Near-Exact**; `0` fairness warnings / `0` thinking leaks / `0` cold violations / `0` usage missing |
| `lcdb-v1.3` Vision (`b102`) | **`6/6 = 100.0%`**, `med_ttft = 509.4 ms`, `med_decode = 53.28 tok/s`, corrupt image `HTTP 400`, post-vision text isolation PASS | `--require-vision` |
| Opt-in `HY4_KV_Q8=auto / 1` (`b101-kvq8`, `layout 6`) | Matched-prefix vs `b100` FP16: `Forward KL=0.00222 nats`, `JSD=0.00042`, `Top-1=99.51%`; Hard-20 Think OFF **`18/20 = 90.0%`** (fails `h09, h19`) vs FP16 `20/20`; RULER `75.0%`, Structured `100.0%` | **Not default**: default stays lossless FP16 (`layout 7`, `16 × 512K`); `-41.7%` MLA KV (`672 B/row`) with `-q8kv` cache-dir isolation; `auto` only `>=1048576` (`HY4_KV_Q8_AUTO_MIN_CTX` default `1048576`) |

**Five-gate summary (`v1.0.1` · `b102-step44-512k`, `--sessions 16 --context 524288`, zero `/tmp/hy4-no-*` flags):**

| Gate | `v1.0.1` Result | Notes |
| --- | --- | --- |
| Gate 1 — lossless parity | Logprobs KL vs `b100` reference: `1,784` matched tokens, First-tok KL **`0.00000`**, Forward KL mean **`0.00025 nats`**, JSD mean **`0.00006 nats`**, Top-1 **`99.94%`**, PPL **`1.110` vs `1.111`** | **Lossless/Near-Exact**; `16 × 512K` FP16 `layout 7` (`mla_row_bytes=1152`, `swa_window=512`, `swa_trim=1`) |
| Gate 2 — quality | Hard-20 Think OFF **`20/20 (100.0%)`** (`med 65.00 tok/s`, avg TTFT `297.0 ms`); Think ON **`17/20 (85.0%)`** (fails `h17, h19, h20`); RULER `16K..256K` **`75.0%`** at every depth (`q2_hit 98.4%..99.9%`); Structured **`100.0%`** all 4 regimes; 4K `long_degen` `0` degenerate | Think ON identical to `b100` / `b101`; JSON `5/5`, Tool `5/5`, Refusal OK |
| Gate 3 — `lcdb-v1.3` performance | C1 Think OFF **`41.39 tok/s`** / TTFT `224.46 ms`; C1 Think ON **`41.17 tok/s`** / TTFT `212.41 ms`; Distinct `C8` **`120.4 agg · 130.7 ovl · 16.7 med · 765 ms TTFT p95`** (SLO `max_streams=8`); Shared `C8` **`127.0 · 138.6 · 17.2 · 691 ms`**; `512K` warm **`2.1884 s / 99.8%`** (restore `507.4 ms`), depth decode **`30.9 tok/s`** (`12.4×` vs `b101`) | `--aligned --max-ctx 524288 --concurrency 1,4,8,16 --require-vision`, seed `20261221`, `0` fairness warnings / `0` thinking leaks / `0` cold violations / `0` usage missing |
| Gate 4 — multimodal vision | **`6/6 (100.0%)`**, `med_ttft = 509.4 ms`, `med_decode = 53.28 tok/s`, corrupt image `HTTP 400`, post-vision text isolation PASS | `--require-vision` |
| Gate 5 — memory, isolation & health | `full_context_sessions = 2`, `shared_state_bytes = 13,771,530,640` (`12.83 GiB`), `state_reserved_mib=13133`, `own_grant_bytes=17179869184` (`16 GiB`), **`VmSwap: 0 kB`** on BOTH nodes before and after full `lcdb-v1.3`; live `338,493`-tok + `4 × 2,133` mixed-load isolation PASS; `ALL_4_STEP44_SUBTESTS_PASSED` | Eliminates `v1.0.0`'s `~495 MiB` Rank 0 swap caveat; `Step44StateCapEnabled()` reserves `16 GiB` host headroom (`22 GiB` minimum promise floor when raw `host_left` permits) |

Greedy hashes stay bit-exact (`6f6094b2c58153a6`, `bde5b43a5e7985b2`, plus `b5b55958bb9d84e9` / `f666668cbdeaa821`); the ViT parity oracle scores `cos = 0.9999676–0.9999971` with `0` NaNs (`rel_l2 = 7.88e-3` at `1024²`, `8.11e-3` at `2048²`).

## Related Docs

- English: [PORTING.md](hy4-flash/PORTING.md) · [OPTIMIZATION.md](../hy4-flash/OPTIMIZATION.md) · [OPERATOR_OPTIMIZATION_GUIDE.md](../hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.md) · [BENCHMARKS.md](../internal/models/hy4-flash/BENCHMARKS.md) · [QUALITY.md](../internal/models/hy4-flash/QUALITY.md) · [EXPERIMENTS.md](../internal/models/hy4-flash/EXPERIMENTS.md)
- 中文: [OPTIMIZATION.zh-CN.md](../hy4-flash/OPTIMIZATION.zh-CN.md) · [OPERATOR_OPTIMIZATION_GUIDE.zh-CN.md](../hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.zh-CN.md) · [README.zh-CN.md](../../README.zh-CN.md)

Tests: `ctest -R "hy4_flash|image_decode|png_decode|openai_chat|json_constraint|tp_executor|tp_peer_store"`; live-pair harnesses live in [`benchmarks/`](../../benchmarks/).
