#!/usr/bin/env bash
# Example cluster configuration for ops/hy4-tp2.sh and ops/start-pair.sh (`v1.0.2` / `b103-step45`).
# Copy to ops/env.sh and adjust hosts, binary paths, and model paths for your cluster:
#   cp ops/env.example.sh ops/env.sh

# Network: Rank 0 wired LAN IP (control/bootstrap) and Rank 1 SSH target (wired LAN IP)
export HY4_TP_HOST="${HY4_TP_HOST-192.0.2.10}"
export HY4_PEER="${HY4_PEER-192.0.2.11}"
export HY4_WIRED_IF="${HY4_WIRED_IF-eno1}"

# USB4/TB4 RDMA interface (must appear in `ibv_devinfo`) and shared TP token
export HY4_RDMA_DEV="${HY4_RDMA_DEV-usb4_rdma0}"
export HY4_TP_TOKEN="${HY4_TP_TOKEN-tp2m}"
export HY4_TP_BOOTSTRAP_PORT="${HY4_TP_BOOTSTRAP_PORT-18515}"
export HY4_TP_CONTROL_PORT="${HY4_TP_CONTROL_PORT-18516}"

# Rank 0 (local) & Rank 1 (remote) compiled `gufo` binaries
export HY4_BIN_R0="${HY4_BIN_R0-$HOME/gufo-tp2-hy4-flash/build-hy4-serve/gufo}"
export HY4_BIN_R1="${HY4_BIN_R1-$HOME/gufo-tp2-hy4-flash/build-hy4-serve/gufo}"
# Optional library path overrides (for non-default ROCm paths or cross-distro Rank 1 libs)
# export HY4_LD_LIBRARY_PATH_R0="${HY4_LD_LIBRARY_PATH_R0-}"
# export HY4_LD_LIBRARY_PATH_R1="${HY4_LD_LIBRARY_PATH_R1-}"
# Optional remote dir for ops/start-pair.sh (if ops/ path differs on Rank 1)
# export HY4_REMOTE_OPS_DIR="${HY4_REMOTE_OPS_DIR-$HOME/gufo-tp2-hy4-flash/ops}"

# Model variant selector: `hy4.1` (default, Hy4.1-flash + DFly2.1 under /data/hy4.1 with
# `--served-model-name hy4.1-flash`) or `hy4` (legacy rollback
# to Hy4-flash + DFly2 under /data/hy4). Explicit HY4_{MODEL,MMPROJ,DFLY_MODEL,CACHE_DIR}_*
# variables below override the variant defaults when uncommented.
export HY4_VARIANT="${HY4_VARIANT-hy4.1}"

# GGUF trunk, vision sidecar (set empty "" to disable), and DFly2/DFly2.1 drafter overrides
# export HY4_MODEL_R0=/data/hy4.1/Q4_K_M/Hy4.1-flash-Q4_K_M-00001-of-00002.gguf
# export HY4_MODEL_R1=/data/hy4.1/Q4_K_M/Hy4.1-flash-Q4_K_M-00001-of-00002.gguf
# export HY4_MMPROJ_R0=/data/hy4.1/mmproj-Hy4.1-flash-bf16.gguf
# export HY4_MMPROJ_R1=/data/hy4.1/mmproj-Hy4.1-flash-bf16.gguf
# export HY4_DFLY_MODEL_R0=/data/hy4.1/dfly2_1.safetensors
# export HY4_DFLY_MODEL_R1=/data/hy4.1/dfly2_1.safetensors

# Tiered prefix cache: 16 GiB RAM checkpoints + 64 GiB NVMe disk cache per rank
# (`v1.0.1` · `b102-step44-512k`): Step 34 lends L1 RAM symmetrically up to +8 GiB per rank
# (max 24 GiB/rank / +50%) when `--cache-ram-bytes 17179869184` (the 16 GiB baseline
# here) is set; use `--cache-ram-bytes off` for disk-only L2 runs. Step 35 switches
# L2 NVMe I/O to zero-page-cache `O_DIRECT + io_uring` with 8-lane pipelined Rank 1
# restore (opt out with HY4_NO_STEP35=1).
# Note: cache directories MUST be real directories (not symlinks).
# Leave HY4_CACHE_DIR_R{0,1} unset to follow HY4_VARIANT (`/data/hy4-cache/hy41-cache-r{0,1}`
# for `hy4.1`, `/data/hy4-cache/hy4-cache-r{0,1}` for `hy4`).
# export HY4_CACHE_DIR_R0=/data/hy4-cache/hy41-cache-r0
# export HY4_CACHE_DIR_R1=/data/hy4-cache/hy41-cache-r1
export HY4_CACHE_RAM_BYTES="${HY4_CACHE_RAM_BYTES-17179869184}"
export HY4_CACHE_DISK_BYTES="${HY4_CACHE_DISK_BYTES-68719476736}"

# Serving pool, XDNA2 NPU designs & speculative decoding defaults.
# `hy4.1` defaults to 16 × 512K (`524288`) lossless FP16 `layout 7` (`full_context_sessions=2`,
# `shared_state_bytes=13,771,530,640` / `12.83 GiB` per rank, `VmSwap: 0 kB` on both nodes);
# legacy `hy4` stays `524288` / `12` sessions. Native `1M` (`1048576`) context remains
# available as an explicit opt-in: uncomment `HY4_CONTEXT=1048576` (pair with
# `HY4_KV_Q8=auto` if Q8 KV at `>= 1048576` is desired; `512K` stays lossless FP16).
# Step 44.1 reserves `16 GiB` of L1-cache/Rank 1 headroom in `StateCapacityBytes()` by default
# (`Step44StateCapEnabled()`; opt out with `HY4_NO_STEP44_STATE_CAP=1`). Override the shared-state
# capacity target in GiB with `HY4_STATE_CAPACITY_GIB=<n>` when a host needs a different budget.
export GUFO_NPU_DESIGNS="${GUFO_NPU_DESIGNS-$HOME/gufo-tp2-hy4-flash/ops/npu-designs}"
export HY4_SESSIONS="${HY4_SESSIONS-16}"
# export HY4_CONTEXT=1048576   # opt-in 1M (default is 524288 / 16 × 512K)
# export HY4_STATE_CAPACITY_GIB=16
# export HY4_NO_STEP44_STATE_CAP=1
export HY4_THINK="${HY4_THINK-auto}"
export HY4_SPEC_K="${HY4_SPEC_K-6}"
# Step 38 auto-scales the mlocked Engram hot-row RAM cache from available host memory
# (6,672 MiB / 67.1M rows on >= 96 GiB hosts, 3,336 MiB on >= 64 GiB hosts, else 512 MiB).
# export HY4_ENGRAM_CACHE_MB=6912
# Leave HY4_BATCH_SPEC_K unset to enable online adaptive batch Spec-K
# (k=4 for N<=2, k=3 for N>=3, auto-downshift to k=0 + 1/16 probe on prose).
# export HY4_BATCH_SPEC_K=3
export HY4_CHUNK_TOKENS="${HY4_CHUNK_TOKENS-4096}"
export HY4_VISION_MAX_PIXELS="${HY4_VISION_MAX_PIXELS-16777216}"

# Default MLA KV / checkpoint layout: lossless FP16 `layout 7` (`v1.0.1` · `b102-step44-512k`).
# Full-attention MLA rows stay 100% mathematically lossless FP16 (1,152 B/row) while SWA window
# components are trimmed 4,607 -> 512 rows, so 4K checkpoints shrink 221.7 -> 88.0 MB (-60.3%),
# 8K -47.5%, 16K -30.6% and 48K -14.6%. Trimmed checkpoints carry a `-swatrim` `state_abi`
# suffix, so they can never be restored as untrimmed ones (and vice versa) across ranks.
# Nothing to configure: to A/B the legacy untrimmed path, export HY4_NO_STEP29_SWA_TRIM=1
# (resumes `layout 5`) or touch /tmp/hy4-no-step29-swa-trim. The same release also widens the
# persistence yield 2 s -> 15 s (/tmp/hy4-persist-yield-ms) so fsync no longer dips cold prefill.

# Step 30 (`v0.8.0`) adds three default-ON lossless wins that need no configuration either:
#   * 96-row FP16 all-reduce verify cap (+8.1% on 12-way concurrency; HY4_NO_STEP30_AR_F16=1
#     or /tmp/hy4-no-step30-ar-f16 reverts to the 64-row band)
#   * Bf16GemmWmmaHy4V2 ViT GEMM + 6 fused epilogues (-25.7% GEMM+EPI;
#     HY4_NO_STEP30_VIT_GEMM=1 or /tmp/hy4-no-step30-vit-gemm)
#   * hy4_head_top4 + TIGHT_1.0 sampled Top-4 tree (HY4_NO_STEP30_SAMPLED_TREE=1 or
#     /tmp/hy4-no-step30-sampled-tree; live shape via /tmp/hy4-sampled-max-nodes,
#     -max-frontier, -k, -root-gap, -branch-gap, -min-accept)
# HY4_NO_STEP30=1 (or /tmp/hy4-no-step30) turns all three off in one shot.
#
# Optional Step 30 experiments (both measured net-negative, kept opt-in for A/B runs only):
# Track 1B swaps the DFly2 drafter backbone to Q4_K: +0.9% code, but -1.7% story, -3.9% 4K code,
# -3.1% conc 12 and +434.5 MiB/rank VRAM. Keep a Q4_K copy of the drafter under /data/hy4 and
# enable it explicitly:
#   # export HY4_DFLY_MODEL_R0=/data/hy4/dfly2-q4k.safetensors
#   # export HY4_DFLY_MODEL_R1=/data/hy4/dfly2-q4k.safetensors
#   # export HY4_DFLY_Q4K=1
# Track 3 uploads a second 207-op / 1,296 MiB XDNA2 NPU arena beside Arena-0 (2,045 MiB, 88 ops):
# 0.0%..+0.8% under SHEXP_ONLY, but ROUTED_UP -15.9%, WQA -9.8%, WQB -6.7% and +2.53 GiB host RAM.
#   # export HY4_STEP30_NPU_ARENA2=1
#
# Steps 31-44 (`v1.0.1` · `b102-step44-512k`) ship default-ON lossless improvements with nothing to
# configure; every component keeps a live escape hatch:
#   * Step 31: mid-T dispatch cliffs + fused ViT kQkvSplitBf16 (+4.0% at conc 12 T=84,
#     -70.8 ms live TP2 2048^2); opt out with HY4_NO_STEP31=1 or /tmp/hy4-no-step31.
#   * Step 32: unsplit in-pass checkpoints (+17.1% prefill at ~1.4K) + MlaPrefillFastKernel
#     hole fills; opt out with HY4_NO_STEP32=1 or /tmp/hy4-no-step32.
#   * Step 33: sampled/constrained mixed riders, disk-to-RAM promotion, fused MoE prep and
#     zero-spill indexer/router kernels; opt out with HY4_NO_STEP33=1 or /tmp/hy4-no-step33.
#   * Step 34: post-image multimodal Tree + PLD (+79.5% corpus-warm), <= 64-row ViT slice
#     yield (+23.7% active text decode), half-vocab TP2 stitch + subset verify logits,
#     --sessions > 8 queue auto-scaling and symmetric L1 RAM lending (+8 GiB up to
#     24 GiB/rank with `--cache-ram-bytes 17179869184`); opt out with HY4_NO_STEP34=1,
#     HY4_NO_STEP34_L1_LEND=1 or /tmp/hy4-no-step34.
#   * Step 35: zero-page-cache `O_DIRECT + io_uring` L2 NVMe I/O (DirectIoRing, lcm(576,4096)
#     row+LBA alignment, persistent RestoreReaderPool) + 8x4 MiB parallel prefetch and
#     4-deep pipelined SDMA CopyRowsIn on Rank 1 (2.55x faster 40K restore, 0.0 MiB page
#     cache); opt out with HY4_NO_STEP35=1 or /tmp/hy4-no-step35.
#   * Step 36: hipGraph DFly replay + zero-DFly PLD pre-bypass; opt out with HY4_NO_STEP36=1
#     or /tmp/hy4-no-step36.
#   * Step 37: Hy4.1-flash + DFly2.1 (`HY4_VARIANT=hy4` rolls back to Hy4-flash + DFly2),
#     intra-block causal DFly2.1 block MLA (+9.0% pure-DFly2.1 ABBA mean; opt out with
#     HY4_NO_STEP37_CAUSAL=1 or /tmp/hy4-no-step37-causal), compact batch base_logits, and
#     always-resident Q8_0 LC mirror (promoted default-ON in Step 38).
#   * Step 38 (`b94-step38`): official AngelSlim imatrix Q4_K_M Shard 1 (`hy4.1` defaults to
#     16x512K `524288` lossless FP16; legacy `hy4` stays `524288`; opt-in 1M via
#     `HY4_CONTEXT=1048576`), auto-scaled 6,672 MiB / 67.1M-row mlocked Engram RAM cache
#     on >= 96 GiB hosts (HY4_ENGRAM_CACHE_MB override), DflyDraftBatch hipGraph capture across
#     na=1..12, and default-ON DFly2.1 Q8_0 LC mirror (HY4_DFLY21_LC_Q8=0 or
#     /tmp/hy4-no-step38-lc-q8 reverts to BF16).
#   * Step 39 (`b95-step39`): default-ON lazy 64-probe-overflow SessionSam (2x32,768 =
#     65,536-token double-buffered online Suffix Automaton; allocates 0 B on normal prompts
#     and wakes only when a 3-gram chain hits 64 probes with best_mlen < 8, +19.75% on
#     80-record repetitive audit logs with 0% regression on normal prompts; opt out via
#     HY4_NO_STEP39=1, HY4_NO_STEP39_SAM=1 or /tmp/hy4-no-step39-sam; eager mode via
#     HY4_STEP39_SAM_EAGER=1). Opt-in experiments kept OFF by default after dual-APU ABBA:
#     HY4_STEP39_LOCAL_DFLY=1 (Mode 2 single-APU DFly2.1, -3.35% vs TP2-sharded),
#     HY4_STEP39_LOCAL_SLOTS_ONLY=1 (Mode 1, -2.69%), HY4_STEP39_MOE_PRUNE=1 (-0.48%), and
#     HY4_STEP39_SAM_GRAFT=1 (-0.06% neutral).
#   * Step 40 (`b97-step40`): zero-`userptr` lendable 2 MiB VMM `state_pages` L1 cache
#     (boot pre-commit capped by `HY4_STEP40_BOOT_RESERVE_GIB`, default `16`; refuses runtime
#     `hipHostRegister` fallback so `long_term_pinned_bytes=0`; opt out via
#     `HY4_NO_STEP40_STATE_PAGES=1` or `/tmp/hy4-no-step40-state-pages`), foreground
#     `PagePool::Acquire` auto-borrow (`HY4_NO_STEP40_BORROW=1` or `/tmp/hy4-no-step40-borrow`;
#     master opt-out `HY4_NO_STEP40=1` or `/tmp/hy4-no-step40`), and the `>512K`
#     `PrefillBesideDecode` `prefill_lookahead` non-overlap fix.
#   * Step 41 (`b98-step41`): default-ON lossless upgrades: 41B `s^2/27` column-dithered 2-bit
#     output-head screening with `group_dot` nomination (`HY4_NO_STEP41_HEAD_SCREEN=1` or
#     `/tmp/hy4-no-step41-head-screen`), 41C unpadded XOR-swizzled F16 LDS + `Q8Half` loader
#     with `kWholeFrag` spill guard (`+1.43%` 8K prefill; `HY4_NO_STEP41_F16_SWIZZLE=1` or
#     `/tmp/hy4-no-step41-f16-swizzle`), 41D `InstantiateGraph` stream-query fence
#     (`HY4_NO_STEP41_GRAPH_FENCE=1` or `/tmp/hy4-no-step41-graph-fence`), and 41E cache tail
#     trim / `returns_memory` / `grid_reach` / `OnStatePage` / `starved`
#     (`HY4_NO_STEP41_CACHE_TAIL=1` or `/tmp/hy4-no-step41-cache-tail`). Master opt-out:
#     `HY4_NO_STEP41=1` or `/tmp/hy4-no-step41`. Track 41A stays opt-in OFF by default after
#     dual-cable write-striped 68-thread APU ABBA falsification (IRQ exclusion + BlockingSync
#     regressed C1 AR decode `21.95 -> 19.97 tok/s` / `-9.0%`; enable explicitly via
#     `HY4_STEP41_IRQ_AFFINITY=1`, `HY4_STEP41_BLOCKING_SYNC=1`, or
#     `HY4_STEP41_DEVICE_SEND_WINDOWS=1` and matching `/tmp/hy4-step41-*` sentinels; override
#     off via `HY4_NO_STEP41_RDMA=1` / `/tmp/hy4-no-step41-rdma`).
#   * Step 42 (`b99-step42`): default-ON Greedy determinism, anti-jitter & N7_F3 tree:
#     session-slot `ResetSpecPldState` isolation (`HY4_NO_STEP42_SLOT_ISOLATION=1`),
#     `T<=16` exact FP32 RDMA AllReduce verify floor (`HY4_NO_STEP42_VERIFY_AR=1` /
#     `HY4_NO_STEP42_VERIFY_PREC=1`), cross-request `shared_corpus_` isolated OFF by default
#     (`HY4_NO_STEP42_CORPUS_ISOLATION=1` restores legacy default-ON; explicit opt-in via
#     `HY4_STEP26_CORPUS=1` or `/tmp/hy4-step26-corpus`, excluding `random_sampling` commits
#     with 24-tok prompt-tail seeding when enabled), in-session zero-DFly `mode=3` `5+2`
#     dual-branch Y-tree PLD + equal-length `>=6` alt tie filter +
#     `HasRankSymmetricSelfPld6` alignment + soft `0/1/2..8` cooldown
#     (`HY4_NO_STEP42_DUAL_PLD=1`), and calibrated `N7_F3` (`nodes=7, frontier=3, gap=1.4,
#     min_acc=0.28`) Greedy DFly2.1 tree (`HY4_NO_STEP42_GREEDY_TREE=1`). Master opt-out:
#     `HY4_NO_STEP42=1` or `/tmp/hy4-no-step42`.
#   * Step 43 (`b100-step43`): default-ON lossless upgrades: 43A token-healing byte-aligned
#     in-session PLD with BPE-divergence guard, 1-shot sub-token streak-break cooldown heal,
#     and 7-token cold cap (`HY4_NO_STEP43_BYTE_PLD=1` or `/tmp/hy4-no-step43-byte-pld`),
#     43C concurrent `C=2..12` asymmetric `k_s` (`ema>=760` promote, `ema<180` trim) + wider
#     batched PLD + `SyncBatchSpec` max-drafts fix (`HY4_NO_STEP43_ASYM_BATCH=1` or
#     `/tmp/hy4-no-step43-asym-batch`), 43D `spin_yield_mask=511` + `IBV_SEND_INLINE=256`
#     (`HY4_NO_STEP43_RDMA=1` or `/tmp/hy4-no-step43-rdma`), and 43D fused Indexer top-k
#     candidate remap (`HY4_NO_STEP43_LONGCTX=1` or `/tmp/hy4-no-step43-longctx`). Master
#     opt-out: `HY4_NO_STEP43=1` or `/tmp/hy4-no-step43`. Honesty-gated opt-in OFF by default
#     after same-boot ABBA falsification: `HY4_STEP43_DFLY=1` / `/tmp/hy4-step43-dfly`
#     (`>3`-tok `DFly2.1` GEMV, +0.20 ms/r slower than WMMA), `HY4_STEP43_HOST_AR=1` /
#     `/tmp/hy4-step43-host-ar` (CPU-span `AllReduceHost`, 0.00% neutral), and
#     `HY4_STEP43_HOST_AR_SLOTS=1` / `/tmp/hy4-step43-host-ar-slots` (GPU-slot D2H host-AR,
#     +0.47 ms/r slower than zero-copy `QueuePartial`).
#   * Step 44 (`b101-step44`, `v1.0.0`): default-ON lossless upgrades: zero-copy
#     `BorrowRowsView` + `512 MiB` unlent floor + idle long-slot reclaim + near-tail
#     `PersistGrid` (a `378K` request persisted both `376,832`/`5.91 GB` and
#     `378,180`/`5.94 GB` in `30 ms` chunk-shared with `0` `capture_refused`), sub-8K
#     `256`-tok in-pass grids (`pt=5975` warm turn `0.0% / 4.612 s -> 98.5% / 0.420 s`,
#     **`11.0x` faster**), `C=16` single-pass `batched-w16` (`16×1M`, `860` kernels
#     `PRIV=0`), `>=128K/256K` depth isolation (`1×378K` + `4×685` coalesced at
#     `32.8–35.2 t/s` in `9.86–10.21 s` vs `37–58 s`), `T=160..287` short-tail SP2
#     (`-30.1 ms` / `-6.1%` TTFT), opt-in `HY4_KV_Q8=auto` (`>=1M`, `-41.7%` MLA KV)
#     with `-q8kv` cache isolation, and thread-safe `Reset`/`Invalidate` (`current_`
#     clobber removed, `reset_stream_`, `shared_corpus_mu_`, `STRESS_OK 11/11`, `0` errors).
#     Opt-out: `HY4_NO_STEP44=1` or `/tmp/hy4-no-step44`, plus `HY4_NO_STEP44_*`
#     sub-toggles / `/tmp/hy4-no-step44-*` sentinels.
#   * Step 44.1 (`b102-step44-512k`, `v1.0.1`): default `16 × 512K` lossless FP16 `layout 7`
#     pool (`full_context_sessions=2`, `shared_state_bytes=13,771,530,640` / `12.83 GiB`,
#     `VmSwap: 0 kB` on both nodes), `Step44StateCapEnabled()` `16 GiB` L1-cache/Rank 1
#     headroom reservation in `StateCapacityBytes()` (`HY4_NO_STEP44_STATE_CAP=1` opts out;
#     `HY4_STATE_CAPACITY_GIB` overrides capacity), `>=256K` solo tree isolation extended to
#     `StepPrefillBesideDecode` (`512K` depth decode `2.5 -> 30.9 tok/s`, `12.4×`; live
#     `338K + 4×short` mixed load kept `plan=serial-fallback`, `batch_width=1`, `70.7 tok/s`),
#     `C=5..8` `verify_budget` capped at `T <= 32` (`ema >= 460` row-cap promotion restricted
#     to `C <= 4`; Distinct Cold `C8` `102.3 -> 120.4 agg`, `16.7 med`, `TTFT p95 765 ms`,
#     `SLO max_streams 4 -> 8`), and `Step44AutoKvQ8Enabled` default `min_ctx`
#     `524288 -> 1048576` (`512K` stays lossless FP16 `layout 7`; opt-in `HY4_CONTEXT=1048576`
#     still supports `HY4_KV_Q8=auto` -> `-q8kv`).
#   Combined: HY4_NO_STEP31..44 plus HY4_NO_STEP3x_* / HY4_NO_STEP40_* / HY4_NO_STEP41_* / HY4_NO_STEP42_* / HY4_NO_STEP43_* / HY4_NO_STEP44_* / /tmp/hy4-no-step*.

# Optional: MLA KV cache quantization layered on top of the lossless FP16 `layout 7` default.
# Leave HY4_KV_Q8 unset (or `0`) for production lossless FP16 (`layout 7`, 1,152 B/row).
# `HY4_KV_Q8=1` forces Q8_0 (`layout 6`, 672 B/row, `-41.7%` MLA KV, 5 x 512K slots) on all
# contexts; `HY4_KV_Q8=auto` enables it only when the resolved context is >=
# `HY4_KV_Q8_AUTO_MIN_CTX` (default `1048576`, so `512K` stays lossless FP16 and only
# opt-in `1M` auto-enables Q8). `ops/hy4-tp2.sh` automatically appends `-q8kv`
# to the resolved cache directory whenever Q8 is active (only if the path does not already end
# in `-q8kv`), so `layout 6` and `layout 7` checkpoints never share a cache dir. Explicit
# HY4_CACHE_DIR_R0/R1 overrides still win, e.g.:
#   HY4_CACHE_DIR_R0=/data/hy4-cache/hy41-cache-r0-q8kv
#   HY4_CACHE_DIR_R1=/data/hy4-cache/hy41-cache-r1-q8kv
# export HY4_KV_Q8=auto
# export HY4_KV_Q8_AUTO_MIN_CTX=1048576

# Step 45 (`b103-step45`, `v1.0.2`) ships default-ON scheduling and prefix-cache upgrades with
# zero kernel or weight changes and the default `16 × 512K` lossless FP16 `layout 7` pool
# unchanged (`--served-model-name hy4.1-flash`, `VmSwap: 0 kB` on both nodes, `860` zero-spill
# kernels). Nothing needs to be configured; every component keeps a live escape hatch:
#   * Step 45A (fast-lane scheduling & small-disk skip): true SJF among short peers
#     (`decoding.empty()`), elastic tail absorption (`769..960` tok beside active decoders,
#     warm ABBA `852.6 ms` vs `1,152.4 ms` / `1.35×` faster TTFT), `kMultiPrefillMaxRequests=16`
#     with `PrefillBatch` cap `12 -> 16` (`14`-way burst `requests=14 rows=1036 ms=905.0`),
#     `<=128`-tok `prefer_decode_rounds == 1` bypass with a `>=256K` solo guard, `WarmDisk`
#     skipping `<=64 MiB` disk checkpoints behind cold prefills, and a `500 ms` TTL cache for
#     `/tmp/hy4-no-step45*` sentinel checks. Opt out with `HY4_NO_STEP45_SCHED=1` or
#     `/tmp/hy4-no-step45-sched`.
#   * Step 45B (smart prefix cache & explicit `cache_control`): automatic `system+tools` in-pass
#     capture (`229.7 ms` vs `621.7 ms`, `2.9×` faster), Anthropic `/v1/messages` and OpenAI
#     `/v1/chat/completions` `cache_control` validation (`HTTP 400` on invalid requests,
#     including recursive `tool_result.content`), `kSharedBranchMinTokens 192 -> 128`
#     (`191.0 ms` vs `444.4–469.8 ms`, `2.3×–2.5×` faster), long-prefix `PersistGrid` /
#     `kContinuation` fix (preserves `64K`/`128K`/`256K`/near-tail grids and `purpose=2`), and
#     a ViT image-prefix skip that prevents double-encoding. Opt out with
#     `HY4_NO_STEP45_CACHE=1` or `/tmp/hy4-no-step45-cache`.
#   * Master opt-out: `HY4_NO_STEP45=1` or `/tmp/hy4-no-step45` disables both Step 45A and 45B.
#   * Honest Track 45C revert: `min_op_rows=256` NPU, `T=65..255` coalesced MoE, and
#     `T=128..159` short SP2 were falsified by same-boot ABBA and stay reverted.
