# Hy4-Flash TP2+SP2+XDNA2 Engineering & Optimization Deep Dive (`v0.4.0` · `b64-step15`)

**English** · [简体中文](OPTIMIZATION.zh-CN.md) · [Panoramic Operator & Kernel Guide](OPERATOR_OPTIMIZATION_GUIDE.md) · [Back to README](../../README.md)

This document summarizes the kernel, scheduler, distributed pipeline, heterogeneous XDNA2 NPU offload, and lossless speculative decoding engineering behind **`v0.4.0` (`b64-step15-lossless`)** across Steps 1–15 on dual **AMD Strix Halo** (`Ryzen AI MAX+ 395`, `gfx1151` GPU + `RyzenAI-npu5` XDNA2 NPU, ROCm 7.2.4, `usb4_rdma0`).

---

## 1. Hardware Power Envelope & Physical Roofline

Using `rocm-smi` on the live `4,096`-token cold prefill workload established the true physical ceiling of a sustained Strix Halo APU socket:

1. **APU Socket Power Clamp (`120 W` / `118.03 W` measured)**:
   - Short microbenchmarks (`< 50 ms`) burst to `sclk = 2,900 MHz` (`52.7 TFLOP/s` theoretical FP16 WMMA).
   - Sustained `16K`–`128K` cold prefill pins the APU socket at **`118.03 W`**, clamping `sclk` to **`2,181 MHz`** (`35.73 TFLOP/s` 100% Matrix Core peak per rank; RDNA 3.5 executes `v_wmma_i32_16x16x16_iu8` and `v_wmma_f32_16x16x16_f16` at the same 32-cycle instruction rate).
2. **Irreducible FLOPs per `T = 4,096` Chunk per Rank (`58.1 TFLOP`)**:
   - `attn.proj` (`wq_a`, `wkv_a`, `wq_b`, `absorb_q`, `indexer prep`): `4.59 TFLOP`
   - `attn.core` (`30` SWA layers `window=512` + `12` Sparse MLA/Indexer layers `top_k=2048`): `7.88 TFLOP`
   - `attn.out` (head-sharded `wv_b` + `attn_gate` + col-sharded `wo`): `16.10 TFLOP`
   - `ffn` (`40` TP2 MoE layers `gate_exps + up_exps + down_exps` + `router/shared/routed_down/up` + `blk.0` `13,824` dense FFN): `23.40 TFLOP` math + `~5.6 TFLOP` `128/160`-slot WMMA padding across `512` routed experts = **`29.0 TFLOP`**
   - `engram`: `0.50 TFLOP`
   - **100% ideal WMMA floor** (`VALU=0 / VMEM=0 / RDMA=0`): `58.1 / 35.73 = 1,626 ms` (`2,519 tok/s`).
   - **Realistic practical roofline** accounting for RDNA 3.5 `Q8_0`/`Q4_K`/`Q6_K` online dequantization (`~63%` matrix-unit duty cycle) plus non-overlapped Engram/Indexer/RDMA tail (`~300 ms`): **`~2,850–2,950 ms / 4,096 tok` (`~1,390–1,435 tok/s`)**.
   - `b56-step7` measures **`2,858.7–2,980.6 ms / 4,096 tok`** (`16K` end-to-end `1,385 tok/s`), reaching **~97%** of the sustained `118 W` physical ceiling.

---

## 2. Step 7: TP2 Sequence-Parallel (SP2) Prefill Pipeline & `-O3 -g0` Kernels

### 2.1 Build Flags & Full-Width Chunk Scheduling
1. **Explicit `-O3 -g0` on HIP Kernel Targets**:
   - In `src/models/hy4_flash/CMakeLists.txt`, `src/models/hy4_flash/extension.cmake`, and `src/families/qwen/kernels/CMakeLists.txt`, HIP device libraries compile with `-O3 -g0 -U_FORTIFY_SOURCE` (without `-ffast-math`), eliminating `RelWithDebInfo` (`-O2 -g`) debug-metadata register pressure and restoring instruction scheduling/unrolling while preserving bit-exact IEEE rounding (`sha256=6f6094b2c58153a6`).
2. **Solo Long-Request Full `T = 4,096` Chunking (`src/sched/policy.cpp`)**:
   - Fixed `Policy::Next` forcing `T = 1,024` slices even with zero active decoders or short waiters, which previously re-streamed `~45 GiB/rank` of weights 4× per `4,096` tokens. (`/tmp/hy4-no-step7` and `/tmp/hy4-prefill-slice` remain available as instant runtime overrides.)

### 2.2 SP2 Halving & Single-Inflight RDMA Overlap (`src/models/hy4_flash/engine.cpp`)
Each `T = 4,096` prefill chunk is split by sequence between **Rank 0 (`[0..2047]`)** and **Rank 1 (`[2048..4095]`)**. Every non-head-sharded operator (iHC norm/mix, `wq_a`, `q_a_norm`, `wkv_a`, KV ring stores, Indexer K/V/Gate/Proj, Sparse Indexer `select_batch`, MoE Router, `routed_down`, Shared Expert, `routed_up`, Dense FFN) immediately drops to **1/2 FLOPs and 1/2 activation bandwidth per rank**, while the remaining exchanges ride cleanly inside compute windows:

1. **`q_pack` Overlap**: Async transfer of packed `own_qr_f16 + kv_f16 + idx_iv/ig/weights` overlaps completely with local GPU execution of `wq_b(own) + absorb_q(own)` and `indexer_attn_q_b(own) + RopeTailTokens(own)`.
2. **`q_norm` Overlap**: `own_norm_f16 -> peer_norm_f16` (`12 MiB`) finishes inside the `wq_b(peer) + absorb_q(peer)` and SWA/MLA attention window.
3. **Single-Pass `wv_b + attn_gate` + FP16 ReduceScatter + 1-Launch iHC Fusion**:
   - `hy4_apply_wv_f16_in_half` and `LaunchBatchedQuantGEMMAttnGateFp16InHalf` run single-pass (avoiding a double `1.14 GB` read under the `118 W` power wall).
   - `wo(peer)` FP16 exchange overlaps with `wo(own)`, followed by single-launch `hy4_hc_step_fused_f16` fusing FP16 peer addition, `attn_post_norm`, iHC state transition, and next-stage `ffn_norm` FP16 output.
4. **Cross-Layer Async Engram + Asymmetric `GU160/DN128` MoE + `q_lat1` Overlap**:
   - Async NVMe Engram launch advances immediately after the previous Engram gate (`blk.1` Engram overlaps with `blk.0` Dense FFN; MoE `engram_kv(bg_peer)` hides inside `q_moe_in`), cutting `engram` stage time from `135.4 ms` to **`79.7–84.6 ms`**.
   - Routed experts use asymmetric **`GU 160` (`routed_f16_160_512_kernel`, 1024 threads) + `DN 128` (`routed_f16_128`, 512 threads dual-residency)** while overlapping `routed_up(o_s0)` and the first half of `hy4_hc_step_fused_f16(o_s0)` inside `q_lat1`, slashing `[ar-profile]` `latent wait_ms` from `473.9 ms` to **`205.1 ms` (`-56.7%`)**.

### 2.3 Chunk Stage Timing Comparison (`16K` Cold Prefill, `17,904` tok)

| Stage (`4,096` tok eq.) | Baseline `OFF` (`4 × T=1024`) | `b56-step7` (`T=4096`) | Delta |
|---|---:|---:|---:|
| `engram` | `222 ms` | **`79.7–84.6 ms`** | **`-62%`** |
| `attn.proj` | `588 ms` | **`326.8–331.8 ms`** | **`-44%`** |
| `attn.core` (SWA + MLA + Indexer) | `672 ms` | **`582.6–597.1 ms`** (`idx.prep 1.0 ms`) | **`-13%`** |
| `attn.out` | `1,356 ms` | **`725.6–730.4 ms`** | **`-46%`** |
| `ffn` (`experts` + shared + dense) | `2,084 ms` | **`1,214.2–1,229.5 ms`** | **`-42%`** |
| **Total per `4,096` tokens** | **`~4,940 ms`** | **`2,980.6–3,028.6 ms`** | **`-40%`** |

---

## 3. Step 6: TP2-Sharded DFly2 WMMA Drafter & Fused `HeadArgmax`

Before Step 6 (`b54-step5b`), speculative decoding spent `28.7–29.2 ms/round` inside the 5-layer dense DFly2 drafter (unsharded `828.3 MB/rank` weights + scalar attention) and wrote `[T, 60416]` FP32 logits to DRAM for `argmax`:

1. **TP2-Sharded DFly2 (`16 heads/rank`, `inter=4608/rank`, `+142 MiB/rank`)**:
   - `DflyMlaBlockKernel` / `hy4_dfly_mla_f16` evaluates `8 tokens × 4 heads = 32` rows per workgroup with WMMA, streaming directly from KV cache + block KV without `dfly_gather_half` copies.
   - `hy4_dfly_kv_store_f16` and `hy4_dfly_slot_prep_batch` eliminate per-slot H2D `hipMemcpy` calls and small-kernel launch overhead.
2. **Fused Zero-DRAM `hy4_head_argmax` (`1 <= T <= 64`)**:
   - Computes `[16, 64]` WMMA output logits in registers + in-LDS `ds_bpermute` row-max reduction (`BF16`, `Q8_0`, `Q4_K`, `Q6_K`), writing only the winning `(token_id, prob)` into `tp_buf` and saving `23 MB` of DRAM logit traffic per `6×48K` verify round (`1.12–1.33 ms` vs `1.72–2.50 ms`).
   - Full logit path remains intact when `need_full_logits == true` (grammar / strict `json_schema` / non-greedy sampling).
3. **Renewal-Reward Speculative Cutoff**:
   - Since each speculative verify row pulls `~16` experts across 41 trunk layers (`~5.5 ms`), truncating low-confidence trailing draft slots (`batch_min_accept = 0.15`, `min_accept = 0.34`) raises `6×48K` All-RAM decode speed from `128.94 ms/rnd` (`21.9 tok/s`) to **`102.05–104.06 ms/rnd` (`27.6–28.2 tok/s`, `155.0 tok/s` aggregate)**, cutting `turn_p50` to **`11.2–11.4 s`**.

| `6×48K` Matched Control (300-tok turns, `HY4_THINK=off`, `100%` RAM hit) | `ms/round` | `decode_med` | `aggregate` | `turn_p50` |
|---|---:|---:|---:|---:|
| Step 6 `OFF` (Step 5b baseline, `/tmp/hy4-no-step6`) | `137.92 ms` | `20.6 tok/s` | `117.7 tok/s` | `15.1 s` |
| `KERNELS ONLY` (TP2 DFly2 + Fused `HeadArgmax`, `/tmp/hy4-no-step6-policy`) | `128.94 ms` | `21.9 tok/s` | `126.4 tok/s` | `14.3 s` |
| **`DEFAULT ON` (`b55-step6` / `b56-step7`)** | **`102.05 ms`** | **`28.2 tok/s`** | **`155.0 tok/s`** | **`11.2 s`** |

---

## 4. Zero-Spill `gfx1151` ELF Register Audit & Precision Guards

Every `gfx1151` device object built for `b56-step7` was audited via `clang-offload-bundler` + `llvm-readelf --notes` and verified against `hy4_ops_test` (`HY4_OPS_OK`, exit `0`):

| Object | Kernel Symbol | `vgpr` | `sgpr` | `lds (B)` | `vsp` | `ssp` | Design Notes |
|---|---|---:|---:|---:|---:|---:|---|
| `hy4_proj_gemm.hip.cpp.o` | `absorb_q_128x512_kernel<true>` | 174 | 35 | 40960 | **0** | **0** | Single WG computes all 512 cols + 64-dim non-fast-math RoPE; single `67.1 MB` `b_q_` read |
| `hy4_proj_gemm.hip.cpp.o` | `proj_batched_256x256_grid_kernel` | 156–166 | 35–36 | 40960–65536 | **0** | **0** | Wide WMMA batched head projection (`wv_b` & tail fallback) |
| `hy4_mla_fused.hip.cpp.o` | `SwaPrefill128Kernel<false\|true>` | 192 | 32 | 59136 | **0** | **0** | Enabled for `n_tokens >= 512`; 1024 threads, 16 queries × 8 heads, software KV prefetch |
| `hy4_mla_fused.hip.cpp.o` | `MlaPrefillFastKernel<false\|true>` | 167 | 26 | 10240 | **0** | **0** | `32` waves/WGP residency, register-staged sparse KV |
| `hy4_dense.hip.cpp.o` | `moe_wsum_16x1536_fast_kernel` | 69–77 | 22 | 0 | **0** | **0** | Unrolled `uint4` reads for `n_used=16, latent=1536` |
| `hy4_dense.hip.cpp.o` | `hc_step_fused_1024_kernel` | 13–19 | 22–52 | 1028–1316 | **0** | **0** | 1-launch Post-RMSNorm + FP16 Peer RS + iHC transition + next `ffn_norm` |
| `hy4_f16_mm.hip.cpp.o` | `routed_f16_160_512_kernel<Q4K,1,1>` | 186 | 38 | 46720 | **0** | **0** | 160-slot 1024-thread fused `Q4_K` Gate+Up + SwiGLU |
| `hy4_f16_mm.hip.cpp.o` | `head_argmax_quant_wmma_kernel<Q8,1..3>` | 120–248 | 35 | 4608–13824 | **0** | **0** | In-LDS `ds_bpermute` row-max without DRAM logit store |
| `hy4_mla_fused.hip.cpp.o` | `DflyMlaBlockKernel<true\|false>` | 177–178 | 28–38 | 37056 | **0** | **0** | WMMA DFly2 block attention directly over KV cache |

> **Accuracy invariants verified**:
> 1. Keeping `kEngSliceRows = 384` and an unsplit `dense_down` preserves bit-exact 1-ULP GEMM behavior and exact greedy parity (`sha256=6f6094b2c58153a6`).
> 2. Scoping `SwaPrefill128/64` strictly to `n_tokens >= 512` eliminates short-sequence edge drift (`BMP/GIF` `T=105`, uncached tool calls `T=265`), achieving **`49/49 PASS (0 failures)`** on [`verify-harness.py`](../../benchmarks/verify-harness.py).

---

## 5. Steps 11–12 (`b60..b61`): Breaking the GPU Power Wall with 88-Op XDNA2 NPU Offload

Because sustained cold prefill clamps the `gfx1151` GPU at the **`118 W` APU socket wall**, offloading `Q8_0` linear projections onto Strix Halo's **50-TOPS XDNA2 NPU** (`RyzenAI-npu5`, `bfpgemm` block-FP16 tiles) adds orthogonal matrix throughput outside the GPU clock clamp:

1. **Tier-0 `2.00 GiB` Multi-Operator NPU Arena (`src/models/hy4_flash/npu_offload.cpp`)**:
   - Uploads **`88` operators** per rank (`42` `attn_gate` + `4` `engram_kv` `[blk.01, 11, 21, 31]` + `42` `wo` = `2,045.25 MiB` <= `2 GiB` hardware limit).
   - Uses write-back cached `hipHostMallocCoherent` staging + 4-thread parallel copy (`>= 2 MiB`), avoiding Strix Halo GPUVM+SMMU dual-IOMMU mapping faults (`try_zerocopy = false`) while eliminating uncached WC host read bottlenecks.
2. **SP2 Heterogeneous Overlap & Input-Space Engram Reduce-Scatter**:
   - Splits `T >= 1536` SWA attention into two halves so `peer` `attn_gate` runs on XDNA2 Slot 1 concurrently with GPU SWA + `wv_b`.
   - Performs FP16 Reduce-Scatter on normalized `[T, 1536]` Engram inputs (`25.2 MiB` across 4 layers vs `251.7 MiB` output RS — **`10×` less USB4 RDMA traffic**), then offloads `[15360, 1536]` `engram_kv` asynchronously to XDNA2.
   - Upgrades `Q6_K` `down_exps` to `routed_f16_160_dn_2wg_kernel` (`168 VGPR`, `0/0` spill, 2 WGs/WGP) and Q8_0 prefill GEMM to `<128,128,4,4>` (`140–164 VGPR`, `0/0` spill).
   - **Measured Cold Prefill**: **`1,458.3 tok/s`** at `16K` (`12.61 s`) and **`1,451.5 tok/s`** at `48K` (`37.79 s`).

---

## 6. Steps 8–10 & 13 (`b57..b62`): Top-2 Tree Speculation & 3-WG/WGP Lossless Decode

1. **3-WG/WGP (`48` waves/WGP) `routed_f16_small512_kernel` (`T = 2..64`)**:
   - Halves `!kPair && kOutHalf` epilogue shared memory (`16,960 B -> 8,512 B`), enables `Q6_K` superblock software prefetch, and keeps `VGPR = 98–124` (`0/0` spill), tripling wave residency over 1-WG/WGP `routed_f16_kernel` and cutting `6×48K` (`T=20..23`) MoE time by `-10.7 ms/round`.
2. **DFly2 Transition & Single-Roundtrip Slot Fusion (`hy4_dfly_residual_norm_f16`, `fuse_batch_slot`)**:
   - Fuses `AllReduceDeferAdd` peer sum + optional `post_proj_norm` + `dfly_x_ += u` + next-layer FP16 `rms_norm` across all 10 DFly2 transitions (`30–32 VGPR, 0/0 spill`).
   - Packs `hy4_head_argmax` + `dfly_conf_w_` into a single USB4 `AllReduce` + pinned D2H copy per batch slot and skips redundant `SyncBatchSpec` via symmetric `out_tp_synced` verification; combined with optimal `HY4_BATCH_SPEC_K=3`, batch draft overhead drops from `18–24 ms` to **`6.6–9.3 ms`**.
3. **Zero-Spill Multi-Session Sparse MLA (`use_dec_batch_split8`), SWA (`use_b3` `T>=1`), Register Indexer (`prune_exact_reg_kernel`), & Self-Resetting TP2 Stage**:
   - Eliminates SWA `kSplitD=4` register spills (`185 VGPR, 0/0 spill`), restores `n_splits=4` on `T=17..64` sparse MLA, enables register-resident `prune_exact_reg_kernel<true>` (`190 VGPR, 0/0 spill`), and removes ~95 `hipMemsetAsync(arrivals, 0, 4)` calls per decode cycle.
   - **Measured Decode (`Q4_K_M` 100% untouched)**: `4K code 64` **`57.3 tok/s`** (`sha256=6f6094b2c58153a6`), `1×48K code` **`47.9 tok/s`** (`agent-bench` median **`60.4 tok/s`**), `6×48K conc-256` **`114.3 tok/s`** (`conc-64` **`121.4 tok/s`**, warm 6-agent **`136.4 tok/s`**, `itl_p95 = 100 ms`).

---

## 7. Step 14 (`b63-step14-lossless`): Dedicated `Q4_K` Draft Head, Online Adaptive `Spec-K`, Multi-Projection Fusion & Sub-2s L2 Cache Recovery

1. **Dedicated `Q4_K` DFly2 Draft Head + Coalesced `head_q4k_gemv_kernel` (`49–76 VGPR, 0/0 spill`)**:
   - Because every speculative token is strictly verified or corrected by `TargetHead()` (`Q8_0` `draft_head_`, kept **100% untouched**), converting an on-device `Q4_K` mirror (`dfly_head_q4k_`, `+52.2 MiB/rank`) cuts per-slot drafter head memory reads by **`-47%`** (`98.5 MB -> 52.2 MB/rank`) with zero change to the greedy output distribution (`sha256=6f6094b2c58153a6`).
   - `head_q4k_gemv_kernel<1..6, kTop2>` assigns 1 vocabulary row per Wave32 (`24–32 waves/CU` residency) with in-LDS Top-1 / Top-2 + partial softmax reduction and unconditional single-roundtrip `fuse_slot` / `fuse_batch_slot`, pushing `1×48K code` to **`48.0 tok/s`** (`+7.1%` vs `Q8_0` head) and `1×48K agent-bench` median to **`61.3 tok/s`** (`itl_p95 = 89 ms`).
2. **Online Deterministic EMA Adaptive Batch `Spec-K` & `BesideDecodersSlice = 512`**:
   - Keeps single-stream Top-2 tree speculation (`PlanDecodeStep`) at full `width = 6` (`26.7 tok/s` even on low-acceptance prose vs `17.8 tok/s` at `k = 0`), while `PlanDecodeBatch` tracks per-session integer acceptance EMA (`ema_accept_pm_`): selecting `width = 4` for `N <= 2` (`2×48K code`: **`54.9 tok/s`**), `width = 3` for `N >= 3`, and automatically downshifting to `width = 0` (with a `1/16` `width = 2` recovery probe) when `N >= 3 && max_ema < 140` — lifting `6×48K` prose throughput from `53.2–58.9 tok/s` to **`78.9 tok/s` (`+35–48%`, `83.7 tok/s` steady)**.
   - Tightening `BesideDecodersSlice` from `1024` to **`512`** (`src/sched/policy.cpp`) cuts `mixed parallel 4 128 16000` prefill window from `22.0 s` to **`15.8 s` (`-28.2%`, `1,061.8 tok/s`)** and trims short-arrival TTFT behind a `32K` prefill from `6.24 s` to **`5.23 s` (`-16.2%`)**.
3. **3-Way / 2-Way Multi-Projection Fusion, Persistent `EngramPrefetchPool` & `blk.0` W2 Overlap**:
   - Fuses `wq_a + wkv_a_mqa + indexer_attn_k` via `hy4_gemv_triple` (`T <= 8`) and `hy4_f16_dense_triple` (`17 <= T <= 64`, `0`-bit-diff across `DenseMatmulN` precision boundaries), plus `wq_b + indexer_attn_q_b` with `80`-WG Split-K=2 (`9 <= T <= 64`, `0/0` spill), eliminating 54 small launches per decode step.
   - Replaces per-step `std::thread` creation with a persistent 4-thread `EngramPrefetchPool` and moves `blk.0` decode `il = 1` Engram prefetch to Window-W2 (after `blk.0` attention launch, overlapping `engram_kv` RDMA with `blk.0` Dense FFN).
4. **Checksummed `entries.meta` + 16-Thread `OpenAt` Recovery & Exact `SendHello` Barrier (`src/cli/serve/tp_peer_store.cpp`, `tp_executor.cpp`)**:
   - Recovers `95,919` `.tps` shards (`67.11 GB`) in **`1,421 ms`** (`4,921 ms` cold without `entries.meta`, vs `23–120 s` previously) and defers Rank 1's `bulk_->SendHello` until all slots, backing, `TpPeerStore`, and constraint vocabulary are initialized — cutting `GUFO_TP_LOAD_GRACE_SECONDS` from `120–300 s` to **`2 s`** and total post-weight startup wait from `143–420 s` to **`5.4 s` (`-96.2%` to `-98.7%`)**.

---

## 8. Step 15 (`b64-step15-lossless`): Narrow-K GEMV, Batched DFly2 Prep Fusion, Neuro-Symbolic PLD, Single-Pass Mixed NPU Prefill & Multi-Session Cache Isolation

1. **Narrow-`K` Empty-Slice Elimination & Wide `160`-WG SwiGLU / `96`-WG `routed_down` Split-K=2 (`hy4_gemv.hip.cpp`, `hy4_f16_mm.hip.cpp`)**:
   - Scales `split_gemv_kernel` `kSlices` to `1 / 2 / 4 / 8` for `k <= 256 / 512 / 1024 / >1024` (`0/0` spill, **0-bit-diff**), eliminating 50–75% empty threadgroup slices across all 40 MoE `routed_down` (`k = 1024`) and `shared_down` (`k = 512`) layers at `T <= 8`.
   - Expands `Small3Sk2Scratch::kMaxBlocks` to `160u`, fusing `blk.0` TP2 `ffn_gate + ffn_up` (`108` blocks) into one SwiGLU launch and enabling `96`-WG Split-K=2 on `routed_down` (`[3072, 1024]`) for `T = 16..64` (`0/0` spill, **0-bit-diff**).
2. **Batched DFly2 Feature Prep (`18 -> 2` Launches), Pinned Async H2D & Rank-0 Neuro-Symbolic PLD (`hy4_layer.hip.cpp`, `engine.cpp`)**:
   - `hy4_dfly_fuse_prep_batch` (`9 VGPR, 0/0 spill`) and `hy4_dfly_fuse_gate_batch` (`9 VGPR, 0/0 spill`) collapse 18 per-session launches in 6-way `DflyDraftBatch` down to 2 grid launches, while pinned async H2D cuts `[dfly-batch]` `fuse` host overhead by **`-87.5%`** (`0.48 ms -> 0.06 ms`) and `[dfly-tree]` `fuse` to **`0.0 ms`** — lifting `6×short code` throughput by **`+42.5%`** to **`195.1 tok/s`** and `1×4K code` to **`60.0 tok/s`**.
   - Lazily indexes prompt/context 3-grams per `State` on Rank 0 and piggybacks neuro-symbolic continuation branches onto `k = 1`'s existing `AllReduce` frame (`0` extra collectives), pushing `1×48K agent-bench --long` median decode speed to **`65.3 tok/s`** (`+6.5%` vs `b63`, `+84%` vs `b48`).
3. **Single-Pass `T = 512..1023` Mixed Prefill-Beside-Decode + `512`-Row XDNA2 NPU Offload (`engine.cpp`, `npu_offload.cpp`)**:
   - Raises `min_slice_out_rows` from `512` to `1024` (with consistent FP16 `out_half_ok` / `swa_out_half`), eliminating 3× `wv_b + attn_gate + wo` weight re-reads (`6.27 GB -> 2.09 GB/chunk`) and 84 redundant `kArAttnOut` collectives on `T = 516` mixed chunks while offloading the `512` prompt rows onto XDNA2 NPU — lifting `mixed parallel 4 128 16000` to **`1,109.6 tok/s`** (`+46.0%` vs `b62`) and sustained 35-pass `mixed parallel 4 512` decoder throughput by **`+14.2%`**.
4. **Per-State `restored_logits` Isolation, `ReconcileComponentState` Reset & Zero-Sync `SelectNext` (`engine.cpp`, `cache_adapter.cpp`, `runner.cpp`)**:
   - Isolates restored vocabulary logits per `State` (preventing concurrent 16-thread `CopyPrivateIn` races on the global `logits_` buffer), clears stale `pending_` / `logits_` on slot reuse, trims unconsumed draft tokens on mid-block EOS, and returns `hy4.pending()` in `0.000 ms` during Rank 1's post-batch `ChooseGreedy` check (eliminating 6× `hipDeviceSynchronize() + 483 KB` D2H copies per batch step).
