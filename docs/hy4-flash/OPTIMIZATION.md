# Hy4-Flash TP2+SP2+XDNA2 Engineering & Optimization Deep Dive (`v1.0.2` · `b103-step45`)

**English** · [简体中文](OPTIMIZATION.zh-CN.md) · [Panoramic Operator & Kernel Guide](OPERATOR_OPTIMIZATION_GUIDE.md) · [Back to README](../../README.md)

This document summarizes the kernel, scheduler, distributed pipeline, heterogeneous XDNA2 NPU offload, lossless speculative decoding, multimodal ViT and memory-lifecycle engineering behind **`v1.0.2` (`b103-step45`)** across Steps 1–45 on dual **AMD Strix Halo** (`Ryzen AI MAX+ 395`, `gfx1151` GPU + `RyzenAI-npu5` XDNA2 NPU, ROCm 7.2.4, `usb4_rdma0`), shipping **`Hy4.1-Flash` + `DFly2.1`** with a **`16 × 512K`** lossless FP16 TP2 session pool.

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

---

## 9. Step 16 (`b65-step16-lossless`): Six Zero-Spill, 0-Bit-Diff Kernel Upgrades

Step 16 is a pure kernel-engineering step: six independent changes, each gated on `vsp = 0 / ssp = 0` in the ELF audit and `memcmp == 0` in `hy4_ops_test`, and each landing **0-bit-diff** against the `b64` reference path (`sha256=6f6094b2c58153a6`).

1. **`split_gemv_kernel` template sweep ([`hy4_gemv.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_gemv.hip.cpp))**:
   - All **`144` template variants** (`kType` × `kCols` × `kSwiGLU` × `kSlices`) were re-audited and verified **`0 SGPR spill, 0 VGPR spill`**, so the narrow-`K` slice pruning from Step 15 is spill-free across the entire instantiation space rather than only on the hot shapes.
2. **`prune_thin` Indexer queue ([`hy4_indexer.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_indexer.hip.cpp))**:
   - VGPR pressure reduced **`213 -> 70/74`**, and a self-clearing arrival protocol removes **`24` redundant `hipMemsetAsync` submissions per decode step**.
3. **`MlaPrefillFastKernel` register-direct KV staging ([`hy4_mla_fused.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_fused.hip.cpp))**:
   - Extended from the 12 sparse MLA layers to **all 12 MLA + 30 SWA layers**, using a **0-bit-diff head-dimension split** (`grid.y = 8 / 4 / 2`) so the register staging never changes the reduction tree.
4. **Direct FP16 attention epilogue (`T = 2..64`)**:
   - All **42 attention layers** now emit `FP16` directly into `wv_b`, eliminating the FP32→FP16 glue pass in front of the head-sharded output projection.
5. **Fused KV ring store + single `BatchKvTables` upload ([`hy4_layer.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_layer.hip.cpp), [`engine.cpp`](../../src/models/hy4_flash/engine.cpp))**:
   - `hy4_kv_store_ring_f16_multi` collapses the per-layer ring stores and a single `BatchKvTables` upload replaces the per-layer copies, eliminating **`210` small launches and `30+` H2D copies per batch step**.
6. **`hy4_f16_dense_triple` down to `T >= 9`**:
   - The 3-way `wq_a + wkv_a_mqa + indexer_attn_k` fusion now also covers the `9..16` regime (previously `17..64`), removing 3 launches per layer in the medium-batch tree-verify path.

Measured after Step 16: cold prefill **`1,486.9 / 1,476.3 tok/s`** (`16K` / `48K`), warm `6×48K` **`149.6 tok/s`**, `1×4K 256` **`63.8 tok/s`**, `48K code / story` **`48.5 / 28.4 tok/s`**.

---

## 10. Step 17 (`b66-step17-cache`): Compact `64 KiB` L1 RAM Cache & Peer I/O Isolation

1. **`Hy4CacheAdapter` block granularity `1.125 MiB -> 64 KiB` ([`cache_adapter.cpp`](../../src/models/hy4_flash/cache_adapter.cpp))**:
   - A 52K-token checkpoint shrinks **`2.93 GB -> 1.06 GB`**, which makes the L1 pool lendable from `backing = state_pages` (**`15.86 GiB` usable per rank**) and lets `CopyPrivateOut/In` use page-agnostic `hipMemcpyDefault`.
2. **`ComponentTextCache` in-flight coalescing ([`component_text_cache.cpp`](../../src/cli/serve/component_text_cache.cpp))**:
   - In-flight prompt/frontier captures are coalesced, `Persist` deduplicates exactly with a TOCTOU double-check, and persistence yields adaptively (`2000 ms`) so capture never blocks the decode stream.
3. **Rank 1 `TpPeerStore` peer I/O isolation ([`tp_peer_store.cpp`](../../src/cli/serve/tp_peer_store.cpp))**:
   - Lock-free `Unlink`, batched `files.idx` publication, foreground-priority `Load()`, `O(1)` dual-LRU `MakeRoom()`, and `sync_file_range` plus deferred clean-page `MADV_DONTNEED`.
4. **Result**: **`54/54 (100%)` L1 RAM hits** across 3 heavy-churn rounds of `6×48K` (**`152.6–154.6 tok/s`**, **`+70%`** over the churned baseline `90.3`), `ram_restore = 29–40 ms`, and warm `1×48K` TTFT **`98.9–112 ms`**.

---

## 11. Step 18 (`b67-step18-sampled-spec`): 100% Lossless Batched & Sampled/Constrained Speculative Decode

Before Step 18 the engine fell back to a **serial non-speculative** loop whenever `temperature > 0`, penalties, `tools` / `json_schema` + reasoning, `reasoning_budget` (`ForcedToken`), or `logprobs` were active — exactly the configurations that make up real traffic.

1. **Remove the serial fallback ([`runner.cpp`](../../src/models/hy4_flash/runner.cpp), [`engine.cpp`](../../src/models/hy4_flash/engine.cpp))**:
   - `Hy4TextRunner::RunDecodeBatch` and `Hy4Engine::SampleVerifier` now keep speculation enabled in every one of those configurations; concurrent **mixed greedy + sampled** batches share **one multi-row forward pass**.
2. **Exact rejection sampling**:
   - `SampleVerifier` performs exact rejection sampling with a temporary `SamplerState` on Rank 0; a **3-float-per-session authoritative broadcast** lets Rank 1 skip the `394 MB` target output head (**`+2.74 ms/round`**).
3. **Draft topology by concurrency**:
   - Single-stream keeps the `DflyDraftTree` Top-2 branch tree (**`+9.3%`** over a linear chain), multi-stream uses `DflyDraftBatch`.

Same-boot ABBA (`temp = 0.7`, `top_p = 0.95`):

| Sampled workload (`v0.5.0`, same boot ABBA) | Before (serial non-speculative fallback) | `v0.5.0` batched sampled spec | Delta |
|---|---:|---:|---:|
| `1× code` | `20.1 tok/s` | **`36.1 tok/s`** | **`+80%`** |
| `2× sampled` | `20.3 tok/s` | **`56.4 tok/s`** | **`+178%`** |
| `2× mixed` (greedy + sampled) | `26.9 tok/s` | **`57.2 tok/s`** | **`+113%`** |
| `6× sampled` | `20.3 tok/s` | **`109.5 tok/s`** | **`+440%`** (`94.1%` of greedy) |

A 30-trial statistical distribution check confirms the sampler remains unbiased.

---

## 12. Step 19 (`b68-upstream-p0-p2`): Upstream VMM Barrier Stability & P2 API / Schema / DiskStore `O(1)`

1. **P0 — `gfx1151` + Linux 7.0 VMM barrier**:
   - Ported `RemapBarrier` / `DeviceWorkScope` / `FlushTranslations` ([`src/mem/remap_barrier.*`](../../src/mem/remap_barrier.cpp), [`src/core/hip/remap_barrier_device.*`](../../src/core/hip/remap_barrier_device.cpp), [`address_space.*`](../../src/core/hip/address_space.cpp)), fixing the `gfx1151` + Linux 7.0 VMM **`PERMISSION_FAULTS: 0x5`** class of failures, together with the ROCm 7.2.4 `ScratchArena::MapRun` and `PagePool::Run` fixes.
2. **P2 — API / schema / disk `O(1)` hardening**:
   - Fast-lane `/health` and `/ready` (**`p50 = 0.33 ms`** under full load), HTTP/WebSocket hardening, TP2 `tool_choice="none"` rebuild, JSON Schema `$ref` / `anyOf` / `oneOf` memoization, SSE `AppendEscapedJson`, `cache_capture: false`, Anthropic tool delta plus default-model fallback, and Rank 0 `DiskStore` `O(1)` maintenance with `syncfs(2)`.

---

## 13. Step 20 (`b69-p1-perf`): Grammar Forced-Prefix Speculation & Hardware SDMA Concurrent Restore

### 13.1 P1.2 — Grammar Forced-Prefix Speculation

`JsonConstraint::ForcedPrefix` derives the token prefix that a `json_schema` / grammar objectively forces, Viterbi DP tokenization ([`json_constraint_forced.cpp`](../../src/core/json_constraint_forced.cpp), [`sampling.cpp`](../../src/core/sampling.cpp)) packs it into `SamplerState::DraftGrammarTokens`, and [`runner.cpp`](../../src/models/hy4_flash/runner.cpp) injects those drafts on a **zero-DFly2 fast path** with Rank-0 authoritative patching, for both single-stream and `RunDecodeBatch`.

| Same-boot ABBA, strict `json_schema` | Baseline | Forced-prefix speculation | Delta |
|---|---:|---:|---:|
| Greedy | `72.0 tok/s` | **`75.6 tok/s`** | **`+5.0%`** |
| Sampled | `70.2 tok/s` | **`74.5 tok/s`** | **`+6.1%`** |
| `4×` batch | `160.2 tok/s` | **`176.0 tok/s`** | **`+9.9%`** |

### 13.2 P1.3 — Hardware SDMA Restore, TP2 Async Restore & SWA Dead-Row Trimming

Three changes in [`copy_engine.cpp`](../../src/core/hip/copy_engine.cpp), [`tp_executor.cpp`](../../src/cli/serve/tp_executor.cpp) and [`cache_adapter.cpp`](../../src/models/hy4_flash/cache_adapter.cpp):

1. **`restore_beside_decode`**: NVMe→H2D restores are offloaded to the `HsaCopyEngine` **hardware SDMA queues** instead of consuming GPU compute-queue slots.
2. **TP2 async restore**: Rank 1's `kLoadStashed` and `kValidate` move onto the FIFO `LoadWorkerLoop`, so `kDecodeBatch` stays lock-step with Rank 0.
3. **SWA dead-row trimming**: expired SWA / Indexer rows below `valid_rows - ring_rows` are dropped, saving **~`40 MB` per `48K` session** and eliminating ring-slot overwrite races.

| Same-boot ABBA restore stall (max decode stall) | Before | After | Delta |
|---|---:|---:|---:|
| Concurrent `49K` NVMe restore during decode | `371.4 ms` | **`155.0 ms`** | **`-58.3%`** |
| Cold NVMe restore stall | `4,951 ms` | **`168.2 ms`** | **`-96.6%` (`30×`)** |

---

## 14. Steps 21–22 (`b70-step21` / `b71-step21-fix` / `b72-step22-ttft`): Cold Boot, Vision WMMA, Mid-T SP2 & Lock-Free RDMA

### 14.1 Step 21 — `3.35×` Cold Boot, Vision M-RoPE SP2, Sampled Adaptive `Spec-K`, Lock-Free 2 ms-Spin RDMA

1. **`FastUploadPool` ([`engine.cpp`](../../src/models/hy4_flash/engine.cpp))**: transient 8-thread mmap slicing + `2 × 32 MiB` pinned double-buffered async H2D + `MADV_WILLNEED` / `MADV_DONTNEED` (with a symmetric bounds guard in `UploadExpertCols`) cuts dual-host cold boot **`339.6 s -> 101.3 s` (`3.35×`)**.
2. **Vision M-RoPE SP2 + ViT workspace pool ([`engine.cpp`](../../src/models/hy4_flash/engine.cpp), [`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip))**: an RAII `StreamSyncGuard` plus a pooled ViT workspace lift `1024×1024 + 2K` prefill **`+26.2%`** (`831.0 -> 1,048.7 tok/s`) and `2048×2048` **`+11.0%`**.
3. **Sampled Adaptive `Spec-K` ([`runner.cpp`](../../src/models/hy4_flash/runner.cpp))**: a deterministic `ema_accepted_milli_` controller applies only when `uses_random_sampling()` (`K = 6 -> 4 -> 3` with a `1/16` probe; greedy paths untouched), lifting low-acceptance sampled prose **`34.89 -> 36.67 tok/s` (`+4.7–5.1%`, `-44.4%` wasted drafts)**.
4. **Lock-Free RDMA completion + `2 ms` spin ([`verbs.cpp`](../../src/models/qwen38_flash_next/kernels/rocm/verbs.cpp))**: atomic `poisoned_` / `queued_` zero-mutex CQ completion with `job_spin_us_ = 2000` lifts warm `6×48K` (`--think auto`) **`+5.8%`** (`132.4 -> 140.1 tok/s`), cuts the `attn-out` wait **`-48.7%`** and the `latent` peak wait **`-87.7%`**, and leaves **`0.0%` idle CPU / `16.0 W` idle PPT**.
5. **Honest rollback — `dense_f16_small_sk2_32_kernel`**: the 32-row Split-K=2 variant passed the zero-spill ELF audit and `memcmp == 0`, but scored **`-1.06% .. 0%`** in same-boot ABBA, so it was rolled back; all **`24/24` Hy4 LLM `.hip_fatbin` `.text` sections remain unchanged** from the shipped `b71` build.

### 14.2 Step 22 — Vision ViT Full WMMA (`3.20×` / `2.09×`), Mid-T SP2 (`T >= 256`), Async Backing Growth, Exact Per-Rank `MADV_WILLNEED`

#### 14.2.1 Root cause: `hipblasGemmEx` silently falls back to scalar FMA

`rocprofv3` over the multimodal prefill showed that on ROCm 7.2.4 the `hipblasGemmEx(BF16 × BF16 -> F32)` calls inside the SigLIP ViT were executing `Cijk_..._ISA000_..._FMA_MT64x32x8` — a **generic scalar FMA kernel**, not a Matrix Core kernel — costing **`894.9 ms`** at `1024×1024` and **`3,369.4 ms`** at `2048×2048` for the 111 GEMMs alone.

#### 14.2.2 `Bf16GemmWmmaHy4` — hand-written BF16 WMMA GEMM ([`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip))

- `128×128×32` macro tile, `uint4` (128-bit) global loads, an **`80 B` bank-conflict-free LDS stride**, and `wmma_f32_16x16x16_bf16_w32`.
- ELF: **`VGPR = 138, SGPR = 20, LDS = 20480 B, SCR = 0, VSP = 0, SSP = 0`** — `VGPR 138` keeps the kernel in the `129..170` residency band (12 waves/SIMD), and `LDS = 20 KiB` allows **3 WGs/WGP**.
- **111 GEMMs: `894.9 -> 146.9 ms` (`6.09×`)** at `1024×1024`, **`3,369.4 -> 605.8 ms` (`5.56×`)** at `2048×2048`.

#### 14.2.3 `FusedAttentionHy4Wmma` — `64×64` tile, `exp2f`, full unroll

- `64×64` KV tile, **4 waves / 128 threads**, Q hoisted entirely in registers, 16 B-aligned `uint4` union LDS for K/V, base-2 `exp2f` softmax, and a fully unrolled `prob_reg[32]` that removes the last scratch allocation.
- ELF: **`VGPR = 179, SGPR = 22, LDS = 28928 B, SCR = 0, VSP = 0, SSP = 0`** — the unroll closed **`SCR = 80 -> 0`**.
- **27 attention calls: `284.5 -> 184.6 ms` (`1.54×`)** at `1024×1024`, **`4,142.9 -> 2,854.6 ms` (`1.45×`)** at `2048×2048`.

#### 14.2.4 `rocprofv3` ViT GPU kernel breakdown

| `rocprofv3` stage (`1024×1024` / `2048×2048`) | Before, `1024²` | `b72` WMMA, `1024²` | Before, `2048²` | `b72` WMMA, `2048²` | Speedup (`1024²` / `2048²`) |
|---|---:|---:|---:|---:|---|
| `111×` ViT GEMM (`hipblasGemmEx` scalar FMA -> `Bf16GemmWmmaHy4`) | `894.9 ms` | **`146.9 ms`** | `3,369.4 ms` | **`605.8 ms`** | **`6.09×` / `5.56×`** |
| `27×` ViT attention (`FusedAttentionHy4Wmma`) | `284.5 ms` | **`184.6 ms`** | `4,142.9 ms` | **`2,854.6 ms`** | **`1.54×` / `1.45×`** |
| Remaining ViT kernels (norm / rope / patch-embed) | `65.5 ms` | `57.8 ms` | `261.9 ms` | `255.9 ms` | `~1.0–1.1×` |
| **Total ViT GPU kernel time** | **`1,244.9 ms`** | **`389.3 ms`** | **`7,774.2 ms`** | **`3,716.3 ms`** | **`3.20×` / `2.09×`** |

Parity vs the reference SigLIP oracle: `cos = 0.999965–0.999967`, **0 NaNs**. End-to-end multimodal TTFT ABBA with 100% identical outputs:

| `b72` multimodal TTFT (same-boot ABBA) | Before (ViT via `hipblasGemmEx`) | `v0.5.0` WMMA | Delta |
|---|---:|---:|---:|
| `1024×1024` pure image | `2,099.3 ms` | **`1,312.0 ms`** | **`-37.5%` (`1.60×`)** |
| `1024×1024 + 2K text` | `3,358.8 ms` | **`2,581.2 ms`** | **`-23.2%`** |
| `2048×2048` pure image | `10,692.7 ms` | **`6,514.6 ms`** | **`-39.1%` (`-4.18 s`, `1.64×`)** |

#### 14.2.5 Mid-T SP2 (`T >= 256`, 16-row alignment)

`Step22Sp2MinTokens() = 256u` with `sp2_align = 16u` extends sequence-parallel prefill below the old `T >= 1024` (`128`-row aligned) gate, so medium prompts split cleanly across both ranks instead of hitting a non-SP2 TTFT cliff.

| Prompt Tokens (`T`) | `OFF` (`T >= 1024`, `128`-row align) | `v0.5.0` (`T >= 256`, `16`-row align) | Delta (same-boot ABBA) |
|---:|---:|---:|---:|
| `312` | `508.8 ms` | **`431.7 ms`** | **`-15.2%`** |
| `452` | `591.1 ms` | **`483.8 ms`** | **`-18.2%`** |
| `592` | `709.7 ms` | **`629.7 ms`** | **`-11.3%`** |
| `872` | `902.5 ms` | **`755.4 ms`** | **`-16.3%`** |

#### 14.2.6 Async backing growth & exact per-rank `MADV_WILLNEED`

1. **Async backing growth ([`tp_executor.cpp`](../../src/cli/serve/tp_executor.cpp), [`component_text_cache.cpp`](../../src/cli/serve/component_text_cache.cpp))**: Rank 1 calls `prepare_prefill` asynchronously (`kBeginRestore` / `kPrefill` / `ExecuteMixed`) and Rank 0 runs disk `Restore` with `await_capture()` before `kStash` / `Lease::Capture()`, cutting warm `48K` disk-restore TTFT to **`0.513–0.695 s`**.
2. **Exact per-rank `MADV_WILLNEED` ([`engine.cpp`](../../src/models/hy4_flash/engine.cpp))**: the advice now covers strictly `[e * src_expert + ff_begin * src_row, +per_expert)`, skipping the **~`30 GiB`** of peer read amplification that whole-file advice used to trigger. Dual-host cold boot reaches **`94.6–98.3 s`** (`READY` at `102 s`), and the L2 NVMe store recovers **`67.5 GB` / `93,907` entries in `0.239 s`**.

#### 14.2.7 Final `v0.5.0` five-gate summary

| Gate | `v0.5.0` (`b72-step22-ttft`) | Notes |
|---|---|---|
| Deterministic greedy hashes | **`4/4` exact** | `sha256=6f6094b2c58153a6` class, trunk `Q4_K_M` untouched |
| Full-protocol regression | **`49/49 PASS` in `78.0 s`** | text / tool / strict-JSON / Anthropic / multimodal |
| Cold prefill | **`1,447.9 / 1,463.9 tok/s`** | `16K` / `48K` |
| Warm `6×48K` | **`157.0 tok/s`** | `decode_med = 32.7`, `warm_p50 = 0.45 s`, `turn_p50 = 2.8 s`, `itl_p95 = 87 ms` |
| Mixed `4 dec + 16K` & `conc 6` | **`1,283.8 tok/s`** (`13.9 s`) / **`231.1 tok/s`** | mixed prefill-beside-decode and concurrency-6 decode |

---

## 15. Step 23 (`v0.5.1` · `b73-step23-ttft2`): `256×64` ViT WMMA V3 FlashAttention, 16-Thread Direct `::pread` Weight Loader & One Verified Rollback

Step 23 targets the two remaining non-compute overheads of the `v0.5.0` build: the ViT attention kernel still round-tripped every score tile through LDS (`p_lds.f32` + a 2-lane-per-row `stats` reduction), and the cold-boot weight loader still paid `mmap` page-fault, readahead-compaction and `MADV_DONTNEED` TLB-shootdown costs. Track 2 (extending the mid-`T` MoE small tiles upward) was measured, **rejected on evidence**, and cleanly reverted — it is documented in §15.3 as a first-class engineering result rather than hidden.

### 15.1 Track 1 — `FusedAttentionHy4WmmaV3` (`256×64`, zero `p_lds.f32`, zero `stats` LDS, 2 barriers per K-tile)

[`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip) now ships the V3 ViT attention kernel (`FusedAttentionHy4WmmaV3`, `kV3Queries = 256`, `kV3Threads = 512`):

1. **`256×64` tile, 16 waves per workgroup (`512` threads)**: every workgroup covers `256` query rows against a `kKeys = 64` KV tile, so the **two per-tile `__syncthreads()`** (down from **`5`** in the `64×64` V2 kernel) are amortised over 4× more query rows.
2. **QK scores never leave VGPRs**: V2 spilled each score tile into a `16 KiB` `p_lds.f32` slab and needed a `stats` LDS buffer for the softmax moments; V3 keeps the scores in registers and performs **one width-16 row-max butterfly (4 `__shfl_xor` shuffles) per K-tile**, and the per-lane partial denominators are reduced **once**, in the epilogue.
3. **`Exp2Fast` + round-to-nearest-even `PackBf16Pair` transpose into a wave-private `sP`**: probabilities are packed by `Exp2Fast` (`v_exp_f32` inline asm) and `PackBf16Pair` (RN-even BF16 packing) into a wave-private `sP[16][16][24]` tile of **`12,288 B`**, so `P×V` reads its operand straight out of LDS after a `__builtin_amdgcn_wave_barrier()` — **no extra `__syncthreads()` in the P×V step at all**.
4. **`gfx1151` ELF audit (0 spill)**: `FusedAttentionHy4WmmaV3` = **`VGPR = 242, SGPR = 23, LDS = 35,072 B, SCR = 0, VSP = 0, SSP = 0`**; the `64×64` V2 kernel stays at `179 / 28,928 / 0 / 0 / 0`, `Bf16GemmWmmaHy4` at `138 / 20,480 / 0 / 0 / 0`, the scalar FMA fallback at `154 / 27,392 / 0 / 0 / 0`, and all **`24/24`** Hy4 LLM `.hip.cpp` device objects remain byte-identical.

`rocprofv3` kernel benchmarks (same boot, ABBA):

| ViT attention (`27×` calls) | `1024×1024` | TFLOPS | `2048×2048` | TFLOPS | Speedup vs V2 / scalar |
|---|---:|---:|---:|---:|---|
| `FusedAttentionHy4WmmaV3` (`256×64`) | **`114.1–116.7 ms`** | **`18.1`** | **`1,756.7–1,759.3 ms`** | **`19.0`** | — |
| `FusedAttentionHy4Wmma` V2 (`64×64`) | `185.2–187.8 ms` | `11.2` | `2,806.5 ms` | `11.7` | **`1.61×` / `1.60×`** (`-1.05 s` at `2048²`) |
| Scalar FMA fallback (pre-`b72`) | `267.6–268.1 ms` | `7.7` | `4,117.9 ms` | `8.1` | **`2.31×` / `2.34×`** |

Parity against the reference SigLIP oracle: `cos = 0.9999697, rel_l2 = 7.88e-3, 0 NaN` (`1024×1024`) and `cos = 0.9999676, rel_l2 = 8.11e-3, 0 NaN` (`2048×2048`); the `992×992` partial tail is also clean (`cos = 0.9999625, 0 NaN`).

Because attention was `76.8%` of the `2048²` ViT kernel budget, total ViT GPU kernel time drops **`7,774.2 ms` (`b71`) -> `3,716.3 ms` (`b72`) -> `2,522 ms` (`b73`, `3.08×` vs `b71`)**, and the attention share falls `76.8% -> 69.6%`.

End-to-end multimodal TTFT (same-boot ABBA, 100% identical outputs):

| `v0.5.1` multimodal TTFT | `OFF` (no ViT WMMA) | `v0.5.0` (V2) | `v0.5.1` (V3) | Delta |
|---|---:|---:|---:|---|
| `1024×1024` pure image (`1,085` tok) | `2,214.6 ms` | `1,376.9 ms` | **`1,323.8 ms`** | **`-3.9%` (`-53 ms`)** vs V2, **`-40.2%` (`1.67×`)** vs `OFF` |
| `1024×1024 + 2K` text (warm ABBA) | — | `3,687.8 ms` | **`3,578.1 ms`** | **`-3.0%` (`-109.7 ms`)** vs V2 |
| `2048×2048` pure image (`4,189` tok) | `10,835.2 ms` | `6,637.1 ms` | **`5,604.4 ms`** | **`-15.6%` (`-1,033 ms`)** vs V2, **`-48.3%` (`-5,231 ms`, `1.93×`)** vs `OFF` |

Escape hatches: `HY4_NO_STEP23` (all of Step 23) and `HY4_NO_STEP23_VITV3` (V3 -> V2 only), plus the equivalent `/tmp/hy4-no-step23` and `/tmp/hy4-no-step23-vitv3` sentinel files.

### 15.2 Track 3 — `FastUploadPool` 16-Thread Direct `::pread()` + `POSIX_FADV_DONTNEED`

`v0.5.0` still streamed the trunk GGUF through `mmap` slices (`MADV_WILLNEED` / `MADV_DONTNEED`), which cost `mmap_lock` contention, unavoidable `128 KiB` kernel readahead and TLB shootdowns. Step 23 ([`engine.cpp`](../../src/models/hy4_flash/engine.cpp)) replaces that with a direct-read pool:

1. **Span resolution via `GgufReader::GetMappedRegions()`**: each weight tensor resolves to a `GgufMappedRegion` (which carries a `file_descriptor`) by binary search, so no file is ever mapped.
2. **15 workers / 16 threads**: the pool runs `15` reader workers (`16` threads including the submitter), staging through the existing `pinned[slot]` double buffers, which **preserves the SVM invariant 100%**; any short read falls back to a plain `std::memcpy` from the mapped span, so correctness never depends on the `::pread()` path.
3. **Striped read granularity**: `1 MiB` stripes in `UploadMapped`, per-expert `::pread()` in `UploadExpertRows`, and ~`2 MiB` batched contiguous source-row `::pread()` plus an L2-cache slice in `UploadExpertCols` (the split keeps `Q6_K` `down_exps` and `Q4_K` expert rows coalesced without re-reading scale blocks).
4. **Post-upload eviction**: `posix_fadvise(POSIX_FADV_DONTNEED)` drops the just-uploaded range from page cache, avoiding both `mmap_lock` and the `MADV_DONTNEED` TLB-shootdown storm.

Three consecutive dual-host cold boots:

| Dual-host cold boot (3 runs) | `b69` (`v0.4.0` class) | `b72` (`v0.5.0`) | `b73` (`v0.5.1`) |
|---|---:|---:|---:|
| `load_completed` | `339.6 s` | `94.6–98.3 s` | **`59.3–61.7 s`** (`59.26 / 61.52 / 61.74 s`) |
| `READY` | — | `102 s` | **`63–65 s`** |
| Delta | — | `3.35×` | **`-37% .. -40%`** vs `v0.5.0`, **`5.5×–5.7×`** vs `v0.4.0` |

Per-rank upload and recovery detail:

1. **Rank 0 upload**: **`15.78–16.33 s`** (peak **`3,052 MiB/s`**).
2. **Rank 1 upload**: **`51.63–54.25 s`** at a peak of **`933 MiB/s`** as seen by the submitter, i.e. **`+56% .. +64%`** effective (`~1.8–1.9 GB/s` raw NVMe) once the `16`-thread interleaving is accounted for.
3. **L2 NVMe cache recovery**: **`0.285 s`** for **`67.62 GB`** / **`92,943`** entries with `discarded = 0`.

Escape hatches: `HY4_NO_STEP23` and `HY4_NO_STEP23_PREAD` (`/tmp/hy4-no-step23-pread`).

### 15.3 Track 2 — Verified Negative Result: Mid-`T` (`T = 65..512`) Small-Tile MoE Was Rolled Back

The hypothesis was that the decode-oriented `hy4_f16_routed_coalesced_16/32` tiles could be extended upward to cover `T = 65..255` (non-SP2) and `T <= 512` (SP2), shrinking the `128`/`160`-slot padding waste in the medium-batch range.

It does not work on this APU. Same-boot ABBA measured a regression of **`+2.1% .. +12.3%`** across that whole window, for a physical reason rather than a coding one: `T = 72..504` MoE is **LPDDR5X expert-weight bandwidth bound**, not occupancy bound. Splitting hot experts across multiple small tiles makes each of them re-read its expert weights, whereas the `128`/`160`-slot tiles read every active expert **strictly once** and swallow the padding cost in a single pass.

The experiment was cleanly reverted: no `hy4_f16_mm.hip.cpp` template or dispatch threshold from Step 23 survived, and all `24/24` Hy4 LLM `.hip.cpp` device objects keep their `b72` `.text` sections. The reusable lesson is recorded in the operator guide: **below `T = 512`, tile width trades against expert-weight re-reads, and re-reads always lose.**

### 15.4 Final `v0.5.1` five-gate summary

| Gate | `v0.5.1` (`b73-step23-ttft2`) | Notes |
|---|---|---|
| Full-protocol regression | **`49/49 PASS` in `70.6 s`** | **`-9.5%`** vs `v0.5.0`'s `78.0 s`, **`2.14×`** vs `b48`'s `150.9 s` |
| Deterministic greedy hashes | **`4/4` exact** | `6f6094b2c58153a6`, `bde5b43a5e7985b2`, `b5b55958bb9d84e9`, `f666668cbdeaa821`; trunk `Q4_K_M` untouched |
| Cold prefill | **`1,462.9 / 1,526.0 tok/s`** | `16K` / `48K` (`prefill_tps = 1,539.9`, all-time high) |
| Mixed `4 dec + 16K` | **`1,230.1 tok/s`** (`14.5 s`, `mixed_passes = 7`) | single-pass prefill-beside-decode + `512`-row XDNA2 split |
| Decode (greedy) | **`63.1 tok/s`** (`1×4K`; `48K code 48.0`, `48K story 28.6`) · **`153.4 tok/s`** (`6×48K`, `31.4`/stream, `turn_p50 2.9 s`, `turn_p95 3.1 s`, `itl_p95 89 ms`, `warm_p50 0.46 s`) · **`228.4 tok/s`** (`6×0`, `38.1`/stream) | concurrent agent traffic |
| Idle power | **`14.08 W` / `14.09 W`** | both hosts, zero GPU page faults |

---

## 16. Step 24 (`v0.5.2` · `b74-step24-ux-vmm-vit`): Pinned RDMA Chassis, Upstream VMM/Multi-Turn Cache UX, 256 MiB ViT Embedding LRU, 16,384-Patch Pool & Lockstep Multi-Image TP2 Data-Parallel ViT

Step 24 adds no new GEMM or WMMA work. It is a memory-lifecycle and user-experience step in four tracks: pin the fixed RDMA chassis so Linux 7.0 memory compaction can never tear a registration down, port three upstream VMM / multi-turn cache fixes so the RAM cache stops evicting page cache that is still in use, make the second image of a multimodal request free (256 MiB embedding LRU) and then make it *cheap* (lockstep TP2 data-parallel ViT), and remove the last per-image and per-chunk host allocator traffic from the ViT workspace and the cold-boot reader. Two further ideas were measured, found slower, and are documented in §16.4 as first-class negative results.

### 16.1 Track A (P0) — Pre-Faulted, `MADV_DONTFORK`-ed, `mlock`-ed Fixed RDMA Windows

[`verbs.cpp`](../../src/models/qwen38_flash_next/kernels/rocm/verbs.cpp) previously reserved the `288 MiB` fixed send/recv windows (`0x6000_0000_0000..0x6000_1200_0000`, `3 × 48 MiB` per buffer) with a bare `mmap(MAP_FIXED_NOREPLACE)` and registered them immediately with `hipHostRegister(..., hipHostRegisterMapped)`:

1. **The failure mode**: KFD registers the buffer as userptr at the `mmap`'s own size. A page that is still unmapped when `ibv_reg_mr` pins the region faults in *later*, through an MMU-notifier invalidation of the whole region, which tears the memory registration down in the middle of an exchange. Under a `156.8 GiB` weight load on a `128 GB` host, Linux 7.0 fires recursive compaction often enough to hit this window.
2. **`MapFixedBuffer()` now does four things in order** before registering:
   - `std::memset(mapped, 0, bytes)` populates every physical page up front, so no page can fault in after registration;
   - `madvise(MADV_DONTFORK)` marks the region process-private — a `fork` would otherwise copy the PTEs and leave both processes sharing pages the NIC DMA-writes;
   - best-effort `mlock()` pins the buffer against 2 MiB compaction migrating or evicting it while the NIC holds its addresses (a tight `RLIMIT_MEMLOCK` only prints a warning; startup must not fail, and the pre-fault already removed the common invalidation);
   - only then `hipHostRegister(Mapped)`.
   **`UnmapFixedBuffer()`** mirrors it: `hipHostUnregister` -> `munlock` -> `munmap`.
3. **Live verification** (`/proc/<pid>/smaps`, both ranks): **`Locked: 147456 kB × 2`** — the full `288 MiB` (`144 MiB` send + `144 MiB` recv) stays resident with **`VmFlags: lo dc`** (`lo` = locked, `dc` = do not fork), and both ranks recorded **0 GPU page faults** across `1.76 s` / `0.89 s` memory-compaction spikes.

### 16.2 Track B — Upstream VMM Reclaim Brake, Reserve-Coherent Floor & Multi-Turn Retention UX (`#1363`, `#1894`, `#1938`)

1. **`#1363` — refault-aware reclaim brake ([`ledger.*`](../../src/mem/ledger.cpp), [`state_page_pool.*`](../../src/core/hip/state_page_pool.cpp))**:
   - The ledger now reads `/proc/vmstat`'s `workingset_refault_file` (**`HostRefaultedFileBytes()`**, pages × page size, cumulative since boot) and the page pool watches it while pages made by reclaim are still returnable.
   - Once refaulted bytes reach a quarter of the bytes reclaimed in the window (`32 MiB` floor, `512 MiB` cap), the pool **stops reclaiming for `60 s`** and **returns its surplus pages above `kHighPages`** — reclaim that evicts page cache still in use is worse than not reclaiming at all, while cache nobody reads again stays evicted.
   - Checks run every `250 ms` for at most `600 s` after the first reclaimed page, so the brake costs a `/proc/vmstat` read every quarter second only while the pool is actually growing by reclaim.
   - Warm-up pages past `kHighPages` are now created only while the host keeps **`2× HostFreeFloorBytes()`** free: a `100+ GiB` model on a `128 GiB` host leaves too little for the `8 GiB` (`~200 ms`) warm working set to be worth a compaction stall.
2. **`#1894` — mutex-guarded `HostReserve` and underflow-safe host reserve checks ([`ledger.hpp`](../../src/mem/ledger.hpp), [`component_cache_resources.cpp`](../../src/core/hip/component_cache_resources.cpp))**:
   - The configured reserve moved from a lock-free `std::atomic<uint64_t>` sentinel (`UINT64_MAX` = "unset") to a `mutex`-guarded `std::optional<std::uint64_t>`, so a reader sees presence and all 64 value bits of the startup reconfiguration coherently instead of racing a partially published sentinel.
   - `HostFreeFloorBytes()` adds the background floor and the reserve **saturating** at `UINT64_MAX`, and every comparison was rewritten as `free >= floor && free - floor >= bytes` (`CanCreatePagesWithoutReclaim`, `PagePool`, the HIP component cache admit predicate) instead of `free >= floor + bytes` — an unsigned overflow in the old form could admit a page that the host could not actually hold.
3. **`#1938` — multi-turn retention UX ([`retention.*`](../../src/cache/retention.cpp))**:
   - Two new record bits replace the single `reused_at` optional: **`turn_reused`** (admitted by a turn that reused a cached prefix) and **`frontier_used`** (a restore actually reached the frontier — a RAM `Touch` or a disk restore whose `reused_tokens` covers the whole prompt). A retry copy therefore keeps its front-of-line priority only when a restore *really* resumed from it; an unrestored copy still yields to its stable boundary, which the conversation's next turn resumes from.
   - `PressureOrder()` widened from a **5-tuple to a 6-tuple** `std::array<std::uint64_t, 6>` (`{priority, durable, order, recency, shared/covered class, depth}`). The new `order` slot is a doubled recency that lets a deep conversation continued from cache hold at least the recency of the newest *graced* short checkpoint and outlive it on ties, so a resumed deep multi-turn conversation and a recently restored retry copy are evicted **after** newly admitted short checkpoints under RAM pressure — which is exactly the traffic shape of a coding agent resuming a long history.
   - A cheap checkpoint's grace now ages by **admitted bytes**, not by uses: it keeps its recency until `ram_bytes / 16` has been admitted since its conversation's last use, which stops a burst of unrelated short requests from evicting a just-captured short conversation before its follow-up arrives.
   - `sizeof(RetentionPolicy)` is **`11,392 B`** both before and after (`turn` shrank `61 -> 59` bits to make room for the two new flag bits), so the record table's footprint and every existing L2 checkpoint stay valid.

### 16.3 Track C — Vision Experience: 256 MiB Embedding LRU & Lockstep Multi-Image TP2 Data-Parallel ViT

#### 16.3.1 Cross-request 256 MiB SHA-256 embedding LRU ([`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip))

- The encoder now memoizes the whole ViT output in a **`256 MiB` device-byte LRU** (`kEmbedCacheMaxBytes`), **decoupled from the KV prefix cache**: an agent that re-sends the same screenshot, or a request whose prompt was already evicted from the KV cache, still hits it.
- **Correctness of the key**: the key is a `crypto::Sha256Hasher` over the resized pixel buffer + `(width, height, pixel bytes)` + the adapter `output_width` + **every ViT dispatch toggle** (`use_wmma_gemm`, `use_wmma_pv`, `use_wmma_v3`, `use_wmma_v35`). The cache is only a memo of a pure function, so an A/B toggle flip can never return an embedding produced by the other code path. `RefreshKernelToggles()` snapshots the toggles in the constructor and at the top of every `Encode()`/`CacheEmbedding()` call.
- A hit costs **`1.3–5.2 ms`** of lookup and **0 GPU launches** (versus `27` attention + `111` GEMM dispatches). Caching is skipped whenever an observer asks for the per-stage trace, which must see every kernel run; an embedding larger than the whole budget is never cached (it would evict everything and then itself).

Same-boot ABBA, `cache_prompt=false`, **KV cache MISS** (so the numbers isolate the ViT, not the prefix cache):

| Vision prefill, KV cache MISS (same-boot ABBA) | `OFF` (no embedding LRU) | `v0.5.2` 256 MiB LRU | Delta |
|---|---:|---:|---|
| `1024×1024` (`1,085` tok) | `1,260.3 ms` | **`962.2 ms`** | **`-298.1 ms` / `-23.7%`** |
| `2048×2048` (`4,189` tok) | `5,395.7 ms` | **`2,907.0 ms`** | **`-2,488.6 ms` / `-46.1%` / `1.86×`** |

`exact_match=True` on every ABBA pair — the LRU changes scheduling, never numerics.

#### 16.3.2 Lockstep multi-image TP2 data-parallel ViT (`EncodeImagesDataParallel`, [`engine.cpp`](../../src/models/hy4_flash/engine.cpp))

Before Step 24 both ranks ran the whole ViT on *every* image, so an `N`-image prompt paid `N` encodes per rank. Now, within each prompt chunk, rank 0 encodes the **even** image of a pair and rank 1 the **odd** one, and each rank's own embedding crosses the RDMA window in chunks (`comm_->ExchangePartial`, `<= 24 MiB` per chunk, clipped to `MaxPartialBytes()`), halving the ViT cost of a two-image request.

1. **Nothing can deadlock**: the pair list is derived only from the prompt layout and the session's encode state, both identical on the two ranks, both ranks carry the **larger** of the pair's two embeddings so the chunk count and every chunk's byte count match exactly, and every pair **always** runs its full chunked exchange — a rank that already held the peer image in its LRU still sends and receives it, because skipping a collective is how a lockstep pair spins into a timeout.
2. **Asymmetric sizes are zero-padded, not special-cased**: when this rank's image is the smaller of the pair, a single `chunk_bytes` pad buffer is zeroed once with `hipMemsetAsync` and reused for the tail chunks; the padded bytes are read by neither rank. A chunk wholly inside this rank's embedding is handed over as a live GPU pointer with **no copy at all**.
3. **Cross-chunk and retry-safe**: `InjectImageEmbeddings` first runs a cheap `needs_encode` scan (images ending at or before `start_pos` are never re-injected, exactly as the serial loop could not reach them), and every payload is validated before the first exchange so a missing image fails both ranks locally instead of stranding one at an exchange.
4. **Both ranks keep both images**: after the exchange each rank inserts the peer embedding into its own LRU (`CacheEmbedding` over `AllocateEmbedding()`-provisioned writable device storage), so a later chunk of the same prompt — or a re-encode of the same pixels — hits on either rank.

Cold same-boot ABBA, **LRU OFF** (so the number is pure data-parallel ViT):

| Multi-image vision prefill (LRU OFF, same-boot ABBA) | `OFF` (both ranks encode every image) | `v0.5.2` lockstep TP2 DP | Delta |
|---|---:|---:|---|
| `2×1024²` | `2,217.7 ms` | **`1,894.5 ms`** | **`-323.2 ms` / `-14.6%`** |
| Asymmetric `1024² + 512²` | `1,437.4 ms` | **`1,391.3 ms`** | **`-46.1 ms` / `-3.2%`** |
| `2×2048²` (`8,320` tok across `2` chunks) | `10,767.3 ms` | **`8,240.4 ms`** | **`-2,526.9 ms` / `-23.5%`** |

All three pairs are `exact_match=True`. The gain scales with the *number* of large images, not with the size of one — one image and one very small image are `-3.2%` because the exchange tail is then a real fraction of the pair.

#### 16.3.3 `16,384`-patch workspace pool & per-worker `FastUploadPool` scratch

1. **`kWorkspacePoolMaxPatches`: `8192 -> 16384`** ([`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip)): the pooled ViT workspace from Step 21 topped out at `8,192` patches, so a `2048×2048` image (`16,384` patches) missed the pool and paid six `hipMalloc` + one `hipHostMalloc` + a **fully synchronous H2D upload** + six `hipFree` per call. Raising the cap covers `2048×2048`; `CachedBuffer::Ensure()` still grows lazily, so a `1024×1024` image never touches the larger buffers and the extra ceiling costs nothing until a `2048²` image actually arrives.
2. **`FastUploadPool` per-worker `worker_scratch`** ([`engine.cpp`](../../src/models/hy4_flash/engine.cpp)): `UploadExpertCols` allocated a fresh `~2 MiB` `std::vector` per `~32 MiB` chunk, i.e. **~`7,200` `mmap`/`munmap` pairs and ~`3.6M` minor faults** per `LoadWeights()`. `ParallelForIndexed` now hands each participant (worker `wi`, or `workers.size()` for the calling thread) a stable slot and reuses that thread's buffer, growing it only when a chunk needs more.

**Escape hatches**: `HY4_NO_STEP24` (the whole step), `HY4_NO_STEP24_VITPOOL` (back to the `8,192`-patch pool), `HY4_NO_STEP24_VITCACHE` (no embedding LRU), `HY4_NO_STEP24_IMGDP` (serial multi-image encode), plus the `/tmp/hy4-no-step24`, `/tmp/hy4-no-step24-vitpool`, `/tmp/hy4-no-step24-vitcache` and `/tmp/hy4-no-step24-imgdp` sentinel files.

### 16.4 Two Verified Negative Results

1. **ViT attention V3.5 (`2×` wave-private `sP` double-buffer) — measured `6–9%` slower, rejected**: the double-buffered variant (`LDS = 47,616 B`, `VGPR = 208`, `SCR = 0`, bit-identical output) overlaps the `P×V` read of tile *n* with the `Exp2Fast`/`PackBf16Pair` write of tile *n+1*, on the theory that the remaining `P×V` serialisation was the last cost in the V3 kernel. Same-boot ABBA disagrees: **`121.3–124.0 ms`** against V3's **`113.9–115.5 ms`** at `1024×1024` (**`-6% .. -9%`** for V3.5). The barrier that the double buffer removes was already hidden behind V3's wave-private single `sP` write, so the extra **`12,544 B`** of LDS per tile (`47,616 - 35,072`) bought no latency; V3 therefore stays the only WMMA attention path and its `.text` stays byte-identical. The reserved dispatch flag (`use_wmma_v35`) remains in the embedding-cache key so re-enabling the experiment can never reuse an embedding built by a different kernel.
2. **`POSIX_FADV_RANDOM` during direct `::pread()` cold boot — `+9 s` slower, rejected**: marking the GGUF random-access before the `::pread()` stream looks like the obvious companion to Step 23's loader, since the reader is random-access by nature. It is not: the advice **disables the kernel's async readahead overlap**, which `UploadExpertCols`' `~2 MiB` batched contiguous reads had been living on. Dual-host cold boot went **`70.1 s`** against **`60.7 s`** without it, so only `POSIX_FADV_DONTNEED` (post-upload eviction) is kept.

### 16.5 Final `v0.5.2` five-gate summary

| Gate | `v0.5.2` (`b74-step24-ux-vmm-vit`) | Notes |
|---|---|---|
| Dual-host cold boot | **`60.73 s`** (`READY` at `65 s`) | Rank 0 `15.87 s` / **`3,035 MiB/s`**, Rank 1 `53.07 s` / `907 MiB/s`; L2 recovery **`0.272 s`** for `67.52 GB` / `93,903` entries, `discarded = 0` |
| Full-protocol regression | **`49/49 PASS` in `75.9 s`** | `essay decode 40.81 tok/s`; `v0.5.1` was `70.6 s`, so the added vision paths cost `+5.3 s` of coverage |
| Deterministic greedy hashes | **`4/4` exact** | trunk `Q4_K_M` untouched, `sha256=6f6094b2c58153a6` class |
| Cold prefill | **`1,436.9 / 1,481.1 tok/s`** | `16K` / `48K` (peak `1,526.0` in `v0.5.1`) |
| Decode (greedy) | **`63.2 tok/s`** (`1×4K 256`) · **`48K code 49.1`** / **`48K story 28.8`** (both all-time high) | single-stream tree speculation |
| Concurrency & mixed | warm `6×48K` **`153.4 tok/s`** (`32.1`/stream, `turn_p50 = 2.9 s`, `itl_p95 = 85 ms`) · `6×0 code` **`232.1 tok/s`** (`38.7`/stream) · `mixed-bench` **`1,249.2 tok/s`** (`14.3 s`) | concurrent agent traffic |
| Idle power | **`13.02 W` / `14.09 W`** | both hosts, 0 GPU page faults |

---

## 17. Step 25 (`v0.5.3` · `b75-step25-ttft-tpvit`): First-Token Preview, `4.00 GiB` Idle Boot Reserve, Split-Rank High-Res ViT & Two More Verified Rejections

Step 25 is a **latency** step rather than a throughput step. It removes the last synchronous stall in front of token #1 of a disk-restored prompt (Track 1A), moves backing growth that used to race live GPU prefill into an idle boot window (Track 1B), and splits the 27 ViT layers of a **single** high-resolution image across both ranks — the one shape Step 24's data-parallel path could not help, because there is only one image to distribute (Track 3). Track 4 aligns the upstream retention tests. Two further ideas were measured, found slower, and are documented in §17.5 as first-class negative results.

### 17.1 Track 1A — `Hy4TextRunner::PreviewFirstToken()`: token #1 from host logits, ahead of the L1 capture

[`runner.cpp`](../../src/models/hy4_flash/runner.cpp) now implements `PreviewFirstToken()` on the text runner, and the serve loop calls it before it pays for the synchronous L1 prompt-snapshot `Capture()`. Previously a `48K` disk restore spent its first seconds re-loading a snapshot that the very next decode step would have made redundant, while the client waited for a first token that was already computable.

1. **Preview from per-session host logits, locally on Rank 0, with zero RDMA.** The prompt logits are already on the host after prefill, so the preview is a pure host-side `SelectNext` on a copy of the sampler. Rank 1 of a TP2 pair never previews: the mirrored runner forwards Rank 0's preview locally, so no collective is created, no `SyncBatchSpec` frame is added, and the peer's decode cadence is untouched.
2. **Bit-exact by construction.** `PreviewFirstToken()` returns `std::nullopt` whenever `hy4.pending() >= 0`, i.e. for exactly the states where `DecodeStepPlanned` / `RunDecodeBatch` would emit an inherited pending token instead of sampling. For the remaining states it runs the **same** `SelectNext` call on a copy of the sampler that decode would run — so `CheckPreviewResult` sees a match on every request and the greedy hash is unchanged.
3. **Escape hatches**: `HY4_NO_STEP25_PREVIEW` + `/tmp/hy4-no-step25-preview`, and the step master switch `HY4_NO_STEP25` + `/tmp/hy4-no-step25`.

`50K` NVMe disk-hit TTFT (same-boot ABBA):

| 50K disk-hit TTFT (same-boot ABBA) | `v0.5.2` (blocking `Capture()`) | `v0.5.3` preview | Delta |
|---|---:|---:|---|
| `48K code` (`50,137` tok) | `3,605.2 ms` | **`329.8 ms`** | **`10.9×`** (`cache_restore_ms = 317.7 ms`, `ttft - queue = 0.0 ms`) |
| `48K story` (`50,125` tok) | `5,209.3 ms` | **`222.1 ms`** | **`23.5×`** (`cache_restore_ms = 208.7 ms`, `ttft - queue = 0.1 ms`) |
| `6×52K` Pass 1 disk-hit leader (`52,830` tok) | `8,746.5 ms` (`duration = 15.34 s`) | **`430.5 ms`** (`duration = 5.47 s`) | **`20.3×`** TTFT / **`2.8×`** wall |

The `ttft - queue` column is the decisive one: it is **`0.0–0.1 ms`**, so after the restore the request is no longer waiting on the engine at all — the whole remaining `329.8 / 222.1 ms` is NVMe read plus page-cache traffic, which is what a warm restore should cost.

Warm and concurrent TTFT move for the same reason (no synchronous capture between the restore and the first token):

| Warm & concurrent TTFT (same-boot ABBA) | `OFF` | `v0.5.3` | Delta |
|---|---:|---:|---|
| `48K code` RAM hit (same boot) | `124 ms` | **`70 ms`** | **`-43.5%`** (same exact hash `b5b55958bb9d84e9`) |
| Cold `8K` prefill `ttft - prefill` | `74.1 ms` | **`42.7 ms`** | **`-42.4%`** |
| `6×48K` full-warm `warm_p50 / warm_p95` | `0.48 / 0.48 s` | **`0.38 / 0.39 s`** | **`-20.8%`** |
| `conc 6 256 0 code` `ttft_max` | `0.16 s` | **`0.05 s`** | **`3.2×`** |

### 17.2 Track 1B — `4.00 GiB` Boot-Time Backing Pre-Commit Instead of Runtime Growth

[`component_cache_resources.cpp`](../../src/core/hip/component_cache_resources.cpp) sized its pre-`StartServing()` reserve from `disk_step != 0`. A serving run always reports a non-zero `disk_step` — even when the L1 RAM cache is on via `--cache-ram-bytes 16G` — so a `16 GiB` RAM budget was pre-committed as if it were a `512 MiB` disk-staging buffer, and the rest of the backing then had to be grown **at runtime, beside live prefill**.

1. **The fix**: when the budget is a real RAM budget (`budget > max(2 GiB, disk_step * 4)`), both ranks now pre-commit **`min(4 GiB, budget / 2)` = `4.00 GiB`** before `StartServing()`, which costs **`743 ms` / `730 ms`** on clean RAM. That is an idle window: no decode stream, no prefill kernels, and the KFD page tables are unfragmented, so `hipMemCreate/Map/SetAccess` runs at its best rate.
2. **A genuine disk-only staging buffer keeps `512 MiB`**, so the change cannot inflate the footprint of a RAM-cache-off configuration.
3. **Escape hatches**: `HY4_NO_STEP25_BOOTRES` + `/tmp/hy4-no-step25-bootres`, plus the step master switch `HY4_NO_STEP25` + `/tmp/hy4-no-step25`.
4. **What deliberately no longer happens**: the runtime `GrowAhead(2 GiB)` beside live Hy4 prefill. Doing it concurrently is measurably catastrophic on this APU — see negative result #11 in §17.5. Boot-time pre-commit is the only place this memory is prepared.

### 17.3 Track 3 — Single High-Res Image TP2 Parallel ViT (`patches >= 8192`)

Step 24's `EncodeImagesDataParallel` halves the cost of **many** images, but a **single** `1536²` / `2048²` / `3072²` image still ran all 27 ViT layers on one rank while the other idled at the exchange. Track 3 ([`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip), [`vision_encoder.hpp`](../../src/models/hy4_flash/vision_encoder.hpp), [`engine.cpp`](../../src/models/hy4_flash/engine.cpp)) splits **each layer** instead: `EncodeTp2()` runs 8 attention heads and `2160` (Rank 0) / `2144` (Rank 1) FFN rows per rank and reunites both halves with one AllReduce per sub-layer. Images below `Step25TpVitMinPatches() = 8192` patches (i.e. `< 1536²`) stay single-GPU and pay **zero** RDMA; multi-image requests keep Step 24's data parallelism.

1. **Attention: `FusedAttentionHy4WmmaV3<kOutStride>`, `8` heads/rank.** `kHalfHeads = 8` and `kHalfHidden = 576` (both `% 16 == 0`, so head sharding never breaks a WMMA tile). The only structural change to the Step 23 kernel is that the output stride became a **template parameter**, so the full-width and half-width instantiations are compiled separately rather than sharing a runtime stride: `<1152>` and `<576>` both audit at **`VGPR = 242, SGPR = 23, LDS = 35,072 B, SCR = 0, VSP = 0, SSP = 0`** — identical to the `256×64` V3 shape, so the split costs no occupancy and no spill.
2. **FFN: `2160 + 2144 = 4304`, both `% 16 == 0`.** An even `2152 / 2152` split would have broken the 16-row WMMA alignment of `Bf16GemmWmmaHy4` and dropped part of the layer onto a scalar tail; splitting `2160` on Rank 0 and `2144` on Rank 1 keeps **100% of the FFN work on Matrix Cores** at **`VGPR = 138, LDS = 20,480 B, SCR = 0`**, byte-for-byte the Step 22 resource profile.
3. **Zero-LDS split/merge helpers.** `QkvSplitHalfHy4` (`VGPR = 14`), `PackF32ToBf16Hy4` (`VGPR = 5`) and `AddBf16PairBiasResidualHy4` (`VGPR = 12`) do their work in registers and a single global pass, all with `SCR = 0, VSP = 0, SSP = 0`. Because they allocate **no LDS**, adding them to the pipeline cannot evict a resident WMMA workgroup — the helper is free in the only currency that matters here.
4. **Chunked BF16 AllReduce + fused BiasResidual on the default stream (`nullptr`).** The exchange is issued on the `Communicator`'s default stream, which is what its single-stream invariant requires (a private stream would have to be flushed and re-synchronised on every sub-layer, and the invariant check fires on any hint of a second stream). Reducing **BF16** rather than FP32 halves the RDMA bytes and is still lossless in this direction: `float(local_bf16) + float(peer_bf16)` uses the full FP32 exponent range, so there is zero overflow, and IEEE-754 addition is commutative, so `hidden` ends up **bit-identical on both ranks** regardless of arrival order. The fused BiasResidual epilogue then applies the bias and residual once, on the reduced sum, instead of twice on two halves.
5. **`SyncTpVitDecision`: an 8-byte AllReduce for LRU lockstep.** `InjectImageEmbeddings` now runs one 8-byte AllReduce decision before touching the embedding LRU, so both ranks agree on hit/miss **before** anyone enters a collective. That does two things at once: a lockstep LRU hit (`LookupEmbedding(..., tp2 = true)`) skips the entire TP2 encode on *both* ranks, and an asymmetric toggle (`HY4_NO_STEP25_TPVIT` set on only one rank, a configuration that is otherwise a guaranteed deadlock) is detected and resolved instead of hanging.

Cold same-boot ABBA (cold ViT, LRU OFF, `cache_prompt=false`):

| Single-image ViT TTFT (LRU OFF, cold ViT, same-boot ABBA) | `OFF` (single-GPU ViT) | `v0.5.3` TP2 parallel ViT | Delta |
|---|---:|---:|---|
| `2048×2048` (`16,384` patches) | `5,514.6 ms` | **`4,769.1 ms`** | **`-745.5 ms` / `-13.5%`** E2E TTFT; pure ViT **`-28.1%` (`1.39×`)**; Gate 2 run `4,672.8 ms`, **`-56.9%`** vs `b69`'s `10,835 ms` |
| `3072×3072` (`36,864` patches, 2-chunk `81 MiB` RDMA) | `16,933.5 ms` | **`13,351.4 ms`** | **`-3.58 s` / `-21.2%`** E2E TTFT; Gate 2 run `13,641.5 ms` |
| `1024×1024` (`4,096` patches `< 8192`) | `1,231.9 ms` | **`1,233.9 ms`** | **`0.0%`** — below the gate the path is untouched, so the cost is measurement noise |
| Lockstep LRU hit (`2048²`) | `4,766.6 ms` | **`2,911.0 ms`** | second encode of the same pixels skips the TP2 ViT entirely on both ranks |
| Asymmetric toggle (`Rank 0 = OFF`, `Rank 1 = ON`) | — | `5,412.2 ms`, `200 OK` | **0 deadlocks** — the 8-byte decision resolves the mismatch |

### 17.4 Track 4 — Upstream `#1938` Retention Test Alignment

Step 24 replaced the single `reused_at` flag with `turn_reused` / `frontier_used` and widened `PressureOrder()` to a 6-tuple, which changed the behaviour the upstream `#1938` retention tests assert on. [`tests/cache/retention_test.cpp`](../../tests/cache/retention_test.cpp) now matches that contract: admission, grace aging by **admitted bytes**, restore-reached-frontier priority, and eviction order under RAM pressure. `cache_retention_test` reports **`43/43 PASS`** and `mem_ledger_test` **PASS** on Linux / `gfx1151`.

### 17.5 Two More Verified Negative Results (Falsified Assumptions `#10` and `#11`)

1. **Greedy adaptive `Spec-K` (`K = 6 -> 2` on low-acceptance `48K story`) — `-1.0%` slower, reverted.** The hypothesis was that the Step 21 sampled-only adaptive controller could simply be extended to bare greedy: unlike random sampling, greedy verification cannot change the output distribution *within* a `T` regime, so narrowing the draft width on low-acceptance prose looked free. It is not free for two independent reasons.
   - **Performance**: measured `28.63 tok/s` against `28.91 tok/s` (**`-1.0%`**). `K = 2` gives `T = 3` and `K = 6` gives `T = 7`, and both sit on the same `T <= 8` weight-bandwidth verify floor (~`36 ms`), so the narrower draft saves no verify time while giving up the rare `3–6` token bursts that actually pay for themselves.
   - **Correctness**: `T = 3` and `T = 7` are different verify `T` regimes, and crossing that boundary changes the reduction-tree shape enough to move the exact greedy hash. A "performance" change that silently rebases the deterministic hash gate is not shippable at any speed.
   - **Outcome**: greedy stays fixed at `K = 6`; the comment recording this now sits directly above the `bare_greedy` branch in [`runner.cpp`](../../src/models/hy4_flash/runner.cpp) so it cannot be re-proposed without being re-read.
2. **Runtime `prepare_prefill` concurrent `GrowAhead(2 GiB)` during Hy4 `48K` GPU prefill — `-34%` / `+17.0 s` slower, reverted.** The idea was to hide the (now `4.00 GiB` pre-committed) remaining growth behind a long prefill. On Strix Halo it is the opposite of hidden.
   - **Performance**: `1,515.6 tok/s` fell to `1,000.0 tok/s` (**`-34%`**, **`+17.0 s`** on the same `48K` chunk).
   - **Root cause**: `hipMemCreate` / `hipMemMap` / `hipMemSetAccess` on unified-memory KFD take MMU notifier locks and force **UTCL2 shootdowns** across a page table that live GPU kernels are actively walking, which also triggers GPU queue **preemption**. The prefill does not overlap the allocation; it stalls behind it, and loses its in-flight waves each time.
   - **Outcome**: only the **idle boot-time** `4.00 GiB` pre-commit from §17.2 is kept. Runtime growth beside active prefill is off the table.

### 17.6 Final `v0.5.3` five-gate summary

| Gate | `v0.5.3` (`b75-step25-ttft-tpvit`) | Notes |
|---|---|---|
| Dual-host cold boot | **`61.71 s`** (`READY` at `64.61 s`) | Rank 0 `15.75 s` / **`3,058 MiB/s`**, Rank 1 `52.52 s` / `917 MiB/s`; `backing_prepared = 4.00 GiB` (`743 / 730 ms`); L2 recovery **`0.375 s`** for **`67.35 GB`** / **`91,284`** entries with `discarded = 0`; RDMA `288 MiB` `mlock`ed with `VmFlags: lo dc` |
| Gate 1 — deterministic hashes | **`4/4` exact** | `6f6094b2c58153a6`, `bde5b43a5e7985b2` (`63.9 tok/s`), `b5b55958bb9d84e9` (`329.8 ms` disk TTFT), `f666668cbdeaa821` (`222.1 ms` disk TTFT); trunk `Q4_K_M` untouched |
| Gate 2 — full-protocol regression | **`49/49 PASS` in `64.0 s`** | `verify-harness-b7.py`, `essay decode = 40.99 tok/s`; the fastest full pass recorded so far |
| Gate 3 — cold prefill | **`1,433.8 / 1,431.1 tok/s`** | `16K` (`prefill_tps = 1,448.1`) / `48K` (`prefill_tps = 1,467.5`, single-run peak `1,515.6`) |
| Gate 4 — concurrency & mixed | warm `6×48K` **`155.2 tok/s`** · `conc 6` **`231.8 tok/s`** · `mixed` **`1,176.4 tok/s`** | `warm_p50 / p95 = 0.38 / 0.39 s`, `turn_p50 / p95 = 2.9 / 3.1 s`, `decode_med = 31.2`, `itl_p95 = 86 ms`, `wall = 9 s`, `cached = 100%`; `conc 6` `ttft_max = 0.05 s`; `mixed` `15.2 s`, `mixed_passes = 7` |
| Gate 5 — idle power | **`15.65 W`** (min `13.08 W`) / **`13.64 W`** (min `13.00 W`) | both hosts, **0** new GPU faults, **0** toggle flips |

The honest reading of `v0.5.3` is that the **latency** profile changed and the **throughput** profile did not: disk-hit TTFT fell by an order of magnitude, warm `p50` by `20.8%`, and `conc 6` `ttft_max` by `3.2×`, while cold prefill (`1,431.1` vs `1,481.1 tok/s` at `48K`) and warm `6×48K` (`155.2` vs `153.4 tok/s`) moved only within run-to-run spread. Step 25 buys responsiveness, not tokens per second — and the two rejections in §17.5 exist to keep it that way.

---

## 18. Step 26 (`v0.6.0` · `b76-step26`): 12-Session Fused Decode Pool, Opt-In `Q8_0` MLA KV Suite, 100% Lossless Wide-Tree / PLD Speculation & INT8 Overlapped TP2 ViT

Step 26 is the first step that raises the **serving width** of the pool itself. Three tracks run in parallel and each one is gated independently:

1. **Track 1 — fleet width**: the decode control plane, the DFly2 slot metadata and the fused MLA block kernel all widen from `6` to `12` sessions, and a complete zero-spill `Q8_0` MLA KV suite (40 kernels) lands behind an **opt-in** `HY4_KV_Q8=1` switch for `5 × 512K` ultra-long contexts and `-47%` disk checkpoints.
2. **Track 2 — speculation width**: a dead `mlen < 8u` cap is removed from the n-gram lookup, a Rank-0 shared corpus makes cross-turn continuations free, and the tree defaults widen to a `16`-node / `6`-frontier shape — all **100% lossless** with exact hashes.
3. **Track 3 — vision**: per-group-64 symmetric INT8 TP2 ViT AllReduce with a genuinely overlapped `StartPartial` / `FinishPartial` pipeline, plus the `320×64` `FusedAttentionHy4WmmaV4`, cutting `2048²` / `3072²` image TTFT by `-5.7%` / `-8.8%` with zero OCR regression.

The step also records **Falsified Assumption #12**: `Q8_0` MLA KV is *not* the default, because quantizing `c_kv` is the one place in this engine where `rel_l2 ~ 4e-3` is not free. That analysis is in §18.1.6 and is the reason the shipped production default is still 100% lossless FP16.

### 18.1 Track 1 — 12-Session Fused Pool (`sessions 6 → 12`) & Opt-In `Q8_0` MLA KV Suite

#### 18.1.1 Control plane and pool widening ([`tp_control.cpp`](../../src/cli/serve/tp_control.cpp))

1. **`kMaxBatchMembers 8 -> 16`**, with `tp_control_test` updated to assert the `17`-member rejection and passing.
2. **`kMaxBatchSessions` / `kDflyMaxSessions 6 -> 12`**, `kDflyBatchRows = 96`, `batch_draft_ids_` reserved at `kMaxBatchSyncWords = 792`, `SupportedPlans` widened to `2..12`, `batched_multi_token_decode_max_width = 12` and `max_yield_decode_width = 12`.
3. **Consequence**: twelve concurrent sessions now share one fused multi-token decode pass instead of spilling into a second batch step, which is what turns `conc 12` from a queueing workload into a throughput workload.

#### 18.1.2 The ten-line metadata widening that paid for itself (`[8] -> [12]`)

`Hy4DflyMlaMeta` and `Hy4DflySlotMeta` ([`hy4_ops.hpp`](../../src/models/hy4_flash/kernels/rocm/hy4_ops.hpp), [`hy4_mla_fused.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_fused.hip.cpp), [`hy4_dense.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_dense.hip.cpp)) were sized for six sessions. Widening both to twelve lets `DflyMlaBlockKernel` and `dfly_slot_prep_batch_kernel` keep executing **fused** up to twelve sessions on the FP16 path instead of falling back to a per-session loop, and it costs no registers:

| Kernel | `VGPR` | `VSP` | `SSP` | `SCR` | Sessions |
|---|---:|---:|---:|---:|---:|
| `DflyMlaBlockKernel` | `177 / 178` | **`0`** | **`0`** | **`0`** | up to `12` |
| `dfly_slot_prep_batch_kernel` | `13` | **`0`** | **`0`** | **`0`** | up to `12` |

That ten-line change alone moved the FP16 path by:

| FP16 workload (same-boot ABBA) | `sessions 6` / `[8]` meta | `sessions 12` / `[12]` meta | Delta |
|---|---:|---:|---:|
| `12×48K` aggregate | `226.9 tok/s` | **`257.1 tok/s`** | **`+13.3%`** |
| `conc 12` aggregate | `360.2 tok/s` | **`385.9 tok/s`** | **`+7.1%`** |
| `6×48K` aggregate | `182.4 tok/s` | **`190.1 tok/s`** | **`+4.2%`** |

#### 18.1.3 The zero-spill `Q8_0` MLA KV suite ([`hy4_mla_q8kv.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_q8kv.hip.cpp))

A new kernel file compiles with `-O3 -g0` and **no** `-ffast-math`, and all **40/40** kernels audit at `VSP=0, SSP=0, SCR=0`:

1. **`Hy4Q8KvRow` is exactly `672 B = 42 × uint4`**: `qs[512] @ 0` (16 groups of 32 symmetric `int8` values), `scales[16] @ 512` (FP32 per-group scale), and an **exact FP16** `kpe[64] @ 544` tail that is *not* quantized. `672 B` is **`-41.7%`** against the `1,152 B` FP16 row.
2. **`Hy4DflyMlaMeta12`** carries the widened twelve-session table through the Q8 path, so the drafter and the target trunk read the same fused layout.
3. **`hy4_q8kv_test`** reports `HY4_Q8KV_OK` with `cos = 0.999986–0.999993` and `rel_l2 = 3.6–5.2e-3`, and it proves **bit-exact** behaviour for the `kpe[64]` tail and for `CompactTreeKvQ8Kernel` — the parts that must not drift, do not.

#### 18.1.4 Full SP2 + Q8 prefill wiring ([`engine.cpp`](../../src/models/hy4_flash/engine.cpp))

`hy4_sp2_pack_attn` / `hy4_sp2_unpack_attn` transfer the MLA payload as **opaque `uint4` chunks**, with `sp2_kv_w = 336` `__half` units (`336 % 8 == 0`, so every chunk is 16-byte aligned on both ranks). Because the packed row is `672 B` instead of `1,152 B`, MLA `q_pack` RDMA drops by **`-41.7%`**, and cold `48K` prefill still holds **`1,539.9 tok/s`** — the Q8 layout costs nothing on the prefill side.

#### 18.1.5 Layout-6 checkpoint format: exact SWA window trim ([`cache_adapter.hpp`](../../src/models/hy4_flash/cache_adapter.hpp), [`cache_adapter.cpp`](../../src/models/hy4_flash/cache_adapter.cpp))

Layout `6` stores the full-attention MLA rows as `672 B` Q8 rows and appends a `-q8kv` identity suffix, so a layout-6 file can never be silently read as layout 5. The larger win is that the SWA window component is now trimmed to **one live window**: `4,607 -> 512` rows, matching `lo_t = max(lo, p - window + 1)` exactly, which means the trim is *bit-exact* rather than approximate (the restored window provably reproduces the same attention inputs).

| Layout-6 checkpoint effect | `layout 5` (FP16) | `layout 6` (Q8 + trim) | Delta |
|---|---:|---:|---:|
| `50K` checkpoint size | `999 MB` | **`529.3 MB`** | **`-47.0%`** |
| `512K` full-context concurrent slots | `3` | **`5`** | **`+67%`** |
| `50K` disk-restore TTFT | — | **`183.0 ms`** (`172.6 ms` restore) | bit-exact `story` continuation hash `5da759d0f79ca987` |
| `12×48K` aggregate with Q8 KV | `257.1 tok/s` (FP16) | **`259.6 tok/s`** | `+1.0%` |
| `37K` needle-in-a-haystack (`10%` / `50%` / `90%` depth) | — | **`3/3` PASS** | all three at `>1,500 tok/s` |

#### 18.1.6 Honest finding — why `Q8_0` KV is opt-in `HY4_KV_Q8=1`, not the default (Falsified Assumption #12)

On the real end-to-end [`verify-harness-b7.py`](../../benchmarks/verify-harness.py), per-32 symmetric `Q8_0` quantization of `c_kv[512]` (`rel_l2 ~ 4e-3`) passes **`46/49`** and regresses three checks:

| `Q8_0` MLA KV regression (`verify-harness-b7.py`) | FP16 default | `HY4_KV_Q8=1` | Root cause |
|---|---|---|---|
| Burnt-orange `RGB(200, 60, 20)` BMP/GIF (2 checks) | `'Red'` | **`'Rust'`** | `rel_l2 ~ 4e-3` on `c_kv` is enough to shift a near-boundary colour name |
| Strict `json_schema`, high-effort reasoning | `673` chars | **`978 .. 1,130` chars** | longer reasoning overflows `max_tokens=256` when combined with Track 2's wider PLD |
| Non-SP2 `mixed-bench` | `1,169.3 tok/s` | **`939.3 tok/s`** (**`-20%`**) | `MlaPrefillQ8FastKernel` blocks `16 heads × 1 token`, against `SwaPrefill128`'s `8 heads × 16 tokens` |

Meanwhile 100% lossless FP16 with `--sessions 12` and the fused 12-session DFly2 fits `12 × 48K` comfortably — **`~7.6 GiB`** inside the `23.4 GB` shared state — and it is *faster* on the shapes that matter:

| Production choice (`v0.6.0`, `--sessions 12`, zero `/tmp/hy4-no-*`) | `HY4_KV_Q8=1` | **FP16 default** | Delta |
|---|---:|---:|---:|
| `conc 12` aggregate | `312.3 tok/s` | **`385.9 tok/s`** | **`+23.6%`** |
| `12×48K` aggregate | `259.6 tok/s` | **`257.1 tok/s`** | `-1.0%` |
| `6×48K` aggregate | — | **`190.1 tok/s`** | — |
| Full-protocol regression | `46/49` | **`49/49 PASS`** in `62.4–64.4 s` | 3 regressions vs 0 |
| Existing `64 GiB` `layout 5` L2 cache | invalidated | **100% preserved** | layout-6 only under opt-in |

So `Q8_0` KV stays cleanly opt-in through `HY4_KV_Q8=1` (or `/tmp/hy4-kv-q8`), where it buys `5 × 512K` full-context slots and `-47%` disk checkpoints — and the default stays FP16, which is both lossless *and* faster at `conc 12`.

### 18.2 Track 2 — 100% Lossless Wide-Tree (`16/6`), 15-Token PLD Bypass, Rank-0 `SharedNgramCorpus`, Sampled & Hybrid Batch PLD

#### 18.2.1 Removing the dead `mlen < 8u` cap in `LookupPromptNgram` ([`engine.cpp`](../../src/models/hy4_flash/engine.cpp))

1. The cap silently disabled the `>= 8` high-confidence **zero-DFly2 PLD bypass**, so the longest n-gram matches were computed and then thrown away. Widening it to **`24u`** unlocks a bypass of up to **`15` tokens**.
2. **Asymmetric toggles can never desync**: `k1_extra = 26` is a *fixed* RDMA packet shape, so a run with the bypass on and a peer with it off still exchange identical frames.
3. `pld_max_k` is passed from [`runner.cpp`](../../src/models/hy4_flash/runner.cpp), and the linear verify path is no longer truncated to `k` — the bypassed chain is verified at its true length instead of being silently shortened.

#### 18.2.2 Rank-0 `SharedNgramCorpus`

1. A **`262,144`-token circular ring** with `uint64_t` slot stamps, **`~4.3 MiB`**, Rank 0 only, and **zero RDMA**.
2. `IngestContinuation` streams continuations seamlessly across prompt chunks and across tree / linear / batch commits, so the corpus sees one continuous token stream per conversation rather than a set of disjoint fragments.
3. Session and image boundaries are ingested as a sentinel `-1`, which makes a cross-boundary n-gram match impossible by construction.
4. A `ScopedSpecVerifyFlag` (RAII) marks the verify window so corpus ingestion never races a speculative pass.

#### 18.2.3 Sampled PLD, wider tree defaults & Hybrid Batch PLD

1. **Sampled single-stream PLD bypass** is unlocked for `temperature > 0` through `SampleVerifier`, so a sampled request gets the same zero-drafter fast path a greedy one does — still exact, because the bypass is a *draft* and rejection sampling is unchanged.
2. **Wider tree defaults** (`kMaxTreeFrontier 4 -> 6`, `max_tree_nodes 12 -> 16`, `max_frontier 4 -> 6`) raise the number of verifiable branches per round without touching the drafter.
3. **Hybrid Batch PLD** in `RunDecodeBatch`: members with `HasConstraint()` (strict `json_schema` / grammar) are skipped, because a forced-grammar member must not receive a free-form n-gram draft, and the whole decision costs a **single 4-byte `SyncRank0Int`** per batch step.

#### 18.2.4 Same-boot ABBA, all 100% lossless

| `v0.6.0` Track 2 (same-boot ABBA, 100% lossless) | Baseline | `b76-step26` | Delta |
|---|---:|---:|---:|
| Fresh prose | `35.5 tok/s` | **`35.6 tok/s`** | 100% char-identical, `0` regression |
| `4K 64` (cold -> corpus-warm) | `55.6 tok/s` | **`146.2–149.0 tok/s`** | **`2.71×–2.76×`**, exact hash `6f6094b2c58153a6` |
| `4K 256` (cold -> corpus-warm) | `63.9 tok/s` | **`77.0` / `120.1 tok/s`** | **`+20.5%`** / **`2.00×`**, exact hash `bde5b43a5e7985b2` |
| `48K story` corpus-warm | `27.9 tok/s` | **`60.1 tok/s`** | **`2.15×`** |
| Code-edit `temp=0.0` | `83.3 tok/s` | **`103.0 tok/s`** | **`+23.6%`**, 100% char-identical |
| Code-edit `temp=0.7` | `74.9 tok/s` | **`103.2 tok/s`** | **`+37.8%`** (cold corpus `83.0 tok/s`) |
| `6×` concurrent code-edit | `130.3–132.5 tok/s` | **`136.3–138.0 tok/s`** | `+4.5%` |

The `4K 64` and `4K 256` corpus-warm numbers are the honest headline: a repeated conversation prefix is recalled from the Rank-0 ring with **zero** drafter work, and the exact greedy hash does not move.

### 18.3 Track 3 — INT8 Per-Group-64 Overlapped TP2 AllReduce & `FusedAttentionHy4WmmaV4` (`320×64`)

#### 18.3.1 Per-group-64 symmetric INT8 ViT exchange ([`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip))

| ViT TP2 exchange packet | BF16 | **INT8 per-group-64** | Delta |
|---|---:|---:|---:|
| Bytes per patch | `2,304 B` | **`1,232 B`** | **`-46.5%`** |
| Composition | `576 × BF16` | `1,152 × int8 + 18 × FP32 scales + 8 B pad` | 16 aligned groups |

1. **`PackF32ToInt8Group64Hy4`** audits at `VGPR=10, SGPR=10, SCR=0`.
2. **`AddInt8PairBiasResidualHy4`** audits at `VGPR=13, SGPR=14, SCR=0`, and uses an explicit `MaterializeFp32` step that **defeats `-ffast-math` FMA contraction**, so `rank0 + rank1` is exactly commutative and the reduced tensor is **0-bit-different** on both ranks regardless of arrival order.
3. **The 2-half `StartPartial` / `FinishPartial` pipeline** genuinely overlaps: the second half is packed and posted while the first half is still in flight, with an exception-drain guard and a chunked fallback so a partial failure degrades to the old serial exchange instead of deadlocking.

#### 18.3.2 `FusedAttentionHy4WmmaV4<kOutStride, 320>`

| ViT attention kernel | Tile | Waves / Threads | `VGPR` | `SGPR` | `LDS (B)` | `SCR` |
|---|---|---:|---:|---:|---:|---:|
| `FusedAttentionHy4WmmaV3` (Step 23) | `256×64` | `16` / `512` | `242` | `23` | `35,072` | **`0`** |
| **`FusedAttentionHy4WmmaV4`** (Step 26) | **`320×64`** | **`20` / `640`** | **`217`** | **`17`** | **`38,144`** | **`0`** |

1. **`320` query rows per workgroup** amortises the two per-tile barriers over 25% more queries than V3, and `20` waves (`640` threads) is still one workgroup per CU.
2. **Bit-identical to V3**: `cos = 0.9999971` against the scalar reference, i.e. the tiling change moves scheduling only.
3. **`7.9–8.1%` faster attention** in `rocprofv3` ABBA. Two candidate tiles were benchmarked and beaten: `256×64` gained only `+2.1%` and `128×64` only `+4.9%`, so `320×64` shipped.

#### 18.3.3 Live 2-host RDMA same-boot ABBA (cold ViT, LRU OFF, `cache_prompt=false`)

| Single-image ViT TTFT (same-boot ABBA) | `BASE_B75` | `V4_ONLY` | **`FULL_T3`** | E2E delta | ViT encode + RDMA delta |
|---|---:|---:|---:|---:|---:|
| `2048×2048` | `4,715.0 ms` | `4,658.2 ms` | **`4,445.8 ms`** | **`-269.2 ms` / `-5.7%`** | **`-15.3%`** |
| `3072×3072` | `13,506.6 ms` | `12,973.4 ms` | **`12,319.3 ms`** | **`-1,187.3 ms` / `-8.8%`** | **`-16.7%`** |

Quality check on a `2048²` invoice OCR image: **100% exact** extraction of every shape, colour, invoice ID, total, line item and price. The 27-layer embedding reports `cos = 0.9987 / rel_l2 = 5.1e-2` against BF16's `1.1e-2`, and there is **zero OCR accuracy loss** — INT8 here compresses a *transport* payload, not the model.

### 18.4 Five-Gate Production Summary (`v0.6.0` · `b76`, `--sessions 12`, zero `/tmp/hy4-no-*` flags)

| Gate | `v0.6.0` (`b76-step26`) | Notes |
|---|---|---|
| Cold boot | **`READY 64 s`** (`63.85` / `59.91 s` across the two gate boots) | `4.00 GiB` boot reserve (`733 / 716 ms`); L2 recovery **`283 ms`** for **`67.49 GB`** / **`92,581`** entries, `discarded = 0`; RDMA `Locked: 147456 kB × 2` with `VmFlags: lo dc` |
| Gate 1 — deterministic hashes | **`4K 64` `6f6094b2c58153a6`** (`55.6 tok/s`), **`4K 256` `bde5b43a5e7985b2`** (`77.0 tok/s`), `50K` disk-hit TTFT `338 / 233 ms` | trunk `Q4_K_M` untouched, FP16 KV default |
| Gate 2 — full-protocol regression | **`49/49 PASS` in `62.4–64.4 s`** | [`verify-harness-b7.py`](../../benchmarks/verify-harness.py); fastest full pass recorded |
| Gate 3 — cold prefill | **`1,520.9 tok/s`** (`16K`, `prefill_tps = 1,523.5`) · **`1,514.3 tok/s`** (`48K`, `prefill_tps = 1,515.7`, `decode = 63.6 tok/s`) | both above the old `1,431–1,448` band |
| Gate 4 — concurrency & mixed | `conc 12` **`385.9 tok/s`** (`32.2`/stream, `ttft_max = 0.09–0.11 s`) · `conc 6` **`240.5 tok/s`** (`40.1`/stream) · `12×48K` **`257.1 tok/s`** (`decode_med = 27.4`, `warm_p50 = 0.77 s`, `itl_p95 = 109 ms`, `turn_p50 = 3.6 s`) · `6×48K` **`190.1 tok/s`** (`decode_med = 41.6`, `warm_p50 = 0.39 s`, `itl_p95 = 84 ms`, `turn_p50 = 2.2 s`) · `mixed-bench` **`1,095.3–1,169.3 tok/s`** | twelve-session fused pool |
| Gate 5 — health, power & unit tests | `/health` ok, `/ready` ready, watchdog active; idle PPT **`14.26 W`** (min `12.10 W`) / **`15.15 W`** (min `14.04 W`); **0** GPU faults; `tp_control_test` + `cache_retention_test` (`43/43`) + `mem_ledger_test` + `hy4_q8kv_test` all PASS; **`65/65`** audited Step 26 kernels `VSP=0, SSP=0, SCR=0` | both hosts |

**Escape hatches**: `HY4_NO_STEP26` (whole step), `HY4_NO_STEP26_PLD`, `HY4_NO_STEP26_CORPUS`, `HY4_NO_STEP26_WIDETREE`, `HY4_NO_STEP26_BATCH_PLD`, `HY4_NO_STEP26_KVQ8`, plus the `/tmp/hy4-no-step26*` sentinel files, and the opt-in `HY4_KV_Q8=1` / `/tmp/hy4-kv-q8` pair.

The honest reading of `v0.6.0` is that this is the first step since `b67` that raises **aggregate throughput** rather than latency: `conc 12` and `12×48K` both set all-time highs on the fused pool, cold prefill recovered past the Step 22–25 band, and Track 2 made repeated conversations `2×–2.8×` faster at identical hashes. The one thing Step 26 deliberately did **not** do is make `Q8_0` KV the default — the `46/49` result in §18.1.6 is the reason, and it is recorded as a falsified assumption in the operator guide rather than buried.

---

## 19. Step 26 Hardening (`v0.6.1`–`v0.6.2`) & Step 27 (`v0.6.3` · `b79-step27-conc-ttft`): Concurrent TTFT, Multi-Prefill Coalescing & 96-Row Adaptive Verify

### 19.1 TP2 Boundary & Multimodal Deadlock Hardening (`v0.6.1` `b77`, `v0.6.2` `b78`)

Before pushing concurrent TTFT further, two maintenance releases closed every observed TP2 boundary race:
1. **`v0.6.1` (`b77-step26-hardening`)**: extended `SyncTpVitDecision` from 2 to 3 floats (`enable`, `cache_hit`, `use_int8_ar`) so asymmetric INT8 ViT toggles degrade safely to lockstep BF16; trusted Rank 0's `pld_bypass_used` linear chain cap (`kMaxPldChain = 15`) symmetrically; wired true drafted width back into `runner.cpp` (`max_acceptance_pct <= 100.00%`); excluded `has_grammar` from single-stream PLD bypass; added per-`State` `corpus_buf` staging (`>= 32`-token flushes) to avoid batch fence fragmentation; and added boot-time `state_abi` parity checks (`-q8kv` suffix) in `TpControlChannel::Handshake`.
2. **`v0.6.2` (`b78-step26-tp2-2048fix`)**: eliminated a real `2048×2048` (`12 MiB` raw RGB) Rank 0 -> Rank 1 TCP control deadlock caused by `SO_SNDTIMEO = 30 s` remaining armed post-handshake alongside sequential control-loop execution (`16 MiB` socket buffers, `ClearIoTimeouts` clearing both `SO_RCVTIMEO` and `SO_SNDTIMEO`, `Interrupt()` on partial-frame error, and a dedicated Rank 1 reader thread with a bounded `64`-command / `256 MiB` FIFO); guarded `PrefillBesideDecode` symmetrically via `Hy4Engine::HasVisionPrompt` so vision prompts always run `InjectImageEmbeddings` + M-RoPE on plain `Prefill`; and fixed a `jobs_pending_` unsigned underflow in `Ibrverbs::StartPartial`.

### 19.2 Step 27 (`v0.6.3` · `b79`): Multi-Prefill Coalescing, Immediate First-Token Preview & 96-Row Adaptive Verify

| Track | Mechanism | Key Files |
|---|---|---|
| **Multi-Request Batched Prefill** | `TpInstructionOp::kPrefillBatch = 23` (`kVersion = 25`), `StepPrefillBatch` coalescing up to `12` waiting prompts (`<= 1,024` tok/req, `<= 2,048` total), `Hy4Engine::PrefillBatchMulti` running per-finished-slice `OutputHead` logits in one lockstep pass | `tp_control.*`, `tp_executor.*`, `text_generation_scheduler.cpp`, `engine.cpp`, `runner.cpp` |
| **Immediate First-Token Preview & SRPT** | `PublishImmediateFirstTokenPreview` emits token #1 as soon as any prompt completes (while excluding preview holders from `StepPrefillBesideDecode`), `Policy::Next` prioritizes `lone_token` (`remaining <= 1`) + shortest-fit single-pass prompt, `mixed_prefill_final_token` finishes final prompt tokens in-place | `policy.cpp`, `text_generation_scheduler.cpp`, `engine.cpp`, `runner.cpp` |
| **96-Row Verify & Batch FP16 Heads** | Widen `kMaxVerifyRows` / `kMaxBatchVerifyRows` / `kBatchMetaMaxTokens` / `HeadArgmaxScratch::kMaxTokens` `64 -> 96` (`<= 64`-row chunked `hy4_head_argmax`, **`PRIV=0/VSP=0/SSP=0`**) with per-session EMA adaptive `K ∈ {2,3,4,6}` for `C >= 6`; enable `_out_half` FP16 heads (`T >= 128`) and lower batch NPU threshold `512 -> 256` | `hy4_ops.hpp`, `hy4_f16_mm.hip.cpp`, `engine.cpp`, `runner.cpp` |
| **Long-Context Batch DFly2 Tap Fix** | Stopped `PrefillBatchRows` from clobbering `state->dfly_tap_rows = 1`, preserving sparse indexer cells for batched verification at `pos >= 2048` | `engine.cpp` |

**Same-boot ABBA (`b79-step27-conc-ttft`, `HY4_SESSIONS=12`, corpus-isolated ablation, 100% lossless, `4/4` bit-exact parity, `49/49 PASS` in `64.9 s`):**

| Workload | Baseline (`OFF`) | **`b79` (`ON`)** | Delta |
|---|---:|---:|---:|
| **Steady `C=12`** (`~62 in / 256 out`) | TTFT P50 `3,331 ms` / Agg `129.5 tok/s` | **TTFT P50 `811 ms` / Agg `141.5 tok/s`** | **`-75.7%` (`4.11×`)** / **`+9.3%`** |
| **32K Warm Agent `C=12`** (`99.9%` hit) | TTFT P50 `3,960 ms` / Agg `109.2 tok/s` | **TTFT P50 `1,322 ms` / Agg `120.8 tok/s`** | **`-66.6%` (`3.00×`)** / **`+10.6%`** |
| **1K Cold Burst `C=12`** (`256 out`) | TTFT P50 `16,836 ms` / Agg `77.7 tok/s` | **TTFT P50 `6,296 ms` / Agg `89.2 tok/s`** | **`-62.6%` (`2.67×`)** / **`+14.8%`** |
| **Mixed `4× Interactive + 1× 16K Cold`** | Inter TTFT `1,044 ms` / 16K `25,625 ms` | **Inter TTFT `433 ms` / 16K `25,008 ms`** | **`-58.5%` (`2.41×`)** / `-2.4%` |

---

## 20. Step 28 (`v0.6.4`–`v0.6.5` · `b80`–`b81`): `batch_mode` SP2, 4K Coalescing, Burst Async Restore, ZLIB V2 + Elastic `4,607` Vision & Boundary Hardening

### 20.1 Shipped Tracks (100% Mathematically Lossless)

1. **Track 1 — `batch_mode` SP2 Pipeline & 4K Pure-Burst Coalescing**: Extended `use_sp2_pipe` (`T >= 256`, RDMA/compute overlap) into `batch_mode` (`PrefillBatchMulti` and `PrefillBesideDecode`, synced via `SyncRank0Flag`) using `b_rope_pos_`, linear `sp2_kv_all_` + per-run SWA/MLA scatter, per-run sparse/dense `_out_half` attention + DFly2 taps, and tight per-`state_runs` `EnsureIndexerScores` pre-allocation (avoiding up to `2.1 GiB` VRAM bloat on mixed `512K` + short cold bursts). Widened `StepPrefillBatch` pure-prefill bursts (`decoding.empty()`) to `2,048` tok/req and `4,096` total rows (`2,048` preserved beside decoders).
2. **Track 3 — Lossless ZLIB Vision Wire Format V2 (with 48 KiB Fast Probe) & Elastic Single-Chunk `<= 4,607`**: Added `kHy4ImageContextFormatV2 = 2` (`Z_BEST_SPEED` DEFLATE for payloads `>= 4,096 B`, shrinking `2048²` **35.8×** `12.58 MB -> 351 KB` and `3072²` **36.0×** `28.31 MB -> 786 KB`, with a `3 × 16 KiB` top/mid/bottom compressibility probe on images `>= 256 KiB` so incompressible noise skips full deflate in `< 1 ms` and falls back to raw `codec = 0`). Preserved `ChunkTokens() == 4096` (100% bit-identical `;chunk=4096` L2 cache keys) and lowered `HY4_CHUNK_TOKENS < 4096` bounds while widening default prefill scratch to `4,608` and capping `ElasticChunkTokens()` to `min(4608, SwaRows() = 4607)` so cold `2048²` (`4,189–4,201` tok) completes in one pass.
3. **Track 4 — Zero-Spill `routed_f16_64` & Scratch-Free `routed_f16_wide`**: Eliminated every `VSP=43..85` spill across all `6/6` production Q4K/Q6K `routed_f16_64_kernel` variants via `KLoop<..., kLazyWeight=true>` (`1.23×–1.81×` faster microbench, bit-exact; production dispatch retains `kind=128` as faster on `gfx1151`), and eliminated `PRIV=416` (`410` scratch ops) + `6` compiler warnings across all `9/9` `routed_f16_wide_kernel` variants via uniform `if (t < live)`.
4. **Track 5 — Burst Parallel Async L1 RAM Restore + Upstream TP2 Transfer Lease & Step 27 Indexer-96 Fixes**: Auto-enabled `AcquireDeferred` + `PollRestoring` parallel SDMA RAM restore on idle multi-request bursts; fixed missing `CreateComponentCacheResourcesForSessions` override in `TpMirroredRunner` and `state_count` forwarding in `TpExecutor` (`event_leases` `64 -> 217` on both ranks, eliminating 12-way warm-burst transfer pool exhaustion and false checkpoint quarantines); fixed `SelectBatchMultiImpl` `n_tokens > 64` guard (`kPruneMaxMultiTokens = 96`, `65/65` kernels `PRIV=0/VSP=0/SSP=0`); and hardened `hy4-tp2.sh` paired-rail `RDMA_DEV=auto` selection (numeric sort, `ACTIVE` port state, same PCI device, consecutive rail-pair GUID suffix).
5. **Track 6 (`b81`) — Native Zero-Spill `F16` `output.weight` / `draft_head` Support & TP2 Fallback Guard**: Community GGUF exports frequently store `output.weight` as `F16` rather than `BF16`, which previously skipped `MakeQ8Mirror` and triggered `hy4_head_top2 tp failed` on the first short request. Added `hy4_f16_to_q8_0` (`VGPR=89`, `VSP=0/SSP=0/PRIV=0`) so `HY4_DRAFT_Q8=1` mirrors `F16` heads to `Q8_0` + `dfly=Q4_K`, fixed `MakeQ4KFromQ8Mirror` to return empty on non-`Q8_0` inputs, added native zero-spill `F16Stage` WMMA support to `hy4_head_argmax` (`tok=1..96`, `VSP=0/SSP=0/PRIV=0`) and `hy4_head_top2` (`single`+`TP2`, `VSP=0/SSP=0`), guarded TP2 `HeadTop2Rows` / `DflyDraftTree` / `DflyDraftBatchTree` with `HeadTop2Supports(head.type, hidden)` for safe fallback to `DenseMatmulN`, routed `F16` MTP `gate_exps` to `MoeBf16`, and wired `qfn_mmq_{q4_K,q5_K,q6_K,q8_0}_moe_raw` (`MmqMoeRaw`) into `PrefillChunk` & `MoE()` so community `Q5_K_M`/`Q4_K_S` GGUFs run cleanly alongside `Q4_K_M` without affecting the `Q4_K`/`Q6_K` fast path. Verified on `gfx1151` GPU parity harnesses (`hy4_f16_to_q8_0` max err `2.19e-3`, `hy4_head_argmax(F16)` `tok=1/6/17/65/96`, `hy4_head_top2(F16)` single+TP2 `tok=1/6/16`, and `qfn_mmq_q5_K_moe_raw` `gate`/`down` `T=1/7/32` + `qfn_mmq_moe_vec(Q5_K)` `T=1` with `cos >= 0.9999906`, `0` NaN; all PASS).
6. **Honesty Gate — Verified Negative #13 (`C=2..6` Batched Mini-Tree Default OFF)**: Shared DFly2 5-layer backbone + `hy4_head_top2` raised acceptance/round by `+10%..+26.5%` (`4/4` exact parity), but serial per-session tree MLA + KV compact + indexer commit yielded `-0.9%..-3.9%` greedy (`-5.8%` sampled) net tok/s. Defaulted **OFF** (opt-in `HY4_STEP28_BATCH_TREE=1`; `b81` hardened `BatchTreeDecision::path_nodes[16]`, `SyncBatchTreeDecisions`, `apply_partial_pld` cap, and `CanDflyBatchTree()` collective sync).

### 20.2 Same-Boot ABBA (`b80-step28`, `HY4_SESSIONS=12`, Corpus & PLD Isolated)

| Workload | `ALL_OFF` (`HY4_NO_STEP28=1`) | **`ON` (Default)** | Delta |
|---|---:|---:|---:|
| **W2: 32K Warm Agent `C=12`** (4-way ABBA) | TTFT P50 `1,724.0 ms` / P95 `1,728.1 ms` | **TTFT P50 `1,372.7 ms` / P95 `1,376.0 ms`** | **`-20.4%` (`-351.3 ms`)** (`T5` `-9.5%`, `T1` `-5.6%`) |
| **W3: 1K Cold Burst `C=12`** | P50 `5,481.5 ms` / P95 `11,306.8 ms` / Agg `56.2` | **P50 `5,039.5 ms` / P95 `8,244.2 ms` / Agg `64.2`** | **`-8.1%` P50 / `-27.1%` P95 (`-3.06 s`) / `+14.2%` Agg** |
| **W4: Mixed `4× Inter + 1× 16K Cold`** | 16K `20,793.7 ms` / Inter `373.9 ms` / ITL P95 `682.9 ms` | **16K `18,834.9 ms` / Inter `336.2 ms` / ITL P95 `619.0 ms`** | **`-9.4%` (`-1.96 s`) / `-10.1%` / `-9.4%`** |
| **W1: Steady `12×0` Decode** | `152.1 tok/s` (`14.4`/user) | **`157.6 tok/s`** (`14.8`/user) | **`+3.6%`** |
| **Cold Vision `2048×2048`** (`4,201` tok) | `4,381.8 ms` (`4,096 + 105`, raw) | **`4,257.1 ms`** (single-chunk, ZLIB V2) | **`-124.7 ms` (`-2.8%`)**, `3072²` wire `-74.5 ms`, `match=True` |

### 20.3 Release Gate Summary (`v0.6.4` `b80` & `v0.6.5` `b81-step28-fixes`)

- **Gate 1–2 (`verify-harness-b7.py` & Exact Parity)**: **`49/49 PASS`** in **`61.8 s`** (`b80`) / **`65.5 s`** (`b81` Step 28 boundary-hardening dual-host run, `essay decode = 41.55 tok/s`); cold text greedy `4/4` bit-exact (`6f6094b2c58153a6`, `bde5b43a5e7985b2` verified on `b80`; `b81`'s additive `F16` head & `Q5_K` MoE branches leave the `BF16`-head / `Q4_K`/`Q6_K` fast paths untouched); `2048²` vision single-chunk bit-exact match + `1024²` incompressible noise (`3.14 MiB`) clean raw fallback (`1.448 s` wall); opt-in `HY4_STEP28_BATCH_TREE=1` `C=2` greedy & sampled `T=0.7` smoke verified `0` errors.
- **Gate 3–4 (Speed & Concurrency)**: `16K` cold `1,495.0 tok/s`, `48K` cold `1,478.9 tok/s`, `12×0` (`256` tok, `HY4_THINK=off`) `311.4 tok/s`, `mixed parallel 2×32K` `792.2 tok/s` (`67` mixed passes).
- **Gate 5 (Unit Tests, ELF & Health)**: `hy4_flash_vision_prompt_test`, `cache_retention_test` (`43/43`), `mem_ledger_test`, `tp_control_test` all PASS; `65/65` `hy4_indexer` + `15/15` audited `routed_f16_64`/`wide` kernels `PRIV=0/VSP=0/SSP=0`; both ranks `event_leases=217`, `Locked: 147456 kB × 2 (lo dc)`, `READY 65 s`, zero errors on both ranks, watchdog active.

---

## 21. Step 29 (`v0.7.0` · `b82-step29`): Mixed-Load Speculative Riders, Lossless `layout 7` FP16 SWA Trim, Fused Batch-Tree Verify & ViT Attention V5

### 21.1 Shipped Tracks (`v0.7.0`, 100% Mathematically Lossless)

1. **Track 1 — Mixed-Load Speculative Riders & Adaptive Mixed Fairness (default ON)**: `TextMixedDecode::max_tokens` is packed into `TpInstruction::BatchMember::token` (`src/ext/text.hpp`, `src/cli/serve/text_model_runner.{hpp,cpp}`, `src/cli/serve/tp_executor.cpp`) so the rider width survives the TP2 wire with **zero protocol break and full rank-0/rank-1 digest parity**, while `TextRunnerPool::PrefillBesideDecode` validates `out.selections.size() <= row_limit` before dispatch. On the engine side (`src/models/hy4_flash/runner.cpp`) `PrefillBesideDecode` drafts `1 + k_i` rows per rider from rank-0 batch PLD (`LookupBatchPld`) plus DFly2 `DraftBatchNext`, bounded by `Hy4Engine::kMaxVerifyRows = 96` (live cap `HY4_MIXED_RIDER_K` / `/tmp/hy4-mixed-rider-k`, default `5`), repairs rank skew through `SyncRank0Int` + `SyncBatchSpec`, and verifies losslessly under the exact greedy rule (`keep = position + 1 + accepted`). The scheduler (`src/sched/policy.cpp`, `src/cli/serve/text_generation_scheduler.cpp`) widens the default `BesideDecodersSlice` `512 -> 768` (escape hatch `HY4_NO_STEP29_MIXED_SCHED` / `/tmp/hy4-no-step29-mixed-sched`), applies adaptive `prefer_decode_rounds` (`step_ms >= 350 ms ? 2 : 1`, live override `/tmp/hy4-mixed-decode-rounds`), and logs `rider_toks=` per mixed step.
2. **Track 2 — Default Lossless FP16 512-Row SWA Checkpoint Trim (`layout 7`) + `15 s` Persistence De-Jitter (default ON)**: `kCheckpointLayoutFp16Trim = 7` (`src/models/hy4_flash/cache_adapter.{hpp,cpp}`, `engine.{hpp,cpp}`, `runner.cpp`) trims **only** the SWA window components (`4,607 -> 512` live rows, `rows_per_chunk = 512`) while every full-attention MLA row stays exact FP16 (`1,152 B/row`). It carries the `-swatrim` `state_abi` parity suffix and boots cleanly isolated from legacy `layout 5` and the opt-in Q8 `layout 6` (`[hy4] step26 kv_mode=f16 mla_row_bytes=1152 swa_window=512 swa_trim=1 max_batch_sessions=12`). In `src/cli/serve/component_text_cache.cpp` the persistence yield window is extended `2 s -> 15 s` (`HY4_NO_STEP29_PERSIST`, live override `/tmp/hy4-persist-yield-ms`) and the RAM-pressure break-out is raised `3/4 -> 7/8` (`87.5%`).
3. **Track 3 — Fused Multi-Session Batch-Tree Verify & Commit (shipped, opt-in `HY4_STEP28_BATCH_TREE=1`, **default OFF** — honesty gate #14)**: three new zero-spill kernels replace the serial per-session tree path — `hy4_mla_prefill_tree_multi_f16[_out_half]` (`hy4_mla_fused.hip.cpp`), `hy4_compact_tree_kv_batch_f16` (`hy4_layer.hip.cpp`) and `hy4_indexer_commit_tree_batch` (`hy4_indexer.hip.cpp`), exported through `hy4_ops.hpp`, driven from `engine.cpp` / `runner.cpp` and gated by `hy4_ops_test.hip`.
4. **Track 4 — ViT Attention V5 (`FusedAttentionHy4WmmaV5`, default ON)**: `src/models/hy4_flash/vision_encoder.hip` adds an 8-VGPR global K/V register prefetch plus `seg`-major `sVt` staging (`key = tid % 64, seg = tid / 64`, eliminating the 9-way LDS bank conflicts) and keeps the loop-bottom `__syncthreads()` unconditional, preserving the `38,144 B` LDS footprint at `VGPR=234`.
5. **Bonus boundary fix — constrained-decode corpus isolation**: `DflyDraftTree(..., bool allow_pld = !has_grammar)` stops cross-session `SharedNgramCorpus` tokens from grafting (`sync_pld_mode=1`) into grammar-constrained (`json_schema` / `tools`) draft trees across server uptime.

### 21.2 Track 1 — Mixed-Load ABBA (`mixed-bench.py parallel 4 1024 16384`, Same Boot)

`18,315` cold prompt tokens beside `4` interactive decoders:

| Metric | Baseline (`v0.6.5` / Track 1 OFF) | **Step 29 Default (`768` slice + 2 decode rounds + spec riders)** | Delta |
|---|---:|---:|---:|
| Cold prefill | `684.2–697.1 tok/s` (`26.3–26.8 s`) | **`782.4–805.3 tok/s`** (`22.7–23.4 s`; Gate 3 re-check **`831.5 tok/s`**, `22.0 s`) | **`+14.9%`** |
| 4-stream decode | `18.7–25.3 tok/s` (`4.7–6.3`/stream) | **`38.5–41.0 tok/s`** (`9.6–10.2`/stream) | **`+57% .. +81%`** |
| Mixed passes | `36–39` (`rider_toks = 4–5`) | **`24`** (`rider_toks = 16–24` verified tokens per `~750 ms` pass) | `-35%` passes, `3.2×` tokens/pass |

**Pareto sweep (same boot, `+spec` riders):**

| Slice + rounds | Cold prefill | 4-stream decode | Per stream |
|---|---:|---:|---:|
| `768` + `1` round + spec | **`868.0 tok/s`** | `28.6 tok/s` | `7.2` |
| `1024` + `1` round + spec | **`898.6 tok/s`** | `25.7 tok/s` | `6.4` |

The default keeps `768` + adaptive rounds: the wider slices buy prefill at the cost of decode fairness, which is exactly the trade the adaptive `prefer_decode_rounds` controller makes at runtime.

### 21.3 Track 2 — `layout 7` Checkpoint Payload & Persistence Yield ABBA

| Checkpoint context | `layout 5` payload | **`layout 7` payload** | Delta |
|---|---:|---:|---:|
| `~4K` (`4,197` tok) | `221.7 MB` | **`88.0 MB`** (`84.0 MiB`) | **`-60.3%`** (`-133.7 MB`/checkpoint, `~2.5×` more `4K` sessions in `16 GiB` RAM / `64 GiB` NVMe) |
| `~8K` (`8,711` tok) | — | **`154.9 MB`** | **`-47.5%`** |
| `~16K` (`18,315` tok) | — | **`318.5 MB`** | **`-30.6%`** |
| `~32K` (`32,768` tok) | — | **`531.1 MB`** | — |
| `~48K` (`51,317` tok) | — | **`824.8 MB`** | **`-14.6%`** |

**Same-boot ABBA (`51,869`-token cold prefill with an active persistence queue, `4/4 resident=1`):**

| Config | Run 1 | Run 2 | Mean | Delta |
|---|---:|---:|---:|---:|
| OFF (`2 s` yield) | `1,497.3 tok/s` | `1,447.2 tok/s` | `1,472.3 tok/s` (`36.10 s`) | `-4.5%` mid-prefill fsync dip, `3–4` mid-prefill publishes |
| **ON (`15 s` yield)** | **`1,514.9 tok/s`** | **`1,510.3 tok/s`** | **`1,512.6 tok/s`** | **`+2.74%` mean / `+4.5%` tail protection, `-1.02 s`, `0.3%` variance, `max_yield = 15,001 ms`** |

### 21.4 Track 3 — Fused Batch-Tree Kernels (Zero Spill) & Corpus-Isolated ABBA

| Kernel | `gfx1151` ELF audit | Notes |
|---|---|---|
| `hy4_mla_prefill_tree_multi_f16[_out_half]` | `MlaPrefillFastKernel<true,true>`: `VGPR=169..174, SGPR=32..40, LDS=10,240 B, PRIV=0, VSP=0, SSP=0`; `MlaPrefillKernel<true,true,8>`: `VGPR=176..185, SGPR=28..38, LDS=27,904..37,056 B, PRIV=0, VSP=0, SSP=0` | fused multi-session tree-masked MLA for `T <= 96` verify rows |
| `hy4_compact_tree_kv_batch_f16` | `VGPR=8, SGPR=24, LDS=0, PRIV=0, VSP=0, SSP=0` | lazy 8-slot `3,760 B` meta ring, one launch for all sessions |
| `hy4_indexer_commit_tree_batch` | `store`: `VGPR=7, SGPR=22, LDS=0, PRIV=0`; `pool`: `VGPR=20, SGPR=33, LDS=2,048 B, PRIV=0` | lazy 8-slot `11,872 B` meta ring + 2 contiguous D2D iv/ig staging copies |

GPU parity in `hy4_ops_test` (`TestStep29BatchTreeOps`) reports **`HY4_OPS_OK`** with a **0-bit diff** between fused and serial across dense, sparse, mixed dense/sparse, ring-wrap, multi-layer KV compact and indexer pool commits.

**Same-boot corpus-isolated ABBA (`C=6`, pre-warmed prefixes):**

| Workload | Linear | SerialTree | **FusedTree** |
|---|---:|---:|---:|
| `C=6 4K` greedy (code) | `115.7 tok/s` (`acc/rnd 1.50`) | `114.9` (`-0.67%`, `1.85`) | **`116.5` (`+1.43%` vs Serial, `+0.75%` vs Linear)** |
| `C=6 4K` sampled (story, `t=0.7`) | `83.4` (`0.56`) | `76.8` (`-7.91%`, `0.64`) | **`79.9` (`clean=80.8`, `+4.0%..+5.2%` vs Serial, `-3.1%..-4.2%` vs Linear)** |
| `C=6 48K` sampled (story, `t=0.7`) | `78.9` (`0.52`) | `74.5` (`-5.56%`, `0.62`) | **`74.9` (`+0.46%` vs Serial, `-5.12%` vs Linear)** |

**Honesty gate (verified negative #14, see the operator guide §11.1):** fusion cleanly beats the serial tree by **`+1.4% .. +5.2%`** by eliminating launch overhead, but doubling the target-verify rows from `T=30` (`<=32` single-tile regime) to `T=54` costs about **`+11%`** per verify pass, which the `+6.6%` extra tokens/round on low-acceptance sampled stories cannot amortize. The fused path therefore ships **default-active whenever `HY4_STEP28_BATCH_TREE=1` is opted in**, and the default stays **OFF**.

### 21.5 Track 4 — `FusedAttentionHy4WmmaV5` (Default ON)

- **ELF audit (`gfx1151`)**: **`VGPR=234, SGPR=17, LDS=38,144 B, PRIV=0, VSP=0, SSP=0`** versus V4's `VGPR=217, LDS=38,144 B, PRIV=0` — the prefetch and staging changes cost 17 VGPR and buy back 9-way LDS bank conflicts, with the barrier kept unconditional to avoid the split loop latch (verified negative #15, operator guide §11.1).
- **Bit-exactness**: `hy4_vision_check` reports **0-bit diff** (`max_abs=0.000e+00`, `0 NaN`) against V4 across `992×992`, `1024×1024` and `2048×2048`.
- **`rocprofv3`, 1 GPU, 27-layer `2048²` attention only**: `1,612.6 -> 1,435.6 ms` (**`-11.0%`**).
- **Standalone real-GPU microbenchmark (`PrefTr_Q320` vs V4)**: `1024²` TP2 `49.7 -> 44.8 ms` (`-9.9%`), `2048²` TP2 `777.3 -> 671.1 ms` (`-13.7%`), `3072²` TP2 `3,709.5 -> 3,259.1 ms` (**`-12.1%`**, `-450 ms`).

**Uncontaminated live TP2 same-boot ABBA (`8/8 clean=True`, `ans='Green'`):**

| Workload | V4 | **V5** | Delta |
|---|---:|---:|---:|
| `2048×2048` cold TTFT | `4,205.0 ms` | **`4,074.3 ms`** | **`-130.7 ms` / `-3.11%`** end-to-end (`-62.4%` vs `v0.4.0`'s `10,837 ms`, `-12.5%` vs `v0.6.5`'s `4,654 ms`; LRU hit `2,685.7 ms`) |
| `3072×3072` cold TTFT | `12,295.8 ms` | **`11,778.0 ms`** | **`-517.8 ms` / `-4.21%`** end-to-end |
| `1024×1024` | `1,215.8–1,269.5 ms` cold | **`917.4 ms`** LRU hit | unchanged cold band, LRU memo holds |

### 21.6 `v0.7.0` Five-Gate Summary (`b82-step29`)

| Gate | `v0.7.0` Result | Notes |
|---|---|---|
| **Gate 1 — quality & hashes** | **`4/4` canonical greedy hashes BIT-EXACT** (`6f6094b2c58153a6` cold `58.0 tok/s` / `layout 7` cached `152.9 tok/s`, `16 ms` TTFT; `bde5b43a5e7985b2` cold `76.6` / cached `140.5 tok/s`, `19 ms` TTFT) | `verify-harness-b7.py` **`48/49 PASS` in `68.8 s`**; strict `json_schema` passes after the `!has_grammar` fix. The single remaining case (`tools multi-turn roundtrip`) is byte-identical between `default` and `HY4_NO_STEP29=1`: it hits `max_tokens=512` four tokens short of `"24°C"` under `reasoning_effort=high` and finishes cleanly at `555` tokens with `24 °C / Sunny` at `max_tokens=600` |
| **Gate 2 — cold prefill** | `4K` **`1,459.6 tok/s`** (`2.965 s`), `16K` **`1,498.7 tok/s`** (`11.440 s`), `48K` (`50,115` tok) **`1,515.7 tok/s`** (`33.064 s`) | 88-op XDNA2 NPU offload plus Track 2's longer persistence yield keep the sustained `118 W` ceiling |
| **Gate 3 — decode & concurrency** | `1×4K code 256` **`64.1 tok/s`**, `1×48K code 256` **`50.8 tok/s`** (new all-time high), `1×48K story 256` `28.7`; warm `12×0` **`301.0 tok/s`** (`ttft_max=0.16 s`, `25.1`/stream zero-jitter), warm `12×48K` **`220.4 tok/s`** (`ttft_max=0.65 s`, `19.0–22.0`/stream), warm `6×48K` distinct seeds `109.7 tok/s` (`ttft_max=0.26 s`), mixed `4×1024 + 16K cold` `782.4–831.5 tok/s` prefill + `38.5–41.0 tok/s` 4-stream decode (`9.6–10.2`/stream) | Track 1's riders and adaptive mixed fairness carry the mixed case |
| **Gate 4 — vision** | `1024²` `1,216–1,270 ms` cold / `917 ms` LRU hit; `2048²` **`4,074.3 ms`** cold / `2,686 ms` LRU hit; `3072²` **`11,778.0 ms`** cold | `FusedAttentionHy4WmmaV5` + INT8 per-group-64 TP2 exchange |
| **Gate 5 — stability & power** | Cold boot `READY 65–70 s` (Rank 0 weights `16.10 s` / `2,991 MiB/s`), `swa_window=512 swa_trim=1`, `Locked: 147456 kB × 2 (lo dc)` on both ranks, `0` errors on both rank logs, settled idle power `13.08 W` / `16.02 W`, watchdog active, zero stray `/tmp` flags | `sched_policy_test`, `tp_executor_test`, `hy4_ops_test` (`HY4_OPS_OK`), `hy4_vision_check` (`0-bit diff`) and the Step 29 scheduler tests all PASS |

**Escape hatches**: `HY4_NO_STEP29`, `HY4_NO_STEP29_MIXED_SPEC`, `HY4_NO_STEP29_MIXED_SCHED`, `HY4_NO_STEP29_SWA_TRIM`, `HY4_NO_STEP29_PERSIST`, `HY4_NO_STEP29_FUSED_TREE`, `HY4_NO_STEP29_VIT_V5` (plus the matching `/tmp/hy4-no-step29*` sentinel files, and the live overrides `/tmp/hy4-mixed-rider-k`, `/tmp/hy4-mixed-decode-rounds`, `/tmp/hy4-persist-yield-ms`, `/tmp/hy4-prefill-slice`).

---

## 22. Step 30 (`v0.8.0` · `b83-step30`): 96-Row `UseArF16` Verify Cap, `Bf16GemmWmmaHy4V2` Fused-Epilogue ViT GEMM, `hy4_head_top4` + Physics-Tightened Sampled Top-4 Tree, and Two Honest Opt-In Rollbacks

Step 30 spends its budget on four independent places where a silent precision fallback, a launch boundary, or an unfalsified assumption was still costing time. Two tracks ship **default ON** and stay 100% bit-exact; two ship **default OFF** behind the honesty gate because their same-boot ABBA numbers came in negative. Nothing in Steps 1–29 is replaced.

### 22.1 Track Architecture Overview (`v0.8.0`, 100% Mathematically Lossless)

| Track | Default | Surface | Core Change | Verified Outcome |
|---|---|---|---|---|
| **1A — `UseArF16` 96-row verify cap** | **ON** | [`engine.cpp`](../../src/models/hy4_flash/engine.cpp) (`UseArF16()`) | `kArAttnOut` / `kArLatent` caps raised strictly `64 * hidden -> 96 * hidden` | `conc 12` **`+8.1%`** (`253.6 -> 274.2 tok/s`); canonical `4K-64` / `4K-256` hashes 100% bit-exact; zero extra RAM/VRAM |
| **1B — DFly2 `Q4_K` backbone mirrors** | OFF (`HY4_DFLY_Q4K=1`) | drafter weight load + TP2 slices | online `Q8_0 -> Q4_K` quantization of the 5 dense backbone layers (`434.5 MiB/rank`) | `code 512` `+0.9%` but `story 512` **`-1.7%`**, `4K code 256` **`-3.9%`**, `conc 12` **`-3.1%`** -> falsified assumption #16 |
| **2 — `hy4_head_top4` + tightened sampled tree** | **ON** | [`hy4_f16_mm.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp), [`hy4_ops.hpp`](../../src/models/hy4_flash/kernels/rocm/hy4_ops.hpp), [`engine.cpp`](../../src/models/hy4_flash/engine.cpp), [`runner.cpp`](../../src/models/hy4_flash/runner.cpp) | new zero-spill `hy4_head_top4` + `TIGHT_1.0` sampled tree (`max_nodes=5`, `max_frontier=4`, `k=3`) | `temp=0.7` **`+1.7%`**, `temp=0.9` **`+1.0%`**; the 512-expert roofline explains why wider trees stay flat |
| **3 — XDNA2 NPU Arena-2 (`207` ops)** | OFF (`HY4_STEP30_NPU_ARENA2=1`) | [`hy4_npu.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_npu.hip.cpp), [`npu_offload.*`](../../src/models/hy4_flash/npu_offload.cpp) | second `1,296.00 MiB` weight BO + two zero-spill epilogue kernels | every offloaded op loses to GPU overlap (`-6.7%..-15.9%`); keeping it default **OFF** saves `1,296 MiB/rank` (`2.53 GiB` total) host RAM and `~290 ms` upload -> falsified assumption #17 |
| **4 — `Bf16GemmWmmaHy4V2`** | **ON** | [`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip) | `128×128×32` register-prefetch GEMM + 6 fused epilogues | `rocprofv3` GEMM+EPI **`-25.7%`**, all sizes `0-bit diff`, live TP2 `2048²` `-72.7 ms` / `3072²` `-89.4 ms` |

### 22.2 Track 1A — `UseArF16` 96-Row Verify Cap (Default ON, [`engine.cpp`](../../src/models/hy4_flash/engine.cpp))

1. **The bug**: `UseArF16()` still capped `kArAttnOut` at `64 * 3072` and `kArLatent` at `64 * 1536` — leftovers from the old `kMaxVerifyRows = 64`. Step 27 widened verify to `96` rows, so a `C = 12` batch decode verifying rows `65..96` silently fell back to the FP32 AllReduce, paying a full FP32 staging pass for the top third of every verify batch.
2. **The exact hash boundary**: naively widening to `T = 255` shifted the canonical `4K-256` greedy hash (`bde5b43a5e7985b2 -> 08966225a139f205`), because that prompt's trailing chunk is `T = 254` (`2048 + 2048 + 254`) and flipped from FP32 to FP16 AllReduce. That is a legal but *observable* numerics rebase, which the release gate forbids.
3. **The exact fix**: raise the cap strictly from `64 * hidden` to `96 * hidden` (`96 * 3072` for `kArAttnOut`, `96 * 1536` for `kArLatent`, matching `kMaxVerifyRows = 96`). `T = 97..255` prefill tails stay on FP32 and `T <= 10` is untouched, so the numerics tree is byte-identical wherever it was before.
4. **Same-boot ABBA** (clean no-corpus `12×0` 256-token `code`):

| Config | Run 1 | Run 2 | Mean | Wall | Delta |
|---|---:|---:|---:|---:|---:|
| OFF (`/tmp/hy4-no-step30-ar-f16`) | `254.8 tok/s` | `252.3 tok/s` | `253.6 tok/s` | `12.12 s` | — |
| **ON (default)** | **`274.2 tok/s`** | — | **`274.2 tok/s`** | **`11.20 s`** | **`+8.1%` / `+20.6 tok/s`** |

5. **Correctness**: canonical `4K-64` (`6f6094b2c58153a6`) and `4K-256` (`bde5b43a5e7985b2`) remain **100% bit-exact**, and the change costs **zero** extra RAM/VRAM (it only widens two booleans' decision boundary).

### 22.3 Track 4 — `Bf16GemmWmmaHy4V2` Register Prefetch + 6 Fused Epilogues (Default ON, [`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip))

1. **`Bf16GemmWmmaHy4V2<VitGemmEpilogue>`**: a new `128×128×32`, 8-wave GEMM with `LDS = 20,480 B` that peels the last K-tile into registers (K-prefetch) and carries **zero conditional barriers**, templated over six epilogues so the projection finishes in the same kernel launch:
   - `kPlainF32` (0) — plain GEMM.
   - `kBiasGeluBf16` (1) — `ffn_up` bias + GELU, BF16 out.
   - `kBiasBf16` (2) — bias only, BF16 out.
   - `kBiasResidualF32` (3) — single-GPU `attn_out` / `ffn_down` bias + residual in FP32.
   - `kInt8Group64` (4) — a **width-16 butterfly** reduction that writes the `1,232 B` TP2 INT8 AllReduce packet directly, with **no round trip through F32 global memory**.
   - `kBiasErfGeluBf16` (5) — exact erf-GELU for the `mm.0` projector.
2. **V1 stays byte-identical as the fallback**: `Bf16GemmWmmaHy4`, `ActivateHy4`, `BiasResidualHy4` and `PackF32ToInt8Group64Hy4` are untouched and reachable behind `HY4_NO_STEP30_VIT_GEMM` / `/tmp/hy4-no-step30-vit-gemm`; `use_gemm_v2` is added to `EmbeddingCacheKey` so a toggle flip can never serve a stale embedding.
3. **ELF zero-spill audit (`gfx1151`)**: epilogue modes `0, 1, 2, 3, 5` all sit at **`VGPR=156, LDS=20,480 B, PRIV=0, VSP=0, SSP=0`**; mode `4` (`kInt8Group64`) at **`VGPR=180, LDS=20,480 B, PRIV=0, VSP=0, SSP=0`**.
4. **Parity (`hy4_vision_check`, V2 vs V1)**: `992²` (`3,047,424` floats), `1024²` (`3,244,032` floats) and `2048²` (`12,779,520` floats) all report **`bit_diffs=0, max_abs=0.000e+00, cos=1.000000000`**.
5. **Single-GPU `rocprofv3` at `2048²`**:

| Stage | V1 | **V2** | Delta |
|---|---:|---:|---:|
| GEMM | `558.55 ms` | **`500.66 ms`** | — |
| EPI (`ActivateHy4 62.70` + `BiasResidualHy4 52.45`) | `115.15 ms` | **`0.00 ms`** (fused) | — |
| **GEMM + EPI** | **`673.70 ms`** | **`500.66 ms`** | **`-173.04 ms` / `-25.7%`** |
| Total ViT | `2,179.18 ms` | **`1,995.21 ms`** | **`-183.97 ms` / `-8.4%`** |

6. **Live TP2 same-boot ABBA** (cold unique-shade PNG, CPU `queue_ms` subtracted):

| Workload | V1 | **V2** | Delta |
|---|---:|---:|---:|
| `2048²` | `4,215.7 ms` | **`4,143.0 ms`** | **`-72.7 ms`** |
| `3072²` | `11,563.8 ms` | **`11,474.4 ms`** | **`-89.4 ms`** (`11,309.8 ms` / `831.2 tok/s` on the Gate 1 cold run, vs `v0.7.0`'s `11,778.0 ms`) |

### 22.4 Track 2 — `hy4_head_top4` + Physics-Tightened Sampled Top-4 Tree (Default ON)

1. **`hy4_head_top4` ships zero-spill** (`hy4_f16_mm.hip.cpp`, `hy4_ops.hpp`, `engine.cpp`, `runner.cpp`, `hy4_ops_test.hip`): `head_top4_q4k_gemv_kernel<1,2,4,6>` at `VGPR=50..76`, `head_top4_bf16_wmma_kernel` / `head_top4_quant_wmma_kernel` at `VGPR=89..129`, and a `head_top4_reduce_kernel` built as a **4-step branchless swap network** at `VGPR=32, LDS=8,192 B`. All `10/10` audit entries report `PRIV=0 / VSP=0 / SSP=0`, and `TestStep30HeadTop4` returns `HY4_OPS_OK`.
2. **Strictly gated on sampled decode**: the kernel is entered only when `uses_random_sampling() && cfg.constraint == nullptr`, agreed across TP2 through `SyncRank0Flag`. Greedy and grammar-constrained cycles never enter it, so they pay **zero** extra RDMA and see **zero** hash impact.
3. **The 512-expert roofline discovery that killed wide trees**: a wide `N = 16, K = 6` sampled tree raised accepted tokens `+17% .. +65%` and cut rounds `-11% .. -21%`, yet throughput stayed flat (`32.6 -> 31.4 tok/s`). The reason is per-row expert activation: each extra verify row pulls `~7.5` new routed experts × `41` layers × `3.98 MB` = **`+1.22 GB` of LPDDR5X reads per row**, i.e. **`+5.5 ms/row`**.

| Verify rows | `T=2` | `T=4` | `T=6` | `T=16` |
|---|---:|---:|---:|---:|
| Step cost | `35.3 ms` | `45.2 ms` | `52.0 ms` | `58.5 ms` |

   Breaking even therefore needs a marginal hit probability **`> ~0.18` per node** — which real sampled traffic does not deliver.
4. **`TIGHT_1.0`, the physics-tightened default**: `max_nodes=5`, `max_frontier=4`, `k=3`, `root_max_gap=1.0`, `branch_max_gap=1.2`, `branch_min_accept=0.22`, `min_accept=0.32`, all live-tunable through `/tmp/hy4-sampled-{max-nodes,max-frontier,k,root-gap,branch-gap,min-accept}`.
5. **Same-boot no-corpus ABBA** (4 prompts, identical seeds):

| Sampler config | Tree OFF | **Step 30 default** | Delta |
|---|---:|---:|---:|
| `temp=0.7, top_p=0.95` | `31.82 tok/s` | **`32.35 tok/s`** | **`+1.7%`** |
| `temp=0.9, top_p=0.95` | `30.94 tok/s` | **`31.24 tok/s`** | **`+1.0%`** |

   Zero extra memory: the tree only changes draft shape, never a buffer size.

### 22.5 Track 1B — DFly2 5-Layer Backbone `Q4_K` Mirrors (Default OFF, Opt-In `HY4_DFLY_Q4K=1` — Falsified Assumption #16)

1. **What was built**: online quantization of DFly2's five dense backbone layers (`gate / o / ffn_gate / ffn_up / ffn_down`, plus the TP2 slices) into `Q4_K`, `434.5 MiB/rank`, with the `Q8_0` originals retained in place so every ABBA run is same-boot and needs no reload.
2. **It is lossless at the target level**: canonical `4K-64` / `4K-256` hashes are preserved — the drafter only proposes, and the exact greedy verifier still decides.
3. **It is still a net loss**:

| Workload | `Q8_0` backbone | **`Q4_K` backbone** | Delta |
|---|---:|---:|---:|
| single-stream `code 512` | `57.51 tok/s` | **`58.04 tok/s`** | **`+0.9%`** |
| single-stream `story 512` | `31.49 tok/s` | `30.96 tok/s` | **`-1.7%`** |
| `4K code 256` | `63.56 tok/s` | `61.08 tok/s` | **`-3.9%`** |
| `conc 12` (vs Track 1A ON) | `274.2 tok/s` | `265.7 tok/s` | **`-3.1%`** |

4. **Root cause**: `Q4_K` quantization noise slightly reduces draft acceptance, and the drafter runs at `T <= 8` where it is weight-bandwidth bound *but* the verifier is the thing that pays — losing acceptance converts a cheap draft step into an expensive verify row. Hence **default OFF**, opt-in `HY4_DFLY_Q4K=1` (override `/tmp/hy4-no-step30-dfly-q4k`).

### 22.6 Track 3 — XDNA2 NPU Arena-2 (`207` Ops, `1,296 MiB`; Default OFF, Opt-In `HY4_STEP30_NPU_ARENA2=1` — Falsified Assumption #17)

1. **What was built**: a clean second `<= 2 GiB` weight BO (`arena2_`, `1,296.00 MiB`) holding `207` operations (`shexp`, `routed_up`, `wq_a`, `wq_b`), uploaded in `286.9–299.0 ms` on both NPUs with `0` errors, plus two zero-spill epilogue kernels: `hy4_npu_swiglu_epilogue_f16` (`VGPR=66, PRIV=0`) and `hy4_npu_linear_add_epilogue_f32` (`VGPR=22, PRIV=0`).
2. **Same-boot `16K` cold prefill ABBA** (`17,882` tokens):

| Config | Throughput | Delta | Note |
|---|---:|---:|---|
| `ARENA0_BASE` | `1,504.3 / 1,504.0 tok/s` (`11.888 s`) | — | thermal steady state `12.008 s` (`1,489.2 tok/s`) |
| **`SHEXP_ONLY`** | `1,515.7 tok/s` | **`+0.77%`** (first pass) | thermal steady state across caps `512..2048`: `11.991–12.038 s` (`0.0% .. +0.8%` net) |
| `ROUTED_UP_ONLY` | `1,264.8 tok/s` | **`-15.9%`** | GPU stalls waiting on the NPU after MoE |
| `WQA_ONLY` | `1,356.8 tok/s` | **`-9.8%`** | **also shifts the canonical `4K-64` / `4K-256` hashes** (BFP16 Q-RoPE sensitivity) |
| `WQB_ONLY` | `1,403.0 tok/s` | **`-6.7%`** | stalls |
| `ARENA2_ALL` | `1,328.9 tok/s` | **`-11.7%`** | all four op groups |

3. **Why it cannot win**: the GPU already hides `shared_expert` behind `kArLatent` RDMA, `shexp_dn` then waits on the NPU after MoE, and the NPU and GPU share the same `120 W` PPT socket budget — moving work sideways does not create socket headroom.
4. **Kept default OFF (clean opt-in)**: leaving Arena-2 off saves `1,296 MiB/rank` (**`2.53 GiB`** total) of host RAM and skips `~290 ms` of first-chunk upload latency while keeping Arena-0 (`2,045 MiB`, 88 ops) untouched. Opt in via `HY4_STEP30_NPU_ARENA2=1`, with per-op `/tmp/hy4-no-step30-npu{,-shexp,-routed-up,-wqa,-wqb}` and `/tmp/hy4-npu-{shexp,routed-up,wqa,wqb}-max-rows`.

### 22.7 `gfx1151` ELF Audit — `19 / 19` New Kernels at `PRIV=0, VSP=0, SSP=0`

| Kernel family | Variants | VGPR | LDS | Spill |
|---|---|---:|---:|---|
| `Bf16GemmWmmaHy4V2` | `6 / 6` epilogue modes | `156` (modes `0,1,2,3,5`) / `180` (mode `4`) | `20,480 B` | `PRIV=0, VSP=0, SSP=0` |
| `hy4_npu_swiglu_epilogue_f16_kernel` | `1 / 1` | `66` | `0` | `PRIV=0, VSP=0, SSP=0` |
| `hy4_npu_linear_add_epilogue_f32_kernel` | `2 / 2` | `22` | `0` | `PRIV=0, VSP=0, SSP=0` |
| `head_top4_reduce_kernel` | `1 / 1` | `32` | `8,192 B` | `PRIV=0, VSP=0, SSP=0` |
| `head_top4_q4k_gemv_kernel<1,2,4,6>` | `4 / 4` | `50..76` | `128..768 B` | `PRIV=0, VSP=0, SSP=0` |
| `head_top4_bf16_wmma_kernel` / `head_top4_quant_wmma_kernel` | `5 / 5` | `89..129` | `4,608 B` | `PRIV=0, VSP=0, SSP=0` |

### 22.8 `v0.8.0` Five-Gate Summary (`b83-step30`)

| Gate | `v0.8.0` Result | Notes |
|---|---|---|
| **Gate 1 — quality & hashes** | **100% bit-exact**: `4K-64` = `6f6094b2c58153a6` (cold `55.0 tok/s`), `4K-256` = `bde5b43a5e7985b2` (cold `76.4 tok/s`, `ttft = 2.823 s`); `verify-harness-b7.py` **`48/49 PASS` in `55.5 s`** | `19/19` multimodal PASS, essay `164.07 tok/s`, `0` regressions; the single miss is the same pre-existing thinking-length truncation as `v0.7.0`; existing `layout 7` disk checkpoints restore with zero invalidation (`11,430` tok in `48.7 ms`, `TTFT = 52.0 ms`) |
| **Gate 2 — cold prefill** | `16K` (`17,882` tok) **`1,534.3 tok/s`** (`ttft = 11.655 s`) | new high vs `v0.7.0`'s `1,498.7 tok/s` |
| **Gate 3 — decode & concurrency** | `1×0 code 512` **`59.9 tok/s`**, `1×0 story 512` **`31.6 tok/s`**, `conc 12` **`299.3 tok/s`** (`25.2`/stream, `ttft_max = 0.64 s`); sampled `temp=0.7` **`32.35 tok/s`** (`+1.7%`), `temp=0.9` **`31.24 tok/s`** (`+1.0%`) | clean no-corpus ABBA carries Track 1A **`+8.1%`** (`253.6 -> 274.2 tok/s`) |
| **Gate 4 — vision** | `1024²` / `2048²` / `3072²` all PASS with `0-bit` diff (V2 vs V1); live TP2 ABBA `2048²` `-72.7 ms`, `3072²` `-89.4 ms`; Gate 1 cold `3072²` **`11,309.8 ms`** / `831.2 tok/s` | vs `v0.7.0`'s `11,778.0 ms` |
| **Gate 5 — stability** | Cold boot `READY 72 s`, `Locked: 147456 kB × 2` on both ranks, `0` errors in both rank logs, `hy4_ops_test` (`HY4_OPS_OK`) and `hy4_vision_check` (`0-bit diff`) PASS | zero stray `/tmp/hy4-no-*` flags |

**Escape hatches (default-ON tracks)**: `HY4_NO_STEP30`, `HY4_NO_STEP30_AR_F16`, `HY4_NO_STEP30_SAMPLED_TREE`, `HY4_NO_STEP30_VIT_GEMM` (plus the matching `/tmp/hy4-no-step30`, `/tmp/hy4-no-step30-ar-f16`, `/tmp/hy4-no-step30-sampled-tree`, `/tmp/hy4-no-step30-vit-gemm` sentinels), and the live sampled-tree tunables `/tmp/hy4-sampled-{max-nodes,max-frontier,k,root-gap,branch-gap,min-accept}`.

**Opt-in toggles (default OFF under the honesty gate)**: `HY4_DFLY_Q4K=1` (override `/tmp/hy4-no-step30-dfly-q4k`) and `HY4_STEP30_NPU_ARENA2=1` (per-op `/tmp/hy4-no-step30-npu{,-shexp,-routed-up,-wqa,-wqb}` and `/tmp/hy4-npu-{shexp,routed-up,wqa,wqb}-max-rows`).

---

## 23. Steps 31–35 (`v0.9.0` · `b89-step35`): Mid-T Cliff Closure, Zero-Split In-Pass Checkpoints, Sampled Mixed Riders, Multimodal Post-Image Speculation & Zero-Page-Cache O_DIRECT + io_uring L2 NVMe Restore

Steps 31–35 (`b85-step31` through `b89-step35`) close every remaining mid-`T` dispatch cliff, replace split prefill checkpoint capture with in-pass grid capture, bring sampled and grammar-constrained decoders into the mixed-pass rider path, unlock tree/PLD speculation after vision tokens, and rebuild L2 NVMe restore around zero-page-cache `O_DIRECT + io_uring`. Steps 1–30 remain intact; every default-ON track is 100% bit-exact on the canonical greedy hashes.

### 23.1 Track Architecture Overview (`v0.9.0`, 100% Mathematically Lossless)

| Step | Default | Surface | Core Change | Verified Outcome |
|---|---|---|---|---|
| **31 (`b85-step31`)** | **ON** | mid-`T` dispatch (`engine.cpp`, `hy4_ops.hpp`), [`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip) | FP16 heads + WMMA `wv_b` widened to `T <= 127`; fused iHC to `T <= 96`; `dense_f16` `m3/w3` triple to `T <= 96` + `wq_b` pair to `T <= 128`; `VitGemmEpilogue::kQkvSplitBf16` fused into `Bf16GemmWmmaHy4V2` | mid-`T` up to **`+4.0%`**; `QkvSplitHy4` `54` standalone launches eliminated, **`-29.74 ms` (`-5.4%`)** `rocprofv3` and **`-70.8 ms`** live TP2 `2048²` |
| **32 (`b86-step32`)** | **ON** (SWA multi opt-in OFF) | FIFO TP2 checkpoint capture (`engine.cpp`), [`hy4_mla_fused.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_fused.hip.cpp) | zero-split in-pass grid checkpoints (`kPrefillThrough` / `kBeginInPassCapture` / `kEndInPassCapture`); full zero-spill `MlaPrefillFastKernel` dispatch closure | TTFT **`-14.7%`** / **`-12.0%`** (`+17.1%` / `+13.3%` prefill), `100%` bit-exact restore; sparse MLA **`-28.0% .. -30.7%`**, `kMulti` SWA **`-13.2%`** |
| **33 (`b87-step33`)** | **ON** (two opt-ins OFF) | mixed riders (scheduler/runner), `component_text_cache.cpp`, `hy4_indexer.hip.cpp`, `hy4_router.hip.cpp`, MoE prep | sampled/constrained decoders ride `PrefillBesideDecode`; `WarmDisk` `HostAvailableBytes` + hot L1 RAM promotion; zero-spill `prune_exact_occ_kernel` and 33-stride `router_topk_lds_kernel` | active decode **`+5.6%`** (`34.1 -> 36.0 tok/s`), `max_itl` **`-6.2%`**; RAM hit `7.7–11.8 ms` vs `35–125 ms`; prefill peak **`1,566.6 tok/s`** |
| **34 (`b88-step34`)** | **ON** (subset head GEMM opt-in OFF) | multimodal speculation, `hy4_layer.hip.cpp` vocab helpers, output head, CLI/serve queues & L1 lending | post-image `PostImageTreeSafe` + `rope_delta` commit pooling + image-span PLD boundary; 64-row ViT slice yield; zero-spill gather/scatter/stitch; `SetNextVerifyLogitRows`; auto-scaled queues and `24 GiB/rank` lending | `MM_TREE` corpus-warm **`+79.5%`** (`39.5 -> 70.9 tok/s`), `MM_CODE` **`+6.4%`** `0`-bit diff; active worst ITL **`-10.5%`**; `0` HTTP `503`; `+50%` L1 RAM |
| **35 (`b89-step35`)** | **ON** | [`direct_io.hpp`](../../src/core/platform/direct_io.hpp), [`fs.hpp`](../../src/core/platform/fs.hpp), `src/cache/disk.*`, `src/cache/streaming.cpp`, `tp_peer_store.*`, `tp_executor.*` | `O_DIRECT + io_uring` registered fixed-buffer I/O (`DirectIoRing`), 36,864 B DMA alignment, `.bin`/`.tps` compatibility, Rank 1 `8 × 4 MiB` parallel prefetch + 4-deep SDMA pipeline | cold L2 restore **`749.29 -> 293.48 ms`** (**`2.55×`** / `-60.8%`), page cache **`1,250.11 -> 0.00 MiB`**, `0`-bit greedy parity |

### 23.2 Step 31 (`b85-step31`) — Mid-`T` Lossless Dispatch Cliffs & Fused ViT `kQkvSplitBf16`

1. **Mid-`T` lossless cliffs closed**: FP16 attention heads and WMMA `wv_b` widen from `T <= 64` to `T <= 127`, buying **`+4.0%`** on `conc 12` `K=6` `T=84`; fused iHC norm/step widens from `T <= 48` to `T <= 96` (**`+1.4%`** at `T=84`); and `dense_f16_kernel` extends the `m3/w3` triple to `T <= 96` plus the `wq_b` pair to `T <= 128` (`24/24` instantiations `PRIV=0`, **`+0.5%`**).
2. **Fused ViT QKV split epilogue**: `VitGemmEpilogue::kQkvSplitBf16` added to `Bf16GemmWmmaHy4V2` (`VGPR=205`, `LDS=20,480 B`, `PRIV=0`, **`0`-bit diff**) absorbs the split directly into the GEMM epilogue, eliminating all **`54`** standalone `QkvSplitHy4` launches per TP2 ViT pass. That measures **`-29.74 ms` / `-5.4%`** on `rocprofv3` `2048²` GEMM+QKV and **`-70.8 ms`** on live TP2 `2048²`.
3. **Honesty Gate opt-ins (default OFF)**: `HY4_STEP31_{MOE,SWIGLU,DFLY_CORR,HEAD,VIT_LN,VIT_MERGER,VIT_V6}=1`; escape hatches `HY4_NO_STEP31*` and `/tmp/hy4-no-step31*`.

| Step 31 ABBA Workload | Baseline | **Step 31** | Delta |
|---|---:|---:|---:|
| `conc 12` `K=6` `T=84` decode | `T <= 64` dispatch | **`T <= 127` dispatch** | **`+4.0%`** |
| Fused iHC at `T=84` | `T <= 48` dispatch | **`T <= 96` dispatch** | **`+1.4%`** |
| `dense_f16_kernel` mid-`T` | pair-only / `T <= 64` | **`m3/w3` `<=96`, `wq_b` pair `<=128`** | **`+0.5%`** (`24/24` `PRIV=0`) |
| `rocprofv3` `2048²` GEMM+QKV | `54` `QkvSplitHy4` launches | **`kQkvSplitBf16` fused** | **`-29.74 ms` / `-5.4%`** |
| Live TP2 `2048²` ViT | standalone `QkvSplitHy4` | **`kQkvSplitBf16` fused** | **`-70.8 ms`** |

### 23.3 Step 32 (`b86-step32`) — Zero-Split In-Pass Checkpoints & Full Zero-Spill `MlaPrefillFastKernel` Coverage

1. **Track 1 — zero-split in-pass checkpoints**: new FIFO TP2 ops `kPrefillThrough`, `kBeginInPassCapture` and `kEndInPassCapture` capture intermediate grid checkpoints inside one unsplit 42-layer prefill pass (shared SP2 multi-row HC broadcast + dense/sparse DFly tap capture + ring preflight). Same-boot ABBA shows **`-14.7%` TTFT (`+17.1%` prefill: `1,100.8 -> 1,288.6 tok/s`)** at `~1,400` tok and **`-12.0%` TTFT (`+13.3%`: `1,260.2 -> 1,427.8 tok/s`)** at `~2,940` tok, with **`100%` bit-exact restore** on dense and sparse boundaries.
2. **Track 2A — `MLA_FAST` closure**: all remaining `heads=16` MLA regimes (`T >= 1`, single and multi) and `kMulti` `heads=32` SWA (`T >= 65`) now route to the zero-spill `MlaPrefillFastKernel` (`VGPR=167..174`, **`42/42` `PRIV=0`**). Direct GPU ABBA: `pf=72` sparse MLA **`-30.7%`** (`-3.03 ms`), `conc 12` `T=84` sparse MLA **`-28.0%`** (`-4.37 ms`) plus `kMulti` SWA **`-13.2%`** (`-0.35 ms`, **`-4.72 ms/step`** combined), and `T=420` MLA **`-17.3%`** (`-0.95 ms`).
3. **Honesty Gate opt-in (default OFF — Falsified Assumption #18)**: `HY4_STEP32_SWA_MULTI=1` uses `SwaPrefill64Kernel<*, true>` (`VGPR=183`, `LDS=55,552 B`, `PRIV=0`), whose `> 32 KiB` LDS caps occupancy at `1 WG/WGP` and runs **`+26.9%` slower** than `MlaPrefillFastKernel` at `T=3,600` (`6.04` vs `4.76 ms`). Escape hatches: `HY4_NO_STEP32`, `HY4_NO_STEP32_INPASS`, `HY4_NO_STEP32_MLA_FAST`.

| Step 32 ABBA Workload | Baseline | **Step 32** | Delta |
|---|---:|---:|---:|
| Zero-split checkpoint TTFT (`~1,400` tok) | split prefill | **in-pass capture** | **`-14.7%`** (`+17.1%` prefill: `1,100.8 -> 1,288.6 tok/s`) |
| Zero-split checkpoint TTFT (`~2,940` tok) | split prefill | **in-pass capture** | **`-12.0%`** (`+13.3%`: `1,260.2 -> 1,427.8 tok/s`) |
| `pf=72` sparse MLA | `MlaPrefillKernel` | **`MlaPrefillFastKernel`** | **`-30.7%`** (`-3.03 ms`) |
| `conc 12` `T=84` sparse MLA + `kMulti` SWA | separate kernels | **`MlaPrefillFastKernel`** | **`-28.0%`** (`-4.37 ms`) + **`-13.2%`** (`-0.35 ms`) = **`-4.72 ms/step`** |
| `T=420` MLA | `MlaPrefillKernel` | **`MlaPrefillFastKernel`** | **`-17.3%`** (`-0.95 ms`) |
| Opt-in `SwaPrefill64Kernel<*, true>` at `T=3,600` | `4.76 ms` | `6.04 ms` | **`+26.9%` slower** (#18, default OFF) |

### 23.4 Step 33 (`b87-step33`) — Sampled/Constrained Mixed Riders, Hot Disk-to-RAM Promotion & Zero-Spill `prune_exact_occ` / `router_topk_lds`

1. **Track 1A — sampled and grammar-constrained mixed riders**: sampled and grammar-constrained decoders now ride `PrefillBesideDecode[Through]` (`0% -> 100%` mixed-pass eligibility). Sampled default `k=0` lifts active decode **`34.1 -> 36.0 tok/s` (`+5.6%`)** and cuts `max_itl` **`706 -> 662 ms` (`-6.2%`)** while greedy riders keep `k=5`; the path is hardened for mixed-exception TP2 digest symmetry and stopped-state `ChooseGreedy`.
2. **Track 1B — `WarmDisk` hot promotion**: `WarmDisk` queries `HostAvailableBytes` (`0.68–2.0 ms`) and promotes disk-restored hot checkpoints into L1 RAM without disk re-queue (`0.79–1.7 ms`, `run_copies` yielding), cutting subsequent turns from `35–125 ms` NVMe restore to **`7.7–11.8 ms` RAM hit**.
3. **Track 2A & 3B — zero-spill kernels**: fused single-launch MoE prep at `T <= 128` (`pf~86` **`-1.79%`**, `257.29 -> 252.69 ms`); zero-spill `prune_exact_occ_kernel` (`kGroup=4`, `VGPR 254 -> 189`, `LDS 32 -> 16 KiB`, `launch_bounds(128, 8)`, **`69/69` `PRIV=0`**) and 33-stride padded `router_topk_lds_kernel` (`PRIV 144 -> 0`, `VGPR=16`, `LDS=24 KiB`, **`5/5` `PRIV=0`**), both **`0`-bit diff**. `16K` cold prefill peaked at **`1,566.6 tok/s`**.
4. **Honesty Gate opt-ins (default OFF)**: `HY4_STEP33_MOE_SMALL=1`, `HY4_STEP33_BATCH_SAMPLED_TREE=1`; escape hatches `HY4_NO_STEP33*`.

| Step 33 ABBA Workload | Baseline | **Step 33** | Delta |
|---|---:|---:|---:|
| Active decode with sampled/constrained mixed riders | `34.1 tok/s`, `max_itl 706 ms` | **`36.0 tok/s`, `max_itl 662 ms`** | **`+5.6%` decode / `-6.2%` ITL** (`0% -> 100%` eligibility) |
| Warm turn after disk restore | `35–125 ms` NVMe restore | **`7.7–11.8 ms` L1 RAM hit** | hot promotion via `HostAvailableBytes` |
| Fused MoE prep `T <= 128` (`pf~86`) | `257.29 ms` | **`252.69 ms`** | **`-1.79%`** |
| `prune_exact_occ_kernel` | `VGPR=254`, `LDS=32 KiB` | **`VGPR=189`, `LDS=16 KiB`** | `launch_bounds(128, 8)`, **`69/69` `PRIV=0`**, `0`-bit diff |
| `router_topk_lds_kernel` | `PRIV=144` | **`PRIV=0`, `VGPR=16`, `LDS=24 KiB`** | 33-stride padded, **`5/5` `PRIV=0`**, `0`-bit diff |
| `16K` cold prefill (Track 2A/3B) | prior peak `1,533.8 tok/s` | **`1,566.6 tok/s`** | new peak |

### 23.5 Step 34 (`b88-step34`) — Post-Image Multimodal Tree+PLD `+79.5%`, ViT 64-Row Yield, TP2 Half-Vocab Stitch + Subset Verify Logits & Queue/L1 Lending

1. **Track 1B — multimodal post-image speculation**: `PostImageTreeSafe` with `rope_delta` shifted 1D commit pooling, an image-span `-1` PLD boundary, and immediate post-injection `vision_prompt` release unlock 16-node Tree speculation, batch micro-tree, and PLD after vision tokens. Measured: `MM_CODE` (`image + 256`-tok greedy code) **`85.4 -> 90.9 tok/s` (`+6.4%`, `0`-bit diff)**, `MM_TREE` cold **`39.5 -> 43.6 tok/s` (`+10.4%`)**, corpus-warm **`39.5 -> 70.9 tok/s` (`+79.5%` / `1.79×`)**, and 4-stream `MM_BATCH_C4` **`101.1 -> 107.7 tok/s` (`+6.5%`)**.
2. **Track 1A — ViT 64-row slice yield**: `FirstUnencodedImageOffsetInSpan` yields a prefix-aware `<= 64`-token ViT slice beside active decoders, cutting active text `worst_itl` **`862.1 -> 771.2 ms` (`-10.5%` / `-90.9 ms`)** and lifting active decode **`41.8 -> 51.7 tok/s` (`+23.7%`)** when an uncached `768×768` image arrives.
3. **Tracks 2 & 3 — zero-spill row helpers and vocab head**: zero-spill `hy4_gather_rows_f32`, `hy4_scatter_rows_f32` and `hy4_stitch_tp2_vocab_f32` in `hy4_layer.hip.cpp` (`VGPR 9..20`, `PRIV=0`). At `M <= 4` rows the path runs the `197.2 MB` half-vocab GEMM with `StartSliced` (`CheckQueued` + `hy4_gate`) plus `hy4_stitch_tp2_vocab_f32`, halving wire bytes versus the `483.3 KB` zero-padded `AllReduce`; at `M > 4` it keeps a single `394.4 MB` head read with pinned subset D2H (`SetNextVerifyLogitRows`, **`-83%` D2H**). Also added: batched `OutputHeadBatch` and stack `std::array<TokenId, 20>` zero-alloc `CollectLogprobs` (`49.6 tok/s` at `top_logprobs=20`). Results: `6×` strict `json_schema` **`123.1 -> 124.8 tok/s` (`+1.4%`)**, `10 greedy + 2 json_schema` **`240.6 -> 241.6 tok/s`**. Two-stage GPU subset head GEMM (`HY4_STEP34_SUBSET_HEAD_GEMM=1`) reads `197.2 + 394.4 = 591.6 MB` at `M > 4`, **`36%` slower** than the single `394.4 MB` read -> **Falsified Assumption #19**, opt-in OFF.
4. **Track 4 — queues and symmetric L1 lending**: `--sessions > 8` auto-scales `max_pending = 2 * sessions` (`24`) and `max_connections = 44` (`C=36` and `48`-req bursts: **`0` HTTP `503`** vs `20`–`32` `503`s); explicit `16 GiB` `--cache-ram-bytes` symmetrically borrows idle `StateLedger` pages up to **`24.0 GiB/rank` (`+50%`)** on Rank 0 (`ComponentTextCache`) and Rank 1 (`TpPeerStore::Shed` + `set_shed` on-demand page return). Escape hatches: `HY4_NO_STEP34*`.

| Step 34 ABBA Workload | Baseline | **Step 34** | Delta |
|---|---:|---:|---:|
| `MM_CODE` (`image + 256`-tok greedy code) | `85.4 tok/s` | **`90.9 tok/s`** | **`+6.4%`**, `0`-bit diff |
| `MM_TREE` cold | `39.5 tok/s` | **`43.6 tok/s`** | **`+10.4%`** |
| `MM_TREE` corpus-warm | `39.5 tok/s` | **`70.9 tok/s`** | **`+79.5%` (`1.79×`)** |
| 4-stream `MM_BATCH_C4` | `101.1 tok/s` | **`107.7 tok/s`** | **`+6.5%`** |
| Active text `worst_itl` + decode beside uncached `768×768` | `862.1 ms`, `41.8 tok/s` | **`771.2 ms`, `51.7 tok/s`** | **`-10.5%` (`-90.9 ms`) / `+23.7%`** |
| `6×` strict `json_schema` | `123.1 tok/s` | **`124.8 tok/s`** | **`+1.4%`** (`-83%` D2H) |
| `10 greedy + 2 json_schema` | `240.6 tok/s` | **`241.6 tok/s`** | `+1.0 tok/s` |
| Opt-in two-stage subset head GEMM (`M > 4`) | `394.4 MB` single read | `591.6 MB` (`197.2 + 394.4`) | **`+36%` slower** (#19, default OFF) |
| `C=36` / `48`-req bursts (`--sessions > 8`) | `20–32` HTTP `503` | **`0` HTTP `503`** | `max_pending=24`, `max_connections=44` |
| L1 RAM lending (`16 GiB` `--cache-ram-bytes`) | `16.0 GiB/rank` | **`24.0 GiB/rank`** | **`+50%`** symmetric Rank 0 / Rank 1 lending |

### 23.6 Step 35 (`b89-step35`) — Zero-Page-Cache `O_DIRECT + io_uring` Fixed-Buffer L2 NVMe I/O & 8-Lane Pipelined Rank 1 Disk Restore

1. **Why zero-page-cache I/O**: inspired by MiniMax `MFlashKV` zero-copy NVMe DMA, adapted to Strix Halo unified LPDDR5X where page-cache double-buffering directly steals GTT/L1 RAM, while avoiding same-layer Indexer per-token NVMe decode.
2. **Platform layer**: [`direct_io.hpp`](../../src/core/platform/direct_io.hpp), [`direct_io_posix.cpp`](../../src/core/platform/direct_io_posix.cpp), [`direct_io_windows.cpp`](../../src/core/platform/direct_io_windows.cpp), [`fs.hpp`](../../src/core/platform/fs.hpp), [`fs_posix.cpp`](../../src/core/platform/fs_posix.cpp), [`fs_windows.cpp`](../../src/core/platform/fs_windows.cpp). Adds 4 KiB-aligned `OpenAtDirect` (two-step `O_CREAT|O_EXCL` + `fcntl(F_SETFL, O_DIRECT)`), a `DirectIoRing` that registers `hipHostMallocCoherent` pinned staging buffers with `IORING_REGISTER_BUFFERS` and submits `IORING_OP_READ_FIXED` / `WRITE_FIXED` across `<= 8 MiB` chunks, non-`EINTR` SQ/CQ error resync, `EINTR`-safe `Truncate`, and a runtime `EINVAL` buffered fallback.
3. **Rank 0**: tail zero-pad plus `ftruncate` preserves `100%` backward/forward `.bin` format compatibility with exact logical byte accounting; `std::lcm(row_bytes, 4096) = 36,864 B` piece alignment for `576`-byte MLA rows (`1,032,192 B` = `1,792` rows per `1 MiB` lane); skips the 16-thread `POSIX_FADV_WILLNEED` storm; persistent `RestoreReaderPool`.
4. **Rank 1**: single-DMA `[64B FileHeader | Payload]` `.tps` on `O_DIRECT + io_uring` plus `ftruncate`; `208,670` existing `.tps` entries / `67.38 GB` recovered in `1.85 s` with `discarded = 0`. Upgrades Rank 1 from a 1-thread serial `QD=1` restore to a lazy **`8 × 4 MiB` parallel `DirectIoRing` prefetch pool + 4-deep pipelined SDMA `CopyRowsIn`** (`noexcept` fallback + 1-stream livelock guard).
5. **Same-boot L2 NVMe cold-flash ABBA** (`--cache-ram-bytes off`, 12 slots flushed, `40,960` tok = `628.55 MiB`/rank = `1,257.10 MiB` / `1.32 GB` dual-rank, `0` pre-restore resident pages verified by `mincore`):

| Metric | Baseline (page-cache restore) | **Step 35 (`O_DIRECT + io_uring`)** | Delta |
|---|---:|---:|---:|
| `cache_restore_ms` | `749.29 ms` (`A1 775.65`, `A2 722.92`) | **`293.48 ms`** (`B1 268.51`, `B2 318.45`) | **`2.55×` faster / `-60.8%`** |
| Cluster aggregate throughput | `1.76 GB/s` | **`4.49 GB/s`** | `2.55×` |
| `24.6K` restore | — | **`169.24 ms`** | — |
| Post-restore OS page-cache pollution (`mincore`) | `1,250.11 MiB` (`100%` resident both ranks) | **`0.00 MiB`** (`0` pages, `0.0%` both ranks) | **zero page cache** |
| Greedy parity | — | **`0`-bit diff** | bit-exact |

6. **Escape hatches**: `HY4_NO_STEP35`, `HY4_NO_STEP35_DIRECT_IO`, `HY4_NO_STEP35_TP_LOAD` (plus `/tmp/hy4-no-step35*`).

### 23.7 `gfx1151` ELF Zero-Spill Audit for Steps 31–35

| Kernel family | Variants | VGPR | LDS | Spill |
|---|---|---:|---:|---|
| `Bf16GemmWmmaHy4V2<kQkvSplitBf16>` (Step 31) | `1 / 1` | **`205`** | `20,480 B` | `PRIV=0, VSP=0, SSP=0` |
| `dense_f16_kernel` mid-`T` triple/pair (Step 31) | `24 / 24` instantiations | — | — | `PRIV=0` |
| `MlaPrefillFastKernel` full dispatch closure (Step 32) | `42 / 42` | **`167..174`** | `10,240 B` | `PRIV=0` |
| `SwaPrefill64Kernel<*, true>` opt-in (Step 32, #18) | `2 / 2` | `183` | `55,552 B` | `PRIV=0` (1 WG/WGP) |
| `prune_exact_occ_kernel` (Step 33) | `69 / 69` | **`189`** (was `254`) | `16 KiB` (was `32 KiB`) | `PRIV=0` |
| `router_topk_lds_kernel` (Step 33) | `5 / 5` | **`16`** | `24 KiB` | **`PRIV=0`** (was `144`) |
| `hy4_gather_rows_f32` / `hy4_scatter_rows_f32` / `hy4_stitch_tp2_vocab_f32` (Step 34) | `3 / 3` | **`9..20`** | `0` | `PRIV=0` |
| Final active bundles (Step 35) | **`26` bundles** | — | — | **`100%` zero-spill (`PRIV=0/VSP=0/SSP=0`)** |

### 23.8 `v0.9.0` Five Production Gates (`b89-step35`)

| Gate | `v0.9.0` Result | Notes |
|---|---|---|
| **Gate 1 — `4K-64` greedy** | **`6f6094b2c58153a6`** (cold **`55.9 tok/s`**) | 100% bit-exact |
| **Gate 2 — `4K-256` greedy** | **`bde5b43a5e7985b2`** (cold **`78.0 tok/s`**, `ttft = 2.837 s`) | 100% bit-exact |
| **Gate 3 — `16K` cold prefill** | **`1,519.4`–`1,533.8 tok/s`** (`18,318` tok; `b87` peak **`1,566.6 tok/s`**); `16K` prefix restore `b387779a789c37fb` **`0`-bit diff** (`ttft = 31 ms`, `decode = 158.2 tok/s`) | Step 32/33 prefill and checkpoint gains hold |
| **Gate 4 — `verify-harness-b7.py`** | **`48/49 PASS` in `60.0 s`** | **`19/19`** multimodal PASS |
| **Gate 5 — health, ELF & unit suites** | `26` `gfx1151` bundles **`100%` zero-spill active kernels** (`PRIV=0/VSP=0/SSP=0`), **`8/8`** cache/platform/TP2 unit test suites PASS, **`VmLck = 721,932 kB`** & **`VmSwap = 0 kB`** on both ranks, **`0` server exceptions** | Step 35 page-cache-free restore, symmetric L1 lending |

**Escape hatches**: `HY4_NO_STEP31*`, `HY4_NO_STEP32`, `HY4_NO_STEP32_INPASS`, `HY4_NO_STEP32_MLA_FAST`, `HY4_NO_STEP33*`, `HY4_NO_STEP34*`, `HY4_NO_STEP35`, `HY4_NO_STEP35_DIRECT_IO`, `HY4_NO_STEP35_TP_LOAD` (plus matching `/tmp/hy4-no-step31*` .. `/tmp/hy4-no-step35*` sentinels). **Opt-in toggles (default OFF under the honesty gate)**: `HY4_STEP31_{MOE,SWIGLU,DFLY_CORR,HEAD,VIT_LN,VIT_MERGER,VIT_V6}=1`, `HY4_STEP32_SWA_MULTI=1`, `HY4_STEP33_MOE_SMALL=1`, `HY4_STEP33_BATCH_SAMPLED_TREE=1`, `HY4_STEP34_SUBSET_HEAD_GEMM=1`.

---

## 24. Steps 36–44: `Hy4.1-Flash`, `DFly2.1`, Online SAM, `16×1M` Zero-Copy Cache & `lcdb-v1.3` Release Verification

Steps 36–44 (`b90` through `b101-step44`) introduce the `Hy4.1-Flash` trunk + `DFly2.1` drafter, zero-DFly2 PLD pre-bypass, opt-in graph replay, an online windowed Suffix Automaton (`SessionSam`), native `1M` (`1,048,576`) context with a lendable `2 MiB` VMM `state_pages` L1 pool, default-ON lossless head screening and XOR-swizzled F16 MLA LDS, deterministic anti-jitter Greedy verification, token-healing byte-aligned PLD, and the Step 44 zero-copy `16×1M` cache plus thread-safe `Reset`/`Invalidate` isolation. Steps 1–35 remain intact; the default remains **lossless FP16 MLA KV (`layout 7`, `16×1M`)** and `HY4_KV_Q8` ships strictly opt-in.

### 24.1 Architecture Milestones (`Steps 36–44`, `b90`–`b101`)

| Step | Commit | Default | Surface | Core Change | Verified Outcome |
|---|---|---|---|---|---|
| **36** | `b90` / `b91` | ON (DFly2 graph opt-in) | PLD bypass, DFly2 replay | zero-DFly2 PLD pre-bypass with a `19`-float TP2 packet, env-symmetric `HasRankSymmetricSelfPld6` gate, `O(1)` newest-first lookup; opt-in DFly2 `hipGraph` replay (`96`-entry cache, buffer invalidation, atomic scratch ready flag) | shorter prefill/decode handoff; graph replay opt-in only |
| **37** | `b92` / `b93` | ON | `Hy4.1-Flash` + `DFly2.1` drafter | `tools/convert_dfly2_1.py`; intra-block causal block-8 MLA (`attn_causal`), fused `fuse012`, low-rank-128 Q8/BF16 `logit_correction` + `scale_and_conf` (`3,200`-dim confidence), compact batch `base_logits` | `DFly2.1` drafter replaces `DFly2` for `Hy4.1-Flash` |
| **38** | `b94` | ON (LC Q8 mirror ON) | draft batch graphs, Engram cache | `DflyDraftBatch` `B1/B2/B3` `hipGraph` (`512`-entry cache); auto-scaled `mlock`-ed Engram hot-row RAM cache (`HostAvailableBytes`: `6,672 MiB` / `67.1M` rows on `>= 96 GiB` hosts, `3,336 MiB` on `>= 64 GiB`, else `512 MiB`; `HY4_ENGRAM_CACHE_MB` override); default-ON `DFly2.1` Q8 LC mirror | lower draft launch overhead and hot Engram row residency |
| **39** | `b95` | ON (local DFly opt-in OFF) | online SAM, local draft | default-ON lazy `64`-probe-overflow `SessionSam` (`src/models/hy4_flash/suffix_automaton.hpp`, double-buffered `2 × 32,768 = 65,536`-token windowed online Suffix Automaton, `5,735` oracle checks, `~8.7 MiB` allocated when active, `0 B` idle); opt-in OFF after dual-APU ABBA: `HY4_STEP39_LOCAL_DFLY=1` (`-3.35%` single-APU Mode 2), `HY4_STEP39_LOCAL_SLOTS_ONLY=1` (`-2.69%`), `HY4_STEP39_MOE_PRUNE=1` (`-0.48%`), `HY4_STEP39_SAM_GRAFT=1` (`-0.06%`) | `+19.75%` on 80-record audit logs; local draft variants falsified |
| **40** | `b97` | ON | native `1M` context, L1 pool | native `1M` (`1,048,576`) context on AngelSlim imatrix `Q4_K_M` Shard 1; zero-`userptr` lendable `2 MiB` VMM `state_pages` L1 pool (`HY4_STEP40_BOOT_RESERVE_GIB`, default `16`, refuses runtime `hipHostRegister` fallback so `long_term_pinned_bytes=0`); `>512K` `PrefillBesideDecode` `prefill_lookahead` non-overlap fix | `1M` prefill and `16`-session pool foundation |
| **41** | `b98` | ON (41A opt-in OFF) | head screen, MLA LDS, graph fence | `41B` `41`-float `s^2/27` column-dithered 2-bit output-head screen (`56.0 MiB` sketch, `0.53 MiB` scratch); `41C` unpadded XOR-swizzled F16 MLA LDS + `Q8Half` loader (`kWholeFrag` spill guard); `41D` `InstantiateGraph` stream-query fence; `41E` idle cache tail trim / `returns_memory` / `grid_reach` / `OnStatePage` / `starved`; `41A` RDMA IRQ exclusion / `BlockingSync` / device `SEND_WITH_IMM` opt-in OFF | `41C` `+1.43%` 8K prefill; `41A` `21.95 -> 19.97 tok/s` (`-9.0%`), falsified |
| **42** | `b99` | ON (corpus OFF) | deterministic Greedy verify | session-slot `ResetSpecPldState` isolation, `T <= 16` exact FP32 RDMA AllReduce verify floor, cross-request `shared_corpus_` isolated OFF by default (opt-in `HY4_STEP26_CORPUS=1`, excludes `random_sampling` commits), in-session zero-DFly `mode=3` `5+2` dual-branch Y-tree PLD with soft `0/1/2..8` cooldown, calibrated `N7_F3` (`nodes=7, frontier=3, gap=1.4, min_acc=0.28`) Greedy `DFly2.1` tree | lower verify jitter and isolated cross-request state |
| **43** | `b100` | ON (DFLY / HOST_AR opt-in OFF) | byte PLD, async batch, RDMA | `43A` token-healing byte-aligned `SessionByteIndex` PLD (`src/models/hy4_flash/byte_pld.hpp`, BPE-divergence guard, 1-shot sub-token cooldown heal, `7`-tok cold cap); `43C` asymmetric `C=2..12` `k_s` batch scheduling (`ema>=760` promote, `ema<180` trim) + wider batched PLD + `SyncBatchSpec` fix; `43D` RDMA `spin_yield_mask=511` + `IBV_SEND_INLINE=256` + fused Indexer top-k candidate remap; opt-in OFF: `HY4_STEP43_DFLY=1` (`>3`-tok GEMV `+0.20 ms/r` slower than WMMA), `HY4_STEP43_HOST_AR=1` (`AllReduceHostSpan` pure-CPU `0.00%` neutral on unified memory), `HY4_STEP43_HOST_AR_SLOTS=1` (`+0.47 ms/r` slower than zero-copy `QueuePartial`) | `b100` intermediate release; host-AR and DFly-GEMV falsified |
| **44** | `b101` | ON (KV Q8 opt-in) | zero-copy cache, `16`-session pool, thread safety | `44A` zero-copy `BorrowKvRowsView` / `BorrowIndexerPoolRowsView` + `512 MiB` unlent floor + idle long-slot reclaim + near-tail `PersistGrid`; `44B` sub-8K `256`-token in-pass grids; `44C` widened `12 -> 16` single-pass `batched-w16` + depth-tiered isolation; `44D` `T=160..287` short-tail SP2; `44E` opt-in `HY4_KV_Q8=auto` density profile; thread-safe `Reset`/`Invalidate` fix | `v1.0.0` release: `11.0×` warm sub-8K turn, `+21.5%` / `+28.0%` `C16` aggregate, `17.3×` lower TTFT p95 |

### 24.2 Step 44 (`b101`) Tracks 44A–44E + Thread-Safe `Reset`/`Invalidate` Root-Cause Fix

1. **`44A` zero-copy cache borrow & long-slot persistence**: `BorrowKvRowsView` / `BorrowIndexerPoolRowsView` remove cache-copy staging, add a `512 MiB` unlent floor, idle long-slot reclaim (`ReclaimIdleLongSlotPages`) and near-tail `PersistGrid`. On a `378,180`-token request, persisted both `376,832` (`5.91 GB`, `5.24 s`) and `378,180` (`5.94 GB`, `30 ms` chunk-shared) to NVMe with `0` `capture_refused`, `0` `VmSwap`, and `19.3 GiB` free host RAM.
2. **`44B` sub-8K `256`-token in-pass grids**: `sub_grid_step=256` gated on `in_pass_checkpoint` makes warm sub-8K turns land on the checkpoint grid: `pt=5975` warm turn `cached=0 (0.0%) / 4.612 s -> cached=5888 (98.5%) / 0.420 s` (**`11.0×` faster**).
3. **`44C` `16`-session widened single-pass pool**: `12 -> 16` `batched-w16` (`kHy4MaxBatchSessions=16`, `kDflyBatchRows=128`, `16`-session `DFly2.1`/MLA structs) plus `>=128K/256K` depth-tiered isolation (`PushDecodedRequest`). `16`-stream cold burst reaches `max_bw=16`, `TTFT p50=5.40 s`, `p95=9.44 s`; `1×378K` giant decode runs `27.1 tok/s` (`serial-fallback`) while `4×685` concurrent short requests coalesce into `batched-w4` at `32.8–35.2 tok/s` (`9.86–10.21 s` wall vs `37–58 s` in `b100`).
4. **`44D` short-tail SP2**: `T=160..287` (`160..384` SP2 gate) `short_sp2` measures `delta=252` ABBA `462.5 vs 492.6 ms` (**`-30.1 ms` / `-6.1%` TTFT**); `byte_pld_guard` stays `0`-bit lossless (`75.6` / `45.5 tok/s`).
5. **`44E` opt-in `HY4_KV_Q8=auto` density profile**: `>=512K` `HY4_KV_Q8_AUTO_MIN_CTX` selects `layout 6` (`672 B/row`, `-41.7%` MLA KV) with `-q8kv` cache-dir isolation; the default stays **lossless FP16 (`layout 7`, `16×1M`)**.
6. **Thread-safety hardening (`Reset`/`Invalidate` `device_lost` fix)**: removed the `current_ = &state;` clobber from `Impl::Reset(State&)` (replaced `current_->` with `state.`), moved ~`81` stream-0 `hipMemset` calls to a mutex-guarded non-blocking `reset_stream_` (destroyed in `~Impl()`), guarded all `5` `shared_corpus_` scopes with `mutable std::mutex shared_corpus_mu_`, tightened `ReclaimIdleLongSlotPages` (`!exclude->slot->ExecutionComplete()` + no sibling `busy || frontier_active`), logged `Reset` exception text in `cache_adapter.cpp::Invalidate()`, chained `orig_reason` in `streaming.cpp::RestoreFromDisk()`, and fixed the pre-existing `text_generation_scheduler.cpp:3471` `assemble_initial_batch` override. Verified with concurrent `48K` (`59,030`-tok) prefill + `6` cached + `4` fresh + `16` dirty-slot rotation stress (`STRESS_OK count=11 elapsed=55.13s`, `0` `restore_failed`/`device_lost`/`[ERROR]`, `VmSwap: 0 kB` both ranks).
7. **ELF zero-spill audit & unit suites**: `860` `gfx1151` kernels audited; **100% of Step 44 / `16`-session kernels have `PRIV=0, VSP=0, SSP=0`**. `HY4_OPS_OK`, `cache_retention_test` PASS (`0.02 s`), `suffix_automaton_test`, `tp_partition_test`, `tp_peer_store_test`, and `tools/ci/check-extension-api.py` PASS (`0.3.30`, `146` paths).

### 24.3 Full 8-Section `lcdb-v1.3` (`b97 -> b100 -> b101`) Benchmark Tables

Fairness audit: `thinking_leak_count=0`, `cold_cache_violations=0`, `usage_missing_count=0`, `warnings=[]`, all 8 sections `OK`, `0` server errors. Seed `20261221`, default lossless FP16, `16 × 1M` pool.

#### 24.3.1 C1 Single-Stream (`b97 -> b100 -> b101`)

| Metric | `b97` | `b100` | `b101` (`v1.0.0`) |
|---|---:|---:|---:|
| Think OFF pure decode median | `40.61 tok/s` | `42.59 tok/s` | **`43.29 tok/s`** |
| Think OFF E2E / TPOT / TTFT | — | — | `42.61 tok/s` / `23.18 ms` / `219.90 ms` |
| Think OFF ITL p50 / p95 / p99 | `p99 115.20 ms` | — | **`0.03 / 68.32 / 74.12 ms`** |
| Think OFF categories (`prose / code / json / chinese`) | — | — | `35.02 / 46.56 / 48.55 / 40.73 tok/s` |
| Think ON pure decode median | `45.68 tok/s` | `41.81 tok/s` | `40.82 tok/s` |
| Think ON TPOT / TTFT / TTFAT | — | — | `24.51 ms` / `213.63 ms` / `25,290.6 ms` |
| Think ON categories (`prose / code / json / chinese`) | — | — | `40.16 / 41.48 / 47.68 / 33.20 tok/s` |

#### 24.3.2 Concurrency (`agg · ovl · med · TTFT p95`)

| Concurrency | Distinct Cold (`agg · ovl · med · TTFT p95`) | Shared Prefix (`agg · ovl · med · TTFT p95`) |
|---|---|---|
| `C1` | `31.9 · 33.0 · 33.0 · 304 ms` | `31.5 · 32.4 · 32.4 · 271 ms` |
| `C4` | `73.4 · 83.0 · 20.5 · 501 ms` | `85.3 · 91.8 · 22.5 · 484 ms` |
| `C8` | `102.3 · 108.6 · 13.8 · 819 ms` | `122.0 · 131.3 · 16.5 · 849 ms` |
| `C16` | **`150.1 · 170.2 · 10.5 · 1,568 ms`** | **`162.8 · 176.3 · 10.7 · 1,150 ms`** |

Honest caveats: Distinct `C8` med `13.8 tok/s` is slightly below the `15 tok/s` SLO threshold (vs `b100` `16.7`), so the Distinct SLO holds `max_streams=4` (`73.43 agg`, `0.501 s` TTFT p95); Shared SLO holds `max_streams=8` (`122.01 agg`, `0.849 s`). `C16` vs `b100` (`123.5 · 0.0 ovl · 13.0 · 20,549 ms` distinct; `127.2 · 0.0 ovl · 13.1 · 19,899 ms` shared) delivers **`+21.5%` / `+28.0%` aggregate** and **`13.1×` / `17.3×` lower TTFT p95**. Shared average cache hit is **`99.44%`** (vs `b100` `74.13%`, `b97` `99.25%`).

#### 24.3.3 Cold Prefill, Warm Cache & Depth Decode (`4K..1M`, `b101`)

| Depth | Cold Prefill (`tok/s` / wall) | Warm Cache (wall / hit %) | Depth Decode (`128 ctok`, `tok/s`) |
|---|---|---|---|
| `4K` | `1,164.3` (`3.561 s`) | **`0.4549 s / 93.4%`** (vs `b100` `2.8744 s / 0.0%`) | `30.8` |
| `8K` | `1,151.1` (`7.381 s`) | `0.4878 s / 96.8%` | `31.6` |
| `16K` | `1,329.5` (`12.632 s`) | `0.5468 s / 97.8%` | `37.4` |
| `32K` | `1,344.5` (`25.056 s`) | `0.9364 s / 97.4%` | `28.4` |
| `64K` | `1,204.0` (`56.383 s`) | `2.0221 s / 96.6%` | `32.1` |
| `128K` | `1,303.0` (`103.212 s`) | `2.9170 s / 97.5%` | `29.7` |
| `256K` | `1,348.4` (`199.408 s`) | **`2.0497 s / 100.0%`** (vs `b100` `80.4953 s / 73.1%`) | **`30.7`** (vs `b100` `11.2`) |
| `512K` | `1,164.1` (`462.346 s`) | **`21.7537 s / 100.0%`** (vs `b100` `440.7867 s / 0.0%`) | `2.5` (concurrent external traffic) |
| `1M` | **`1,098.2`** (`944.179 s`, `1,036,858` ptok; vs `b97` `1,024.4`, `b100` `1,069.4`) | `1,039.3841 s / 0.0%` (1M evicted during pressure) | `5.2` (concurrent external traffic) |

#### 24.3.4 Agent, Quality, Logprobs & Vision (`b101`)

| Check | `b101` Result | Notes |
|---|---|---|
| Agent 6-turn | avg follow-up hit **`85.32%`** (`80.4% -> 89.0%`), avg follow-up TTFT `3,012.3 ms`, turn 6 `46.5 tok/s` (`36,452` ptok) | multi-turn shared-repository coding agent |
| Hard-20 Think OFF | **`20/20 = 100.0%`** | avg TTFT `255.8 ms`, avg wall `7.81 s`, med `67.34 tok/s` |
| Hard-20 Think ON | `17/20 = 85.0%` | fails `h17, h19, h20` — identical to `b100` |
| RULER (`16K..256K`) | all 5 depths **`75.0%`** | `niah4 4/4, var True, agg False, multihop True`, `q2_hit` `98.4% -> 99.9%` |
| Structured (`short_1k` / `long_64k`, OFF/ON) | all 4 groups **`100.0%`** | `JSON 5/5, Tool 5/5, Refusal OK` |
| 4K Long Degeneration | `0/3` degenerate, `lineRep=1` | `tech_handbook_en 41.9 t/s dup4 0.58% dup8 0.23%`, `code_system_en 66.8 t/s dup4 15.95% dup8 9.71%`, `tech_guide_zh 34.0 t/s dup4 4.69% dup8 0.17%` |
| Logprobs KL vs `b97` (`1,430` matched, `71.10` mean) | **Lossless / Near-Exact** | `First-tok KL=0.00000`, `Forward KL=0.00082`, `JSD=0.00020`, `Top-1=99.44%`, `Ref PPL=1.106`, `Cand PPL=1.111` (`mean_nll=0.1056`, `+0.006`) |
| Logprobs per-category (`Forward KL / Top-1`) | — | `en_short 0.00078 / 99.48%`, `zh_short 0.00022 / 99.44%`, `long_16k 0.00220 / 99.07%`, `long_64k 0.00031 / 100.00%` |
| Vision | **`6/6 (100.0%)`** | med TTFT `569.1 ms`, med Decode `58.00 tok/s`, avg ptok `280.0`, `corrupt_400=OK`, `text_iso=OK` (`v01 503ms, v02 407ms, v03 609ms, v04 551ms, v05 587ms, v06 1502ms`) |
| Post-1M Rank memory | Rank 0 `VmSwap ~495 MiB` (`506,860 kB`), Rank 1 `VmSwap 0 kB` | after `1M` prefill + concurrent external load; both `VmLck 7,127,052 kB`, `0` errors |

Honest caveats: `512K`/`1M` depth decode ran beside concurrent external traffic, and the `1M` warm-cache turn was evicted during memory pressure (`0.0%` hit); both are reported as measured rather than excluded.

### 24.4 Cross-Device Reference (`4x-DGX-Spark-lossless` vs `2x-Strix-Halo-TP2-b101`)

> **Caveat**: this is a cross-device reference only — `4x-DGX-Spark-lossless` runs `deepseek-v4.1-flash` Pure-FP8 on `4× GB10` with `200G CX-7` RoCEv2, while `b101` runs `Hy4.1-Flash` `Q4_K_M` on `2× Strix Halo` TP2 over `USB4 20G`. Model, quantization, host count and interconnect all differ, so numbers are not apples-to-apples.

| Workload | `2x-Strix-Halo-TP2-b101` (`Hy4.1-Flash` Q4_K_M, USB4 20G) | `4x-DGX-Spark-lossless` (`deepseek-v4.1-flash`, Pure-FP8, 4× GB10 + 200G CX-7) |
|---|---|---|
| `C1` Think OFF | `43.29 tok/s`, TTFT `219.90 ms` | `103.35 tok/s`, TTFT `156.74 ms` |
| `C16` distinct | `150.1 agg`, TTFT p95 `1,568 ms` | `308.1 agg`, TTFT p95 `350 ms` |
| `C16` shared | `162.8 agg`, TTFT p95 `1,150 ms` | `306.3 agg`, TTFT p95 `554 ms` |
| `1M` cold prefill | `1,098.2 tok/s` (`944.179 s`) | `16,643.8 tok/s` (`59.978 s`) |
| `1M` warm cache | `1,039.3841 s / 0.0%` | `0.2204 s / 100%` |
| `1M` depth decode | `5.2 tok/s` (concurrent external traffic) | `70.1 tok/s` |

### 24.5 Opt-In `HY4_KV_Q8=1` (`layout 6`) Accuracy & KL Trade-Off vs Lossless FP16 (`layout 7`)

| Evaluation (`b101-kvq8`) | Result | Comparison |
|---|---|---|
| Matched-prefix KL vs `b100` FP16 (`1,426` tok, `70.95` mean) | `First-tok KL=0.00203 nats`, `Forward KL=0.00222 nats`, `JSD=0.00042 nats`, `Top-1=99.51%` | `Forward KL < 0.005` |
| Matched-prefix KL vs `b97` FP16 (`1,423` tok) | `First-tok KL=0.00201`, `Forward KL=0.00192`, `JSD=0.00040`, `Top-1=99.30%` | near-exact |
| `logprobs_kl` standalone (`1,888` tok) | `mean_nll=0.1042`, `PPL=1.110` | `en_short 1.086`, `zh_short 1.099`, `long_16k 1.230`, `long_64k 1.021` |
| Hard-20 Think OFF | **`18/20 = 90.0%`** (fails `h09, h19`) | vs FP16 `20/20 = 100.0%` |
| Hard-20 Think ON | `18/20 = 90.0%` (fails `h17, h19`) | vs FP16 `17/20 = 85.0%` |
| RULER `16K..256K` | `75.0%` all 5 depths | `niah4 4/4, var True, agg False, multihop True`, `q2_hit 98.4%..99.9%` |
| Structured (`short_1k` & `long_64k`, OFF/ON) | `100.0%` all 4 groups | JSON / Tool / Refusal OK |
| 4K Long Degeneration | `0/3` degenerate (`lineRep=1`) | `tech_handbook_en 32.0 t/s dup4 0.12% dup8 0.00%`, `code_system_en 63.4 t/s dup4 7.97% dup8 1.43%`, `tech_guide_zh 34.2 t/s dup4 4.73% dup8 0.09%` |
| Decision | **Default remains lossless FP16 (`layout 7`, `16×1M`)** | `HY4_KV_Q8=auto` (`>=512K`) / `HY4_KV_Q8=1` ships strictly as opt-in `-41.7%` ultra-long density profile with `-q8kv` cache-dir isolation |

### 24.6 `gfx1151` ELF 860-Kernel Zero-Spill Audit & Escape Hatches (`HY4_NO_STEP36..44*`)

| Audit Surface | Result | Notes |
|---|---|---|
| `gfx1151` kernels audited | **`860`** | full ELF scan |
| Step 44 / `16`-session kernels | **`100%` `PRIV=0, VSP=0, SSP=0`** | widened `DFly2.1`/MLA structs and zero-copy borrow kernels |
| Unit suites | `HY4_OPS_OK`, `cache_retention_test` PASS (`0.02 s`), `suffix_automaton_test`, `tp_partition_test`, `tp_peer_store_test` | plus `tools/ci/check-extension-api.py` PASS (`0.3.30`, `146` paths) |

**Escape hatches**: `HY4_NO_STEP36` / `HY4_NO_STEP36_{DFLY_GRAPH,PLD_PREBYPASS,PLD_SELF_GATE}` (opt-in `HY4_STEP36_DFLY_GRAPH`); `HY4_NO_STEP37` / `HY4_NO_STEP37_CAUSAL`; `HY4_NO_STEP38` / `HY4_NO_STEP38_{BATCH_GRAPH,ENGRAM_CACHE,LC_Q8}` (plus `HY4_DFLY21_LC_Q8=0`, `HY4_ENGRAM_CACHE_MB`); `HY4_NO_STEP39` / `HY4_NO_STEP39_{SAM,LOCAL_DFLY,MOE_PRUNE,SAM_GRAFT}` (opt-in `HY4_STEP39_{LOCAL_DFLY,LOCAL_SLOTS_ONLY,MOE_PRUNE,SAM_GRAFT,SAM_EAGER}=1`); `HY4_NO_STEP40` / `HY4_NO_STEP40_{STATE_PAGES,BORROW}` (plus `HY4_STEP40_BOOT_RESERVE_GIB=16`); `HY4_NO_STEP41` / `HY4_NO_STEP41_{HEAD_SCREEN,F16_SWIZZLE,GRAPH_FENCE,CACHE_TAIL,RDMA,IRQ_AFFINITY,BLOCKING_SYNC}` (opt-in `HY4_STEP41_{IRQ_AFFINITY,BLOCKING_SYNC,DEVICE_SEND_WINDOWS}=1`); `HY4_NO_STEP42` / `HY4_NO_STEP42_{SLOT_ISOLATION,VERIFY_AR,VERIFY_PREC,CORPUS_ISOLATION,DUAL_PLD,GREEDY_TREE}` (opt-in `HY4_STEP26_CORPUS=1`); `HY4_NO_STEP43` / `HY4_NO_STEP43_{ASYM_BATCH,BYTE_PLD,RDMA,LONGCTX,DFLY,HOST_AR}` (opt-in `HY4_STEP43_{DFLY,HOST_AR}=1`, plus `HY4_STEP43_HOST_AR_SLOTS=1`); `HY4_NO_STEP44` / `HY4_NO_STEP44_{CACHE,BORROW_ROWS,UNLENT_FLOOR,SUBGRID,WIDE16,BATCH_KS,LONG_ISO,SHORT_SP2,BYTE_PLD_GUARD,KVQ8}` (plus `HY4_KV_Q8=auto / 0 / 1`, `HY4_KV_Q8_AUTO_MIN_CTX`).

---

## 25. Step 44.1 (`v1.0.1` · `b102-step44-512k`): `16 × 512K` Lossless Default Pool, State-Cap Headroom, `>=256K` Solo Isolation & `lcdb-v1.3` Re-Verification

Step 44.1 (`b102-step44-512k`, four C++ files above `v1.0.0`) moves the production default from `16 × 1M` (`1048576`) to **`16 × 512K` (`--sessions 16 --context 524288`) lossless FP16** (`layout 7`, `mla_row_bytes=1152`, `swa_window=512`, `swa_trim=1`) and closes the memory, mixed-pass, `C=8` verify and `1M` auto-Q8 boundaries found in `v1.0.0`. All prior Steps 1–44 history remains intact.

### 25.1 Four Targeted Fixes (`b102-step44-512k`)

1. **Default pool `16 × 512K` + `Step44StateCapEnabled()` headroom reservation (`src/models/hy4_flash/runner.cpp`)**:
   - Root cause fixed: `StateCapacityBytes()` runs **before** `CommittedBackingPool` commits `14.76–17.18 GiB` of unswappable pinned L1 RAM backing and before Rank 1's unborrowed `TpPeerStore` copies fill RAM. Simply halving `--context 1M -> 512K` caused `FitSessions` to auto-double `full_context_sessions` from `2` to `4` (`shared_state_bytes = 31.13 GB`, `+0.56 GB` *higher* than `16 × 1M`'s `30.57 GB`), exhausting Rank 1's `122 GiB` physical RAM during `512K` cold prefill.
   - Fix: `Step44StateCapEnabled()` reserves `16 GiB` of `host_left` for L1 cache + OS/sidecars (with a `22 GiB` minimum promise floor when raw `host_left` permits). Opt-out: `HY4_NO_STEP44=1`, `HY4_NO_STEP44_STATE_CAP=1`, `/tmp/hy4-no-step44`, or `/tmp/hy4-no-step44-state-cap`. Explicit `HY4_STATE_CAPACITY_GIB` still overrides directly.
   - Result on 2×128 GiB Strix Halo TP2 (`16 × 512K`): `full_context_sessions = 2`, `shared_state_bytes = 13,771,530,640` (`12.83 GiB`, vs `31.13 GB` at `4×512K` and `30.57 GB` at `16×1M` — freeing **`~16.2 GiB/rank`**, **`-55.8%`** vs `4×512K` and **`-54.9%`** vs `16×1M`), `state_reserved_mib=13133`, `own_grant_bytes=17179869184` (`16 GiB`), **`VmSwap: 0 kB`** on BOTH nodes before and after full `lcdb-v1.3` (eliminating `v1.0.0`'s `~495 MiB` Rank 0 swap caveat).
2. **`>=256K` solo tree isolation in `StepPrefillBesideDecode` (`src/cli/serve/text_generation_scheduler.cpp`)**:
   - Extends Step 44's `kSoloTreeContextTokens` (`262144`) isolation from `DecodeBatch` to `StepPrefillBesideDecode`: returns `false` when any due `>=256K` decoder is ready in `decoding` (starvation-free), and skips `>=256K` candidates when building `riders`.
   - Eliminates `v1.0.0`'s `512K` mixed-pass collapse (`2.5 tok/s` / `TPOT 405.94 ms` -> **`30.9 tok/s`** / **`TPOT 32.32 ms`**, **`12.4×` faster**).
   - Live mixed-load verification (`338,493`-token request active when `4 × 2,133`-token cold requests arrived): the `338K` request completed with `plan=serial-fallback` (`batch_width=1`, `decode_tps=70.7 tok/s`, `draft_accepted=18/26`, `draft_rounds=3`, `prefill_tps=1427.2 tok/s`) while all 4 short arrivals completed concurrently.
   - Unit test (`tests/cli/text_generation_scheduler_test.cpp`): added `run_mixed(true/false)` and deterministic `unit_tokens=300000` / `block_advance_label=1` overlap; all 4 Step 44 isolation subcases pass (`ALL_4_STEP44_SUBTESTS_PASSED`).
3. **`C=5..8` verify-budget cliff cap (`src/models/hy4_flash/runner.cpp`)**:
   - Caps `decodes.size() <= 8` `verify_budget` at `T <= 32u` and restricts `ema >= 460` `row_cap = max(width, 4u)` promotion to `decodes.size() <= 4`, keeping `C = 8` inside all six `n <= 32u` `gfx1151` single-tile kernels.
   - Combined with isolated benchmark execution (no external LAN traffic on the test port), restores `Distinct Cold C=8` from `102.3 agg / 13.8 med` (`SLO max_streams=4`) to **`120.4 agg / 130.7 ovl / 16.7 med` (`p10 15.98`, `min 15.69`, `TTFT p95 765 ms`, `SLO max_streams=8`)**.
4. **Opt-in `1M` gate (`src/models/hy4_flash/engine.cpp`)**:
   - Raises `Step44AutoKvQ8Enabled` default `min_ctx` from `524288u` to **`1048576u`**, keeping `16 × 512K` 100% lossless FP16 (`layout 7`) while leaving opt-in `HY4_CONTEXT=1048576` (with optional `HY4_KV_Q8=auto` -> `-q8kv` isolated `layout 6`) fully supported.

### 25.2 `b100 -> b101 -> b102` Key Delta

| Metric | `b100` | `b101` (`v1.0.0`) | `b102` (`v1.0.1`) |
|---|---|---|---|
| C1 Think OFF pure decode median | `42.59 tok/s` | `43.29 tok/s` | **`41.39 tok/s`** (`33.27–51.27`, IQR `8.32`) |
| C1 Think OFF E2E / TPOT / TTFT | — | `42.61 tok/s` / `23.18 ms` / `219.90 ms` | `40.74 tok/s` / `24.16 ms` / `224.46 ms` |
| C1 Think OFF ITL p50 / p95 / p99 | — | `0.03 / 68.32 / 74.12 ms` | `0.03 / 69.30 / 75.71 ms` |
| C1 Think ON pure decode median | `41.81 tok/s` | `40.82 tok/s` | **`41.17 tok/s`** (`35.97–48.83`, IQR `2.35`) |
| C1 Think ON TTFT / TTFAT | — | `213.63 ms` / `25,290.6 ms` | `212.41 ms` / `25,052.0 ms` |
| Distinct C8 (`agg · ovl · med · TTFT p95`) | `med 16.7` | `102.3 · 108.6 · 13.8 · 819 ms` | **`120.4 · 130.7 · 16.7 · 765 ms`** |
| Distinct C16 (`agg · ovl · med · TTFT p95`) | `123.5 · 0.0 · 13.0 · 20,549 ms` | `150.1 · 170.2 · 10.5 · 1,568 ms` | **`154.6 · 169.6 · 10.4 · 1,636 ms`** |
| Shared C8 (`agg · ovl · med · TTFT p95`) | — | `122.0 · 131.3 · 16.5 · 849 ms` | **`127.0 · 138.6 · 17.2 · 691 ms`** |
| Shared C16 (`agg · ovl · med · TTFT p95`) | `127.2 · 0.0 · 13.1 · 19,899 ms` | `162.8 · 176.3 · 10.7 · 1,150 ms` | **`167.6 · 179.6 · 11.0 · 1,064 ms`** |
| SLO (`Distinct / Shared`) | — | `max_streams=4 / max_streams=8` | **`max_streams=8 / max_streams=8`** |
| Shared average cache hit | `74.13%` | `99.44%` | `99.27%` |
| `1M` cold prefill | `1,069.4 tok/s` | `1,098.2 tok/s` (`944.179 s`) | `SKIPPED_MAX_CTX` |
| `512K` cold prefill | — | `1,164.1 tok/s` (`462.346 s`) | **`1,283.9 tok/s` (`402.888 s`)** |
| `512K` warm cache | `440.7867 s / 0.0%` | `21.7537 s / 100.0%` | **`2.1884 s / 99.8%`** (restore `507.4 ms`) |
| `512K` depth decode | — | `2.5 tok/s` (concurrent external traffic) | **`30.9 tok/s`** (`TPOT 32.32 ms`) |
| Shared state pool | — | `16×1M`: `30.57 GB` | **`16×512K`: `13,771,530,640 B` (`12.83 GiB`)**; `4×512K` would be `31.13 GB` |
| Post-run `VmSwap` (Rank 0 / Rank 1) | — | `~495 MiB / 0 kB` | **`0 kB / 0 kB`** |

### 25.3 Verified `lcdb-v1.3` Results (`b102-step44-512k`, `16 × 512K` FP16)

Run conditions: `--aligned --max-ctx 524288 --concurrency 1,4,8,16 --require-vision`, seed `20261221`, `0` fairness warnings / `0` thinking leaks / `0` cold violations / `0` usage missing.

#### 25.3.1 C1 Single-Stream

| Metric | Think OFF | Think ON |
|---|---|---|
| Pure decode median | **`41.39 tok/s`** | **`41.17 tok/s`** |
| Decode range / IQR | `33.27–51.27` / `8.32` | `35.97–48.83` / `2.35` |
| E2E | `40.74 tok/s` | — |
| TPOT | `24.16 ms` | — |
| TTFT | `224.46 ms` | `212.41 ms` |
| ITL p50 / p95 / p99 | `0.03 / 69.30 / 75.71 ms` | `0.03 / 67.88 / 75.35 ms` |
| TTFAT | — | `25,052.0 ms` |
| Categories (`prose / code / json / chinese`) | `34.63 / 43.75 / 50.12 / 38.47 tok/s` | — |

#### 25.3.2 Concurrency (`agg · ovl · med · TTFT p95`)

| Workload | `C=1` | `C=4` | `C=8` | `C=16` | SLO summary |
|---|---|---|---|---|---|
| Distinct Cold | `37.8 · 39.1 · 39.1 · 251 ms` | `84.1 · 88.1 · 22.1 · 465 ms` | **`120.4 · 130.7 · 16.7 · 765 ms`** | `154.6 · 169.6 · 10.4 · 1,636 ms` | `max_streams=8`, `agg 120.37`, `per_stream 16.68`, `ttft_p95 0.765 s`, `rps 0.47` (`p10 15.98`, `min 15.69`) |
| Shared Prefix | `38.1 · 38.6 · 38.6 · 123 ms` | `87.2 · 94.1 · 23.1 · 536 ms` | **`127.0 · 138.6 · 17.2 · 691 ms`** | `167.6 · 179.6 · 11.0 · 1,064 ms` | `max_streams=8`, `agg 127.00`, `per_stream 17.17`, `ttft_p95 0.691 s`, `rps 0.50`, avg cache hit `99.27%` |

#### 25.3.3 Prefill, Warm Cache & Depth Decode (`4K..512K`)

| Depth | Cold prefill (`tok/s` / wall) | Warm cache (wall / hit %) | Depth decode (`tok/s` / TPOT) |
|---|---|---|---|
| `4K` (`3998 ptok`) | `923.8` (`4.328 s`) | `0.3152 s / 96.9%` | `32.7` / `30.59 ms` |
| `8K` (`8202 ptok`) | `989.2` (`8.291 s`) | `0.4372 s / 97.2%` | `32.6` / `30.67 ms` |
| `16K` (`16196 ptok`) | `1115.9` (`14.514 s`) | `0.1719 s / 99.8%` | `33.6` / `29.73 ms` |
| `32K` (`32376 ptok`) | `702.9` (`46.062 s`, transient post-reboot sample while Rank 1 Engram warmed) | `0.3170 s / 99.7%` | `36.0` / `27.77 ms` |
| `64K` (`65286 ptok`) | `1358.9` (`48.044 s`) | `0.5168 s / 99.7%` | `32.1` / `31.20 ms` |
| `128K` (`129329 ptok`) | `1412.1` (`91.585 s`) | `0.6714 s / 99.8%` | `32.1` / `31.19 ms` |
| `256K` (`258505 ptok`) | `1313.1` (`196.869 s`) | `0.8444 s / 99.9%` | `33.6` / `29.78 ms` |
| `512K` (`517255 ptok`) | `1283.9` (`402.888 s`) | **`2.1884 s / 99.8%`** (restore `507.4 ms`; **`9.9×`** faster than `b101`'s `21.75 s`, **`201×`** faster than `b100`'s `440.79 s`) | **`30.9` / `32.32 ms`** (**`12.4×`** faster than `b101`'s `2.5 tok/s`) |
| `1M` | `SKIPPED_MAX_CTX` | — | — |

#### 25.3.4 Agent, Quality, Logprobs & Vision

| Check | `b102` Result | Notes |
|---|---|---|
| Multi-turn Agent (`16K` init + `3K` append × 5) | avg follow-up hit **`85.31%`**, avg follow-up TTFT **`2,990.8 ms`** | `Turn 2..6`: `80.4% / 83.6% / 86.0% / 87.6% / 89.0%`, final `36,482 ptok` |
| Hard-20 Think OFF | **`20/20 (100.0%)`** | `med 65.00 tok/s`, avg TTFT `297.0 ms` |
| Hard-20 Think ON | **`17/20 (85.0%)`** | fails `h17, h19, h20` — identical to `b100` and `b101` |
| RULER `16K..256K` | **`75.0%`** at every depth | `4/4` NIAH, `var=True`, `multihop=True`, `agg=False`; `q2_hit 98.4%..99.9%` |
| Structured (`short_1k/long_64k × think OFF/ON`) | **`100.0%`** across all 4 regimes | JSON `5/5`, Tool `5/5`, Refusal OK |
| 4K long_degen | `0` degenerate | `tech_handbook_en dup4=0.50%`, `code_system_en dup4=9.63%`, `tech_guide_zh dup4=4.63%` |
| Logprobs KL vs `b100` reference | **Lossless/Near-Exact** | `1,784` matched tokens, First-tok KL **`0.00000`**, Forward KL mean **`0.00025 nats`**, JSD mean **`0.00006 nats`**, Top-1 match **`99.94%`**, PPL **`1.110` vs `1.111`** |
| Multimodal Vision | **`6/6 (100.0%)`** | `med_ttft = 509.4 ms`, `med_decode = 53.28 tok/s`, corrupt image `HTTP 400`, post-vision text isolation PASS |

### 25.4 Opt-In `1M` Recipe & Step 44.1 Switches

Default production command stays `--sessions 16 --context 524288` (`16 × 512K` lossless FP16 `layout 7`). Opt-in `1M` remains fully supported:

```sh
# Default: 16 × 512K lossless FP16 (layout 7)
./ops/start-pair.sh

# Opt-in: 1M lossless FP16 (layout 7); add HY4_KV_Q8=auto for -q8kv isolated layout 6
HY4_CONTEXT=1048576 ./ops/start-pair.sh
HY4_CONTEXT=1048576 HY4_KV_Q8=auto ./ops/start-pair.sh
```

| Knob | Default | Effect |
|---|---|---|
| `HY4_NO_STEP44_STATE_CAP` (+ `/tmp/hy4-no-step44-state-cap`, also `HY4_NO_STEP44=1` / `/tmp/hy4-no-step44`) | off | disables the `16 GiB` `StateCapacityBytes()` headroom reservation; `FitSessions` can double `full_context_sessions 2 -> 4` at `512K` (`shared_state_bytes 31.13 GB`) |
| `HY4_STATE_CAPACITY_GIB` | unset (auto) | explicit `GiB` override for `StateCapacityBytes()`, bypassing the Step 44.1 headroom calculation |
| `HY4_KV_Q8_AUTO_MIN_CTX` | `1048576` (`1M`) | `HY4_KV_Q8=auto` only selects `layout 6` at `>=1048576`; `16 × 512K` stays 100% lossless FP16 |

---

## 26. Step 45 (`v1.0.2` · `b103-step45`): Short-Request Fast-Lane Scheduling, Smart Prefix Cache + Explicit `cache_control`, 5 Deep-Review Fixes & Full `lcdb-v1.3` Re-Verification

Step 45 (`b103-step45`, 15 tracked C++/test files above `f0c0dfe2`) ships **`v1.0.2`** with zero kernel, weight or `engine.cpp` changes: `engine_impl.hpp`, `engine.cpp` and `npu_offload.cpp` were restored verbatim to `f0c0dfe2` after Track 45C ABBA falsification; all `860` zero-spill `gfx1151` kernels remain unchanged, the default stays `16 × 512K` lossless FP16 (`layout 7`, `mla_row_bytes=1152`, `swa_window=512`, `swa_trim=1`), and `VmSwap: 0 kB` held on both nodes. All Step 1–44.1 history remains intact.

### 26.1 Track 45A — Short-Request Fast-Lane Scheduling & Small-Disk Skip (5 files)

- `src/sched/policy.cpp`: true SJF ordering among short peers when `decoding.empty()`; elastic tail absorption beside active decoders (`rem > slice && rem <= slice + 192 && rem <= profile.pass_tokens`, so `769..960` tokens fold into one pass instead of splitting a tiny 60-token tail pass); self-contained `500 ms` TTL `access/_access` cache (`PolicyTmpToggleExists`) for `/tmp/hy4-no-step45*` while keeping `std::getenv` uncached; live kill-switch `Step45SchedEnabled()`.
- `src/cli/serve/text_generation_scheduler.cpp`: `kMultiPrefillMaxRequests = 16`; SJF packing in `StepPrefillBatch`; `<=128`-token prompts get a `prefer_decode_rounds == 1` bypass guarded by the `>=256K` solo-decoder rule; live kill-switch `Step45SchedEnabled()`.
- `src/cli/serve/component_text_cache.cpp`: `WarmDisk` skips parking `<= 64 MiB` disk checkpoints behind cold prefills (with a `Debug` log).
- Unit tests: `tests/sched/policy_test.cpp` (`Step45SjfAndElasticTail`) and `tests/cli/text_generation_scheduler_test.cpp` (`TestStep45BatchPrefillPacksShortestFirst`, `TestStep45TinyPromptBypassesDecodeRound`).

### 26.2 Track 45B — Smart Prefix Cache + Explicit `cache_control` (10 files) & Five Deep-Review Fixes

- `src/models/hy4_flash/chat_template.{hpp,cpp}`: `RenderHy4Chat` now returns `system_prefix_bytes` alongside the rendered prompt.
- `src/models/hy4_flash/runner.cpp`: `Step45CacheEnabled()`; single-pass `TokenizePieces(..., alt_prefix_bytes, &sys_tokens)` plus automatic `system+tools` in-pass capture (`(sys >= 128 && 32 <= tail < 512) || (sys >= 512 && tail >= 32)`); **Fix #2** widens `Hy4TextRunner::PrefillBatch` cap `12 -> 16`, matching `kMultiPrefillMaxRequests=16`, `kMaxTpBatchMembers=16` and `kMaxBatchSessions=16`.
- `src/cli/serve/text_model_runner.hpp`: `kSharedBranchMinTokens` lowered `192 -> 128`.
- `src/cli/serve/text_model_runner.cpp`: **Fix #1** — when `snapshot_tokens.size() * 2 < prompt.size()` (an early `system+tools` / `cache_control` prefix on a long prompt), `PersistGrid` uses `prompt.size()` so `64K/128K/256K` and near-tail disk grids are preserved, and `TryReserveSnapshot` keeps the full prompt at `SnapshotPurpose::kContinuation` (`purpose=2`) instead of downgrading it to `SnapshotPurpose::kRetry` (`purpose=0`).
- `src/cli/serve/text_generation_backend.hpp`: non-SURFACE `CacheControlHint`, `ScopedCacheControlHint`, `ValidateCacheControlJson` and `ValidateCacheControlMember`.
- `src/cli/serve/http_server.cpp` & `src/cli/serve/openai_chat.cpp`: Anthropic `/v1/messages` and OpenAI `/v1/chat/completions` validate `cache_control` (`HTTP 400` on invalid input, including **Fix #4** recursive nested `tool_result.content` validation in `ParseAnthropicToolMessage`) and track the deepest breakpoint.
- `src/cli/serve/inference_backend.cpp`: `ApplyCacheControlHint` is wired into `chat()` and `start_chat()` with `HasMutableTrailingAssistantThought` (aligned to `tool_choice != kNone`), a `+1` `<hy_start>` dedup guard, and **Fix #3** skipping `ApplyCacheControlHint` when `prefix_req.messages` contains images to prevent SigLIP ViT double-encoding.
- Unit test: `tests/cli/openai_chat_test.cpp` (`TestCacheControlHintsAndValidation()`, including nested `tool_result.content`).

### 26.3 Track 45C — Reverted After ABBA Falsification (#26–#28)

Track 45C's three short-`T` kernel/NPU/SP2 experiments were measured and fully reverted; `engine_impl.hpp`, `engine.cpp` and `npu_offload.cpp` are byte-identical to `f0c0dfe2`. Details and physical root causes are recorded in [`OPERATOR_OPTIMIZATION_GUIDE.md`](OPERATOR_OPTIMIZATION_GUIDE.md) §10.15 and falsified assumptions #26–#28 (§11.1):

- **#26** `Step45ShortNpuEnabled` (`min_op_rows 512 -> 256`): regressed `T=512 (pt=476)` by `-8% / +45 ms` (`566.5 ms` vs `521.1 ms` OFF / `525.9 ms` NPU-OFF) with XRT outlier spikes (`1,703 ms` at `T=330`, `1,066 ms` at `T=768`); a 512-row XDNA2 band wastes 50% compute on zero-padding at 256 rows.
- **#27** `Step45ShortPrefillEnabled` (`step7_moe_coal` at `T=65..255`): neutral HBM-bandwidth noise (`0.97×–1.06×`) at `~3–5` slots/expert, with a 1-token FP reduction-order argmax flip at `T=111`.
- **#28** `Step45ShortSp2Enabled` (`T=128..159`): neutral (`1.00×` at `T=152`) and incompatible with `T=129..143` because `ProjTiled` (`hy4_proj.hip.cpp:32`) and `hy4_absorb_q_packed_pos0_f16_tiled` (`hy4_attn_wmma.hip.cpp:1432`) hard-require `n_tokens >= 64`.

### 26.4 Runtime Escape Hatches (Default ON, Zero-Config)

| Toggle / Sentinel | Default | Effect |
|---|---|---|
| `HY4_NO_STEP45=1` or `/tmp/hy4-no-step45` | off | master opt-out for all of Step 45 (45A + 45B) |
| `HY4_NO_STEP45_SCHED=1` or `/tmp/hy4-no-step45-sched` | off | disables Track 45A (SJF, elastic tail absorption, `<=128`-tok decode-round bypass, 16-way prefill packing, `<=64 MiB` `WarmDisk` skip) |
| `HY4_NO_STEP45_CACHE=1` or `/tmp/hy4-no-step45-cache` | off | disables Track 45B (auto `system+tools` prefix capture, `kSharedBranchMinTokens=128`, explicit `cache_control` breakpoint application) |

### 26.5 Isolated Warm-Arena ABBA Verification (`127.0.0.1:8082`, zero HIP/NPU/RDMA errors)

| Scenario | ON / Candidate | OFF / Baseline | Delta |
|---|---|---|---|
| Elastic tail absorption (`~830` tok beside active decoder, post-1K+mixed warmup) | `ON_1`: 1 pass `rows=831, 780.5 ms`, TTFT `847.1 ms`; `ON_2`: 1 pass `rows=830, 790.9 ms`, TTFT `858.2 ms`; mean TTFT **`852.6 ms`** (`mean_pass=785.7 ms`) | `OFF_1`: 2 passes `768: 734.7 ms + 61: 210.2 ms = 944.9 ms`, TTFT `1,149.2 ms`; `OFF_2`: 2 passes `768: 751.4 ms + 61: 201.1 ms = 952.5 ms`, TTFT `1,155.7 ms`; mean TTFT `1,152.4 ms` (`mean_pass=948.7 ms`) | **`-299.8 ms` (`1.35×` faster TTFT)** |
| 14-way short-prompt burst (`PrefillBatch` cap `12 -> 16`) | `event=prefill_batch requests=14 rows=1036 ms=905.0`, `completed=15/15` | — | cap `12 -> 16` removes the two-wave split |
| Track 45B auto `system+tools` (`pt=891`) | T1 `890.1 ms` -> T2 **`229.7 ms`** (`cached=798`) | OFF T2 `621.7 ms` (`cached=257`) | **`2.9×` faster** |
| OpenAI `/v1/chat/completions` `cache_control` (`pt=1678`, breakpoint `584`) | T2 `962.7 ms` (`cached=584`); retention logs confirm BOTH `tokens=584 purpose=2 rank=3` and `tokens=1678 purpose=2 rank=3` (`kContinuation`, not `kRetry`) | — | Fix #1 preserves both prefix and full-prompt continuation snapshots |
| Anthropic `/v1/messages` `cache_control` (`pt=1676`) | T2 `input_tokens=1092`, `cache_read_input_tokens=584`; invalid `cache_control` returns `HTTP 400` on both endpoints | — | Anthropic + OpenAI parity |
| `kSharedBranchMinTokens=128` (`pt=339`) | req2 **`191.0 ms`** (`cached=271`) | `469.8 / 444.4 ms` | **`2.3×–2.5×` faster** |
| `T=512` cold prefill / prose `C1` decode | `512.1 ms` / `38.9 tok/s` | live `b102` `39.3–39.6 tok/s` | no NPU regression; decode unchanged |

### 26.6 Full `lcdb-v1.3` Results (`b103-step45` vs `b102-step44-512k`, Production `:8080`)

Run conditions: `--aligned --max-ctx 524288 --concurrency 1,4,8,16 --require-vision`, seed `20261221`, `0` thinking leaks, `0` cold-cache violations, `0` usage missing, `0` warnings.

#### 26.6.1 C1 Single-Stream

| Metric | Think OFF | Think ON |
|---|---|---|
| Pure decode median | **`40.85 tok/s`** (`34.67–50.98`, IQR `9.08`) | **`42.04 tok/s`** (`38.44–49.69`, IQR `4.20`) |
| E2E | `40.24 tok/s` | `41.72 tok/s` |
| TPOT | `24.49 ms` | `23.79 ms` |
| TTFT | `222.84 ms` | `216.44 ms` |
| TTFAT | — | `24,542.9 ms` (`b102`: `25,052.0 ms`) |
| ITL p50 / p95 / p99 | `0.03 / 67.96 / 73.80 ms` (`b102` p99 `75.71 ms`) | `0.03 / 67.38 / 75.14 ms` |
| Categories (`prose / code / json / chinese`) | `35.86 / 43.82 / 48.40 / 38.98 tok/s` | `38.98 / 39.89 / 48.68 / 42.07 tok/s` |

#### 26.6.2 Concurrency (`agg · ovl · med · p10 · TTFT p95`)

| Workload | `C=1` | `C=4` | `C=8` | `C=16` | SLO / Comparison |
|---|---|---|---|---|---|
| Distinct Cold | `41.20 · 42.88 · 42.88 · 267.4 ms` (`b102` `37.83`) | `79.17 · 85.78 · 22.14 · p10 20.84 · 470.3 ms` (`b102` `84.15`) | `115.54 · 129.37 · 16.34 · p10 15.49 · 1,201.9 ms` | **`158.08 · 172.21 · 10.86 · p10 10.47 · 1,262.1 ms`** | `SLO max_streams=8`, `rps 0.45`; `b102` `C8` `120.37 · 130.70 · 16.68 · 764.5 ms`, `C16` `154.64 · 169.59 · 10.43 · 1,636 ms` |
| Shared Prefix | `39.04 · 39.65 · 39.65 · 126.1 ms` (`b102` `38.05`) | `80.19 · 87.01 · 21.40 · p10 20.49 · 739.4 ms` (`b102` `87.23`) | `124.18 · 134.25 · 16.81 · p10 15.61 · 711.8 ms` | **`163.58 · 173.56 · 10.57 · p10 10.39 · 831.8 ms`** | `SLO max_streams=8`, `rps 0.49`, avg cache hit **`99.57%`** (`b102` `99.27%`); `b102` `C8` `127.00 · 138.56 · 17.17 · 690.5 ms`, `C16` `167.57 · 179.55 · 11.03 · 1,064 ms` |

Honest read: `C8` aggregate throughput is modestly lower than `b102` (`115.54` vs `120.37` Distinct, `124.18` vs `127.00` Shared) with higher `C8` Distinct TTFT p95 (`1,201.9` vs `764.5 ms`), while `C16` improves (`Distinct agg 154.64 -> 158.08`, `TTFT p95 1,636 -> 1,262.1 ms`; `Shared TTFT p95 1,064 -> 831.8 ms`) and `C1` cold improves (`37.83 -> 41.20` Distinct). Both workloads still clear `SLO max_streams=8`.

#### 26.6.3 Prefill, Warm Cache & Depth Decode (`4K..512K`)

| Depth | Cold prefill (`tok/s` / wall) | Warm cache (wall / hit %) | Depth decode (`tok/s` / TPOT) |
|---|---|---|---|
| `4K` (`3998 ptok`) | `1,072.1` (`3.73 s`, vs `b102` `923.8`) | `0.324 s / 96.9%` | `33.1` / `30.20 ms` |
| `8K` (`8203 ptok`) | `936.6` (`8.76 s`) | `0.483 s / 97.2%` | `33.1` / `30.23 ms` |
| `16K` (`16198 ptok`) | `1,184.8` (`13.67 s`, vs `b102` `1,115.9`) | `0.187 s / 99.8%` | `33.4` / `29.95 ms` |
| `32K` (`32372 ptok`) | `1,278.6` (`25.32 s`, vs `b102` transient `702.9`) | `0.330 s / 99.7%` | `30.2` / `33.07 ms` |
| `64K` (`65284 ptok`) | `1,375.3` (`47.47 s`, vs `b102` `1,358.9`) | `0.523 s / 99.7%` | **`36.5`** / `27.40 ms` |
| `128K` (`129331 ptok`) | `1,012.0` (`127.80 s`, overlapped by concurrent production traffic `batched-w2`) | `1.046 s / 99.8%` | `20.2` / `49.60 ms` (`batched-w2`) |
| `256K` (`258503 ptok`) | `998.8` (`258.81 s`, overlapped by concurrent production traffic, `resident_at_admission=2`) | `0.979 s / 99.9%` | `31.4` / `31.82 ms` |
| `512K` (`517255 ptok`) | **`1,277.3`** (`404.96 s`, vs `b102` `1,283.9`) | **`2.492 s / 99.8%`** | `29.9` / `33.42 ms` |
| `1M` | `SKIPPED_MAX_CTX` | — | — |

Honest caveat: 17 live external production completions overlapped the `128K`/`256K` cold window on `:8080`; those two cold rows and the `128K` decode row are reported as measured rather than excluded.

#### 26.6.4 Agent, Hard-20, RULER/Structured/Degeneration, Logprobs, Vision & Health

| Check | `b103` Result | Notes / `b102` Comparison |
|---|---|---|
| Multi-turn Agent (`16K` + `5×3K`) | avg follow-up hit **`85.31%`**, avg follow-up TTFT **`2,993.4 ms`**, final `36,471 ptok` | `Turn 2..6`: `80.4% / 83.6% / 85.9% / 87.6% / 89.0%` (`b102`: `85.31%`, `2,990.8 ms`) |
| Hard-20 Think OFF | **`20/20 (100.0%)`**, `med 68.08 tok/s`, **avg TTFT `99.2 ms`** | vs `b102` `297.0 ms` — **`3.0×` faster TTFT** (Step 45B prefix cache) |
| Hard-20 Think ON | **`18/20 (90.0%)`**, `med 55.09 tok/s`, **avg TTFT `58.4 ms`** | fails `h17, h19`; `h20 PASS` vs `b100/b101/b102` `17/20`; avg TTFT vs `b102` `244.5 ms` — **`4.2×` faster** |
| RULER `16K..256K` | **`75.0%`** at all 5 depths | `4/4` NIAH, `var=True`, `multihop=True`, `agg=False`; `q2_hit 98.4% / 99.1% / 99.5% / 99.9% / 99.9%` |
| Structured | **`100.0%`** all 4 regimes | `JSON 5/5`, `Tool 5/5`, `Refusal OK` |
| 4K `long_degen` | **`0/3` degenerate** | `tech_handbook_en dup4=0.51%`, `code_system_en dup4=12.09%`, `tech_guide_zh dup4=4.22%`, all `line_rep=1` |
| Logprobs KL vs `b102` | **`Top-1 = 100.00%`** (`1,770/1,770` matched), `First-tok KL = 0.000015`, `JSD = 0.000221`, `PREFIX MATCHED = 1,767`, `mean_kl = 0.000955` | Excluding `long16k_03` (overlapped external `batched-w4` traffic): `1,666` matched, `mean_kl = 0.000181`; `mean_nll = 0.1015`, `PPL = 1.107` vs `b102` `0.1040 / 1.110` |
| Vision | **`6/6 (100.0%)`** | `med_ttft = 578 ms`, `med_decode = 55.85 tok/s` (vs `b102` `53.28`), `corrupt_400 = True`, `text_iso = True` |
| Health & memory | **`VmSwap: 0 kB`** on BOTH nodes throughout full run | Rank 0 `VmRSS 12.14 GB`, Rank 1 `VmRSS 11.20 GB`; zero HIP/NPU/RDMA errors/warnings; live production traffic logged `mem_hits=87, disk_hits=71` |

### 26.7 `b102 -> b103` Key Delta

| Metric | `b102` (`v1.0.1`) | `b103` (`v1.0.2`) |
|---|---|---|
| C1 Think OFF / ON pure decode median | `41.39` / `41.17 tok/s` | **`40.85` / `42.04 tok/s`** |
| Hard-20 Think OFF / ON | `20/20` / `17/20` | **`20/20` / `18/20`** (`h20 PASS`) |
| Hard-20 avg TTFT OFF / ON | `297.0` / `244.5 ms` | **`99.2` / `58.4 ms`** (`3.0×` / `4.2×` faster) |
| Distinct `C16` (`agg · ovl · med · TTFT p95`) | `154.6 · 169.6 · 10.4 · 1,636 ms` | **`158.1 · 172.2 · 10.9 · 1,262 ms`** |
| Shared `C16` (`agg · ovl · med · TTFT p95`) | `167.6 · 179.6 · 11.0 · 1,064 ms` | **`163.6 · 173.6 · 10.6 · 832 ms`** |
| Shared avg cache hit | `99.27%` | **`99.57%`** |
| Vision `med_ttft` / `med_decode` | `509.4 ms` / `53.28 tok/s` | `578 ms` / **`55.85 tok/s`** |
| Kernel / default pool | `860` zero-spill, `16 × 512K` FP16 | unchanged (`0` kernel/weight/`engine.cpp` changes) |
