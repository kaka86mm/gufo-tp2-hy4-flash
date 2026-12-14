# Hy4-Flash Dual Strix Halo (`gfx1151` + `XDNA2`) Panoramic Operator & Kernel Engineering Guide

**English** · [简体中文](OPERATOR_OPTIMIZATION_GUIDE.zh-CN.md) · [Optimization Timeline](OPTIMIZATION.md) · [Back to README](../../README.md)

> **Scope**: `b48 -> b83-step30` (`v0.1.0 -> v0.8.0`, Steps 1–30)\
> **Hardware**: 2× AMD Ryzen AI MAX+ 395 (`gfx1151` RDNA 3.5 40 CU / 20 WGP + `RyzenAI-npu5` XDNA2 50-TOPS NPU + 128 GB LPDDR5X-8000 unified memory per host, dual-cable USB4/TB4 RDMA `usb4_rdma0`)\
> **Core Contract**: **100% Mathematically Lossless** — the `156.8 GiB Q4_K_M` trunk GGUF weights and `TargetHead()` (`Q8_0`) verification head remain completely untouched, greedy output parity is locked to `sha256=6f6094b2c58153a6`, and all `49/49` API + 4K multimodal regression gates pass with 0 failures. Production keeps FP16 MLA KV as default and now ships the lossless `layout 7` FP16 SWA checkpoint trim (`4,607 -> 512` window rows) plus mixed-load speculative riders, the 96-row `UseArF16` verify cap (`+8.1%` at `conc 12`), the `Bf16GemmWmmaHy4V2` fused-epilogue ViT GEMM (`-25.7%` GEMM+EPI) and the physics-tightened sampled Top-4 tree, while `Q8_0` KV (`HY4_KV_Q8=1`), `C=2..6` batched mini-tree (`HY4_STEP28_BATCH_TREE=1`) and the two Step 30 opt-ins — `HY4_DFLY_Q4K=1` (`Q4_K` DFly2 backbone mirrors) and `HY4_STEP30_NPU_ARENA2=1` (XDNA2 NPU Arena-2, `207` ops, `1,296 MiB`) — stay strictly opt-in (see falsified assumptions #12–#17 in §11.1).

---

## Table of Contents

1. [First Principles: Strix Halo Hardware Boundaries & Model Compute Profile](#1-first-principles-strix-halo-hardware-boundaries--model-compute-profile)
2. [Architectural Philosophy: Four-Regime `T` Operator Dispatch](#2-architectural-philosophy-four-regime-t-operator-dispatch)
3. [Compiler Discipline & Static Zero-Spill ELF Engineering](#3-compiler-discipline--static-zero-spill-elf-engineering)
4. [Dense & Quantized Linear Projections: Three-Tier Kernels & Horizontal Fusion](#4-dense--quantized-linear-projections-three-tier-kernels--horizontal-fusion)
5. [512-Expert Sparse MoE Kernels (50% of Trunk Compute & Bandwidth)](#5-512-expert-sparse-moe-kernels-50-of-trunk-compute--bandwidth)
6. [Hybrid Attention (30 SWA + 12 Sparse MLA) & Register-Resident Indexer](#6-hybrid-attention-30-swa--12-sparse-mla--register-resident-indexer)
7. [Hyper-Connection Residual Transitions (iHC), Self-Clearing RDMA Stages & Glue Elimination](#7-hyper-connection-residual-transitions-ihc-self-clearing-rdma-stages--glue-elimination)
8. [Speculative Decoding Operator Stack: DFly2 Block-Diffusion Drafter & Zero-DRAM Vocab Heads](#8-speculative-decoding-operator-stack-dfly2-block-diffusion-drafter--zero-dram-vocab-heads)
9. [Breaking the 118 W GPU Power Wall: 88-Op XDNA2 NPU Offload & Bridge Kernels](#9-breaking-the-118-w-gpu-power-wall-88-op-xdna2-npu-offload--bridge-kernels)
10. [Vision ViT WMMA Kernel Engineering: `Bf16GemmWmmaHy4` + `64×64` `exp2f` `FusedAttentionHy4Wmma`](#10-vision-vit-wmma-kernel-engineering-bf16gemmwmmahy4--6464-exp2f-fusedattentionhy4wmma)
11. [Counter-Intuitive Negative Results & Three-Tier Lossless Precision Gates](#11-counter-intuitive-negative-results--three-tier-lossless-precision-gates)
12. [Panoramic Operator Source Reference Table](#12-panoramic-operator-source-reference-table)

---

## 1. First Principles: Strix Halo Hardware Boundaries & Model Compute Profile

Optimal kernel engineering begins by reconciling **silicon microarchitecture ceilings** with **Hy4-Flash tensor geometry** rather than applying generic discrete-GPU templates.

### 1.1 Four Microarchitecture Laws on `gfx1151` (RDNA 3.5)

1. **Native Wave32 & 20-WGP / 40-CU Topology**:
   - Each WGP pairs 2 CUs (`4` SIMD32 units). Every warp primitive (`__shfl_xor`, `ds_bpermute`, ballot masks) executes natively at **32 lanes**; Wave64 assumptions waste half the lanes or mis-stride reductions.
2. **VGPR Residency Cliffs (Latency-Hiding Capacity)**:
   - Each RDNA 3.5 SIMD32 provides a `128 KiB` VGPR file (`32,768` scalar 32-bit VGPRs), a **`256 VGPR`/thread** hardware ceiling, and up to **16 waves/SIMD**:
     - `<= 64 VGPR`: `16` waves/SIMD (full occupancy — ideal for GEMV, norms, vocabulary heads, fused glue)
     - `65..128 VGPR`: `8–16` waves/SIMD (decode MoE sweet spot: `routed_f16_small512_kernel` at `98–124 VGPR` achieves `48` waves/WGP)
     - `129..170 VGPR`: `~12` waves/SIMD (prefill WMMA & attention sweet spot: `<128,128,4,4>` at `140–164 VGPR`, `MlaPrefillFastKernel` at `167 VGPR`)
     - `171..192 VGPR`: `10` waves/SIMD (unlocks **2 × 512-thread WGs/WGP**: `2 × 16 = 32 <= 40` waves/WGP)
     - `193..256 VGPR`: `8` waves/SIMD (`1 × 1024-thread` WG owns the entire WGP)
     - **`> 256 VGPR` (Scratch Spill)**: spills per-lane state to unified LPDDR5X DRAM, causing **30%–300% regressions**. Active paths enforce **`vsp = 0, ssp = 0`**.
3. **LDS (Shared Memory) Capacity (`64 KiB / WGP`)**:
   - Both CUs in a WGP share `64 KiB` LDS. Requesting `> 32 KiB` caps residency to **1 WG/WGP**; keeping LDS `<= 32 KiB` (`2` WGs/WGP), `<= 21 KiB` (`3` WGs/WGP), or `<= 16 KiB` (`4` WGs/WGP) lets concurrent workgroups hide VMEM and barrier stalls.
4. **WMMA Rate & Online Dequantization Duty Cycle**:
   - On `gfx1151`, `v_wmma_f32_16x16x16_f16` and `v_wmma_i32_16x16x16_iu8` execute at the **same 32-cycle rate** (INT8 offers no 2× instruction throughput advantage).
   - Unpacking GGUF `Q4_K` / `Q6_K` / `Q8_0` superblocks via VALU bit-shifts and scale/min math yields an effective sustained Matrix Core duty cycle cap of **`~63%`**.

### 1.2 The `118 W` APU Package Power Wall & Dual Rooflines

Live `rocm-smi` telemetry separates short-pulse decode physics from sustained prefill physics:

| Execution Regime | Package Power | Measured GPU `sclk` | Single-Rank FP16 WMMA Peak | Primary Bottleneck |
|---|---:|---:|---:|---|
| **Decode / Short Pulse (`< 50 ms`)** | `45–95 W` | **`2,750–2,900 MHz`** | `50.0–52.7 TFLOP/s` | **LPDDR5X bandwidth (`~212 GB/s`) + micro-launch / sync / collective latency** |
| **Sustained Long Prefill (`16K–128K`)** | **`118.03 W` (clamped)** | **`2,181 MHz` (SMU locked)** | **`35.73 TFLOP/s`** | **Total Matrix Core + VALU dequant instructions under the `118 W` power budget** |

Per `T = 4,096` prefill chunk, each TP2+SP2 rank executes **`58.1 TFLOP`** of irreducible WMMA math (`4.59` `attn.proj` + `7.88` `attn.core` + `16.10` `attn.out` + `29.0` 512-expert MoE/Dense FFN + `0.50` `engram`):
- 100% ideal zero-overhead floor: `58.1 / 35.73 = 1,626 ms`;
- Realistic **GPU-only physical roofline** (~63% dequant duty cycle + ~300 ms RDMA/Engram/Indexer tail): **`~2,850–2,950 ms/chunk` (`~1,390–1,435 tok/s`)**.
- Consequently, optimization followed two orthogonal tracks:
  1. **GPU Kernel Mastery**: compress chunk latency from `4,940 ms` down to **`2,858–2,980 ms`** (~97% of the GPU-only roofline) while rebuilding decode across batch regimes;
  2. **Heterogeneous Silicon Offload**: wake the on-die **50-TOPS XDNA2 NPU** (`2.00 GiB` Tier-0 arena, `88` `Q8_0` operators) outside the GPU clock clamp to push cold prefill to **`1,458.3 tok/s`** and mixed prefill to **`1,109.6 tok/s`**.

---

## 2. Architectural Philosophy: Four-Regime `T` Operator Dispatch

Hy4-Flash serves **single-stream decode / tree speculation (`T = 1..12`)**, **6-session concurrent verification (`T = 6..24..64`)**, **mixed prefill-beside-decode (`T = 513..518`)**, and **solo long-context prefill (`T = 1024..4096`)**. Because no single kernel can be optimal across three orders of magnitude in `T`, the engine dispatches across four specialized regimes:

```mermaid
flowchart TD
    In["Input Batch Rows T (Tokens / Verify Rows)"] --> D1{"T <= 8 ?"}
    D1 -->|"Yes (1-step / DFly2 N=8 / 6x prose k=0)"| R1["Regime I: Register-Resident Wave32 SIMT GEMV<br/>hy4_gemv / split_gemv (kSlices=1/2/4/8)<br/>3-way triple / 2-way pair / swiglu<br/>Direct FP32 · 27-94 VGPR · 24-32 waves/CU"]
    D1 -->|"No"| D2{"9 <= T <= 64 ?"}
    D2 -->|"Yes (12-node tree verify / 6x batch T=18..24)"| R2["Regime II: High-Occupancy Small WMMA + Split-K=2<br/>dense_f16_small3 / dense_f16_small_sk2 (80-160 WGs)<br/>MoE: routed_f16_small512 (3 WGs/WGP, 98-124 VGPR)<br/>Attn: kSplitD=8 + prune_exact_reg + head_argmax_wmma"]
    D2 -->|"No"| D3{"512 <= T < 1024 ?"}
    D3 -->|"Yes (BesideDecodersSlice=512 mixed T=516)"| R3["Regime III: Single-Pass Mixed Prefill + 512-Row XDNA2 Split<br/>NPU: first 512 prompt rows run kAttnGate (1 band)<br/>GPU: trailing 1..6 decode rows + single-pass wv_b+wo<br/>ChunkArgmax restricted to decode tail rows"]
    D3 -->|"No (T >= 1024 cold prefill)"| R4["Regime IV: TP2+SP2 Halving + 88-Op XDNA2 Full Offload<br/>Sequence split Rank0 [0..2047] | Rank1 [2048..4095]<br/>GPU: HalfPrefillGemm<128,128> + GU160/DN160_2WG<br/>Attn: absorb_q_128x512 + SwaPrefill128 + MlaPrefillFast<br/>NPU: 42x attn_gate + 4x engram_kv + 42x wo in parallel"]
```

---

## 3. Compiler Discipline & Static Zero-Spill ELF Engineering

### 3.1 Strip `-g` from Device Targets: `-O3 -g0` (Never `-ffast-math`)
- **Root Cause**: CMake `RelWithDebInfo` passes `-O2 -g` to `hipcc`. In the AMDGPU LLVM backend, DWARF variable-tracking metadata pins lifetimes across inner dequantization loops, inflating WMMA kernels by `20–40 VGPR` and causing spills.
- **Rule**: [`CMakeLists.txt`](../../src/models/hy4_flash/CMakeLists.txt) and [`extension.cmake`](../../src/models/hy4_flash/extension.cmake) compile all HIP device libraries explicitly with `-O3 -g0 -U_FORTIFY_SOURCE`, while **never enabling `-ffast-math`** (preserving exact IEEE-754 `sinf/cosf/expf` for long-context RoPE and softmax stability).

### 3.2 Static `.hip_fatbin` ELF Register Audit Loop
Every kernel change is audited by dumping `.hip_fatbin` (`llvm-objcopy --dump-section=.hip_fatbin`), walking every offload bundle's `.hsaco`, and inspecting `llvm-readelf --notes` for `.vgpr_count`, `.sgpr_count`, `.group_segment_fixed_size`, and `.vgpr_spill_count == 0, .sgpr_spill_count == 0`.

### 3.3 Four Proven Register & LDS Compression Techniques
1. **Selective Scalarization with `106 SGPR` Ceiling Guard**:
   - Lift uniform base pointers, strides, and quant enums to SGPRs via `__builtin_amdgcn_readfirstlane`.
   - **Boundary Guard**: RDNA 3.5 caps wave SGPRs at `~106`. In [`hy4_gemv.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_gemv.hip.cpp#L153-L435), carrying 2nd/3rd matrix pointers at `kCols = 16` pushed SGPRs past `106` (`ssp > 0`); gating multi-matrix parameters behind `constexpr bool kMultiMat = !kSwiGLU && (kCols <= 8)` restored `0 SGPR spill`.
2. **Dropping Redundant Software Prefetch Registers in Wide Tiles**:
   - In [`routed_f16_160_dn_2wg_kernel`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp#L2444) (`Q6_K` `down_exps`), holding `next` superblock prefetch registers consumed `210 VGPR` (1 WG/WGP). Dropping redundant `next` registers and writing two 80-slot coalesced FP16 passes cut register pressure by `-42` to **`168 VGPR`**, crossing `<= 192 VGPR` to unlock **2 WGs/WGP**.
3. **In-Place FP16 Epilogue LDS Reuse**:
   - In [`routed_f16_small512_kernel`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp#L2941), reusing the input shared-memory slab in `_Float16` for `!kPair && kOutHalf` epilogue writeback halved LDS from `16,960 B` to **`8,512 B`**, enabling **3 WGs/WGP (`48` waves/WGP)** at `98–124 VGPR`.
4. **`#pragma clang fp contract(off)` for Cross-Host Determinism**:
   - Device-side quantization kernels such as [`Hy4QuantizeQ8_0ToQ4KKernel`](../../src/models/hy4_flash/kernels/rocm/hy4_layer.hip.cpp#L910) disable FMA contraction so both TP2 ranks produce bit-identical `Q4_K` mirrors.

---

## 4. Dense & Quantized Linear Projections: Three-Tier Kernels & Horizontal Fusion

### 4.1 `T = 1..8`: Wave32 Register-Resident GEMV, 3-Way Fusion & Narrow-`K` Pruning
Implemented in [`hy4_gemv.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_gemv.hip.cpp#L153-L845):
- **Kernel Structure**: `gemv_kernel<kType, kCols, kSwiGLU, kSlices>` and `split_gemv_kernel` stream quantized weight blocks (`Q8_0`/`Q4_K`/`Q6_K`) coalesced across 32 lanes while keeping `1..8` FP32 activation columns in registers (`__shfl_xor` reduction, zero row-padding waste, zero FP16 input conversion launch).
- **3-Way / 2-Way Horizontal Matrix Fusion (Step 14)**:
  - `hy4_gemv_triple` concatenates `wq_a` (`1536`), `wkv_a_mqa` (`576`), and sparse-layer `indexer_attn_k` (`128`) into one logical row space `[0 .. m0+m1+m2)`, reading `x` once and cutting **54 small kernel launches** per decode step.
- **Narrow-`K` Empty-Slice Pruning (Step 15, [`hy4_gemv.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_gemv.hip.cpp#L791-L845))**:
  - Scaling `kSlices` dynamically (`1 / 2 / 4 / 8` for `k <= 256 / 512 / 1024 / >1024`) eliminates 50%–75% empty threadgroup slices across all 40 MoE `routed_down` (`k = 1024`) and `shared_down` (`k = 512`) layers with **0-bit-diff**.

### 4.2 `T = 9..64`: Small-Batch Multi-Matrix WMMA & `80–160 WG` Split-K=2
Implemented in [`hy4_f16_mm.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp#L663-L1486):
- **Why Split-K=2 Matters**: At `T = 16..24`, narrow projections (`wq_b + idx_q_b` = `40` 64-row blocks; `routed_down` = `48` blocks) launch only `2` blocks per WGP and suffer tail wave drain.
- **Design**:
  - `dense_f16_small3_kernel` provides 3-way horizontal fusion (`17 <= T <= 64`, respecting `DenseMatmulN`'s `T = 17` FP16/FP32 boundary for **0-bit-diff**);
  - `dense_f16_small_sk2_kernel` splits `K >= 1024` into 2 K-halves (`80` WGs on `wq_b + idx_q_b`, `96` WGs on `routed_down`) with in-kernel atomic last-finisher reduction (`Small3Sk2Scratch::kMaxBlocks = 160u`, zero extra reduction launch, **0-bit-diff**);
  - Expanding `dense_f16_small_swiglu_kernel` scratch capacity to `160` blocks fuses `blk.0` TP2 `ffn_gate + ffn_up` (`108` blocks) + SwiGLU into a single launch.

### 4.3 `T >= 512`: Dual-Occupancy `<128,128,4,4>` Prefill WMMA
Implemented in [`prefill_fp16.hip`](../../src/families/qwen/kernels/prefill_fp16.hip#L849-L865):
- Re-tiling `Q8_0` prefill GEMM from `<128,256,4,4>` (`256 VGPR, vsp = 2`) to `<128,128,4,4>` (`140–164 VGPR, 32 KiB LDS`) eliminates register spills and sustains **2 concurrent WGs/WGP**.

---

## 5. 512-Expert Sparse MoE Kernels (50% of Trunk Compute & Bandwidth)

Hy4-Flash runs 40 high-sparsity MoE layers (`512` routed experts, `Top-16` active + shared expert, `latent = 1536`, TP2 `local_ff = 768`).

### 5.1 Zero-Host-Sync GPU Routing & Tile Scheduling
1. **Single-Warp Top-16 Selection**: [`router_topk_warp512_kernel`](../../src/models/hy4_flash/kernels/rocm/hy4_router.hip.cpp#L39) holds `16` expert logits per lane across 32 lanes (`32 × 16 = 512`), performing bias adjustment, Top-16 selection, and normalization entirely in registers via butterfly shuffles.
2. **On-GPU Tile Table Builder**: [`f16_routed_tiles_gpu_kernel`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp#L2800) and [`moe_prep_and_narrow_f16_kernel`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp#L2843) pack active `(token, slot)` pairs into fixed-slot `moe_tiles_` schedules with **zero host D2H sync**, reusing the same schedule across `gate_exps/up_exps` and `down_exps`.

### 5.2 Asymmetric Tile Geometry Across Prefill vs. Decode

| Workload Regime | Expert Hit Distribution | Kernel ([`hy4_f16_mm.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp)) | Slot Width / Threads | VGPR / LDS / Residency | Bottleneck Solved |
|---|---|---|---|---|---|
| **Long Prefill `T >= 1024`**<br>(SP2 `T0 = 2048`/rank) | `32,768` hits; hot experts receive `150–300+` rows | GU: `routed_f16_160_512_kernel<Q4K>`<br>DN: `routed_f16_160_dn_2wg_kernel<Q6K>` | **`160` slots**<br>GU: `1024` thr<br>DN: `512` thr | GU: `186 VGPR, 46.7KB` (1 WG)<br>DN: **`168 VGPR`, 46.7KB (2 WGs/WGP)** | `160`-slot tiles cut hot-expert weight re-reads by >25%; `168 VGPR` unlocks 2-WG latency hiding on `Q6_K` Down |
| **Decode / Verify `T = 2..64`**<br>(`6×48K` `T ≈ 20..23`) | `320` hits scatter across ~180 experts (**`1–4` rows/expert**) | GU & DN:<br>**`routed_f16_small512_kernel`** | **`16` slots**<br>`512` thr | **`98–124 VGPR`**<br>**`8.2–8.5 KiB` LDS**<br>**3 WGs/WGP (48 waves)** | Avoids >96% zero-padding in 128-slot tiles; triples wave residency + `Q6_K` prefetch (`-10.7 ms/round`) |

### 5.3 Verified Negative Result (Step 23): Mid-`T` Small-Tile MoE Is Bandwidth Bound, Not Occupancy Bound

Between `T = 64` and `T = 512` there is a tempting operating point: large enough that the `16`-slot decode tiles look wasteful, small enough that the `160`-slot prefill tiles look over-provisioned. Step 23 (`v0.5.1` · `b73-step23-ttft2`) tried to fill it by extending `hy4_f16_routed_coalesced_16/32` into `T = 65..255` (non-SP2) and `T <= 512` (SP2).

1. **What was tried**: a dispatch widening that routed mid-`T` MoE through the small coalesced tiles instead of the `128`/`160`-slot tiles, on the theory that `T = 72..504` carries `1–4` rows per hot expert and therefore wastes most of a `128`-slot tile on zero padding.
2. **What was measured**: a same-boot ABBA regression of **`+2.1% .. +12.3%`** across the whole `T = 65..512` window, in both the non-SP2 and SP2 shapes.
3. **Why it regressed**: at this batch size the MoE is **LPDDR5X expert-weight bandwidth bound**. A `128`/`160`-slot tile reads each *active* expert's `gate/up/down` weights **strictly once** and absorbs the padding in that single pass; splitting the same hot experts across several small tiles makes each of them re-read its own weight block, so total weight traffic rises by the number of extra tiles even though wasted WMMA rows fall.
4. **Decision**: cleanly reverted — no `hy4_f16_mm.hip.cpp` template or dispatch threshold from Step 23 survived, and all `24/24` Hy4 LLM `.hip.cpp` device objects keep their `b72` `.text` sections.
5. **Reusable rule**: below `T = 512`, tile width trades against expert-weight re-reads, and re-reads always lose. Padding waste is only worth attacking when the alternative does not multiply weight traffic (e.g. the `16`-slot decode tiles, which win because decode is per-token weight streaming, not slab reuse).

### 5.4 Modulo-Free Vectorized Weighted Sum
- [`moe_wsum_16x1536_fast_kernel`](../../src/models/hy4_flash/kernels/rocm/hy4_dense.hip.cpp#L209) (`69–77 VGPR, 0/0 spill`) template-specializes `(n_used = 16, latent = 1536)` with 128-bit `uint4` loads to eliminate 64-bit integer `/ %` instructions.

---

## 6. Hybrid Attention (30 SWA + 12 Sparse MLA) & Register-Resident Indexer

### 6.1 `absorb_q_128x512_kernel`: Single-Pass Matrix Absorption + Exact RoPE
- Located in [`hy4_proj_gemm.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_proj_gemm.hip.cpp#L603) (`174 VGPR, 40 KiB LDS, 0/0 spill`): one 1024-thread WG computes all `512` `kv_lora` absorbed columns plus `64`-dim non-fast-math RoPE across `128` tokens using wave-private LDS transpose slices, reading the `67.1 MB` `b_q_` tensor only once.

### 6.2 Sliding-Window Attention (`SwaPrefill128Kernel` & Zero-Spill Decode `kSplitD = 8`)
- **Prefill (`T >= 512`)**: [`SwaPrefill128Kernel`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_fused.hip.cpp#L1310) (`192 VGPR, 59,136 B LDS, 0/0 spill`) packs `16 queries × 8 GQA heads = 128` rows per 1024-thread WG sharing the `512 + 16` KV window in LDS with strided KV software prefetch.
- **Decode (`1 <= T <= 64`)**: Lowering `use_b3` to `T >= 1` in [`hy4_mla_fused.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_fused.hip.cpp#L111) retires the spilling `kSplitD = 4` branch (`256 VGPR, vsp = 10`) in favor of zero-spill **`kSplitD = 8` (`185 VGPR, 0/0 spill`)**.

### 6.3 Sparse MLA & Register-Resident Indexer Pruning
1. **32-Wave `MlaPrefillFastKernel` ([`hy4_mla_fused.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_fused.hip.cpp#L1096))**: stages gathered sparse KV directly in registers (eliminating `18.7 KiB` of `kt` LDS) and reduces in wave-private `ws[kSplitD]` (`10,240 B` LDS, `167 VGPR` -> **4 WGs/WGP = 32 waves/WGP**).
2. **Multi-Stream Decode `use_dec_batch_split8`**: preserves `n_splits = 4` (`84..192` zero-spill WGs) for `17 <= T <= 64` followed by exact FP32 Log-Sum-Exp [`MlaSplitCombineF32`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_fused.hip.cpp#L877).
3. **Register-Resident `prune_exact_reg_kernel<kMulti>` ([`hy4_indexer.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_indexer.hip.cpp#L3126))**: pins `128`-dim `iq` queries in registers with 2-way double-buffered FP16 pool prefetch (`190 VGPR, 4 KiB LDS, 0/0 spill`, cutting `idx.prep` from `29 ms` to `1.0 ms`).

---

## 7. Hyper-Connection Residual Transitions (iHC), Self-Clearing RDMA Stages & Glue Elimination

1. **5-Step Single-Kernel iHC Transition `hc_step_fused_1024_kernel` ([`hy4_dense.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_dense.hip.cpp#L2612))**:
   - Fuses `FP16 peer sum + post_norm + hc_post_mix + 4-stream hc_reduce + next-sublayer rms_norm + FP16 quantize` over the `4 × 3072 = 12,288`-float residual state in **one launch** (`13–19 VGPR, 1.3 KiB LDS, 0/0 spill`), eliminating 4 full-state DRAM round-trips per sublayer.
2. **Self-Clearing TP2 RDMA Stage Without `hipMemsetAsync` ([`hy4_dense.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_dense.hip.cpp#L1931-L2115), [#L2829-L2945](../../src/models/hy4_flash/kernels/rocm/hy4_dense.hip.cpp#L2829-L2945))**:
   - Single-WG stages store `ready` directly with `__ATOMIC_RELEASE`; multi-WG stages have the last arriving WG (`old == gridDim.x - 1`) reset `arrivals = 0` before publishing `ready`, eliminating ~95 `hipMemsetAsync` driver submissions per decode round.

---

## 8. Speculative Decoding Operator Stack: DFly2 Block-Diffusion Drafter & Zero-DRAM Vocab Heads

### 8.1 Dual-Track Vocabulary Head Kernels (`120,832 × 3072`, `60,416` rows/rank)
1. **Dedicated `Q4_K` Drafter Mirror + `head_q4k_gemv_kernel` (Step 14, [`hy4_f16_mm.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp#L3644))**:
   - [`Hy4QuantizeQ8_0ToQ4KKernel`](../../src/models/hy4_flash/kernels/rocm/hy4_layer.hip.cpp#L910) mirrors a `Q4_K` draft head at startup (`-47%` head traffic: `98.5 -> 52.2 MB/rank`), while `TargetHead()` stays untouched in `Q8_0`.
   - `head_q4k_gemv_kernel<1..6, kTop2>` (`49–76 VGPR`, `24–32 waves/CU`) assigns 1 vocab row per Wave32 and computes Top-1 or Top-2 + partial softmax on-chip without writing `[T, V]` logits to DRAM.
2. **Zero-DRAM In-LDS `TargetHead` `head_argmax_quant_wmma_kernel` (Step 6, [`hy4_f16_mm.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp#L3396))**:
   - Evaluates `[16, 64]` WMMA vocab tiles in registers and reduces `(max_val, best_id)` in LDS via `ds_bpermute`, saving `23 MB` of DRAM logit traffic per verify round (falling back to full logits automatically when `need_full_logits == true`).

### 8.2 DFly2 5-Layer Block-Diffusion Drafter Fusion
1. **`DflyMlaBlockKernel` ([`hy4_mla_fused.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_fused.hip.cpp#L1829), `177–178 VGPR, 0/0 spill`)**: computes `8 tokens × 4 heads = 32` rows per WG with WMMA directly over trunk FP16 KV + block KV.
2. **`dfly_residual_norm_f16_kernel` ([`hy4_layer.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_layer.hip.cpp#L684), `30–32 VGPR`)**: fuses deferred peer sum + `post_proj_norm` + residual add + next-layer FP16 RMSNorm across all 10 DFly2 transitions.
3. **Batched Feature Prep (`18 -> 2` Launches) + Pinned Async H2D + Rank-0 PLD (Step 15, [`hy4_layer.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_layer.hip.cpp#L1001-L1092))**:
   - [`dfly_fuse_prep_batch_kernel`](../../src/models/hy4_flash/kernels/rocm/hy4_layer.hip.cpp#L1001) (`9 VGPR`) and [`dfly_fuse_gate_batch_kernel`](../../src/models/hy4_flash/kernels/rocm/hy4_layer.hip.cpp#L1032) (`9 VGPR`) process all 6 concurrent sessions via a device pointer table (`fuse` stall `-87.5%: 0.48 -> 0.06 ms`), while single-roundtrip slot `AllReduce` piggybacks Top-1/Top-2, confidence, and Rank-0 neuro-symbolic 3-gram PLD proposals.

---

## 9. Breaking the 118 W GPU Power Wall: 88-Op XDNA2 NPU Offload & Bridge Kernels

```mermaid
sequenceDiagram
    autonumber
    participant GPU as "gfx1151 GPU Stream"
    participant Host as "WB Coherent Staging (4-Thread Copy)"
    participant NPU as "XDNA2 NPU (88-Op 2.00 GiB Arena)"

    Note over GPU,NPU: Startup: hy4_npu_encode_q8_weights_kernel encodes 88 Q8_0 matrices (42x attn_gate + 4x engram_kv + 42x wo) into NPU arena
    GPU->>Host: hy4_npu_pack_a_f16_kernel packs activations into WB coherent memory
    par GPU runs Attention / 2nd-half SWA / wv_b / Decode Tail Rows
        Note over GPU: SwaPrefill128 / MlaPrefillFast / wv_b / Decode Tail Rows
    and XDNA2 NPU executes bfpgemm block-FP16 matrix tiles asynchronously
        Host->>NPU: 4-thread ParallelMemcpy (>=2 MiB) + cached command submission
        NPU-->>Host: Writes BF16 tiled output into Coherent BO
    end
    Host->>GPU: hy4_npu_attn_gate_epilogue_f16 / hy4_npu_linear_epilogue_f32 unpacks + fuses sigmoid gate or residual add
```

1. **GPU Bridge Kernels ([`hy4_npu.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_npu.hip.cpp))**:
   - [`hy4_npu_encode_q8_weights_kernel`](../../src/models/hy4_flash/kernels/rocm/hy4_npu.hip.cpp#L54) encodes `88` `Q8_0` matrices (`2,045.25 MiB <= 2.00 GiB` hardware pool) into XDNA2 `bfpgemm` tiles in `~430 ms` at startup.
   - [`hy4_npu_attn_gate_epilogue_f16_kernel`](../../src/models/hy4_flash/kernels/rocm/hy4_npu.hip.cpp#L183) and [`hy4_npu_linear_epilogue_f32_kernel`](../../src/models/hy4_flash/kernels/rocm/hy4_npu.hip.cpp#L243) (`8–19 VGPR, 0/0 spill`) fuse BF16 tile unpacking directly with Sigmoid gating, bias, or vectorized FP16 in-place addition.
2. **Dual-IOMMU Safety, Input-Space Engram RS & Mixed `T = 516` Heterogeneous Split**:
   - Uses Write-Back cached `hipHostMallocCoherent` + 4-thread parallel copy (`>= 2 MiB`) to avoid Strix Halo `amdgpu` GPUVM + `amdxdna` SMMU dual-IOMMU zero-copy page faults while avoiding uncached WC host-read stalls.
   - Compresses Engram cross-host traffic `10×` via input-space FP16 Reduce-Scatter (`251.7 -> 25.2 MiB`), and on mixed `T = 516` (`512` prefill + `4` decode) runs the `512` prompt rows on XDNA2 NPU in parallel with GPU decode tail rows (`min_slice_out_rows = 1024`, lifting mixed prefill `+46.0%` to **`1,109.6 tok/s`**).

---

## 10. Vision ViT WMMA Kernel Engineering: `Bf16GemmWmmaHy4` + `64×64` `exp2f` `FusedAttentionHy4Wmma`

The SigLIP ViT (`mmproj-Hy4-flash-bf16.gguf`, `1.0 GB`) runs entirely in `BF16` on the same `gfx1151` die as the LLM trunk, but its kernel profile is completely different from the LLM: a handful of fixed, dense `BF16 × BF16 -> F32` shapes per image. Step 22 (`b72-step22-ttft`) replaced the library calls with two hand-written WMMA kernels in [`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip); Step 23 (`v0.5.1` · `b73-step23-ttft2`) replaced the attention kernel again with the `256×64` V3 design in §10.5.

### 10.1 Root Cause: `hipblasGemmEx` Silently Falls Back to Scalar FMA

1. **Symptom**: at `1024×1024` input the ViT alone burned `1,244.9 ms` of GPU kernel time; at `2048×2048` it burned `7,774.2 ms` — far above the Matrix Core budget implied by the FLOP count.
2. **Diagnosis with `rocprofv3`**: every `hipblasGemmEx(BF16 × BF16 -> F32)` call site resolved to **`Cijk_..._ISA000_..._FMA_MT64x32x8`**, a generic **scalar FMA** kernel — no `v_wmma` instructions at all. ROCm 7.2.4's `gfx1151` Tensile logic simply had no tuned `BF16` solution for these shapes, so it dispatched the assembly (`ISA000`) fallback instead of reporting an unsupported configuration.
3. **Consequence**: `111` GEMMs cost `894.9 ms` (`1024×1024`) and `3,369.4 ms` (`2048×2048`) at a small fraction of the achievable Matrix Core rate. The same trap applies to `hipblasLt` on this APU: **always confirm the dispatched kernel name in `rocprofv3` before trusting a library GEMM**.

### 10.2 `Bf16GemmWmmaHy4`: `128×128×32` BF16 WMMA GEMM

1. **Tile geometry**: `128×128×32` macro tile (four `16×16×16` WMMA steps in `K` per LDS fill stage), sized so that one workgroup keeps `3` WGs/WGP resident under a `20 KiB` LDS budget.
2. **`80 B` bank-conflict-free LDS stride**: the `BF16` K/V and A/B staging slabs are padded to a `80 B` stride (`40` halfwords), matching the `32`-bank × `4 B` LDS layout so that a `uint4` (`128-bit`, `8` halfword) per-lane read never maps two lanes to the same bank group across a wave.
3. **`uint4` global loads + `wmma_f32_16x16x16_bf16_w32`**: `128-bit` coalesced global reads feed the tiles while accumulation stays `F32` in the fragment, so the ViT output distribution is unchanged relative to the reference `hipBLAS` path.
4. **ELF audit**: **`VGPR = 138, SGPR = 20, LDS = 20480 B, SCR = 0, VSP = 0, SSP = 0`** — `138 VGPR` stays inside the `129..170` band (12 waves/SIMD) and `20 KiB` LDS keeps `3` concurrent workgroups per WGP.
5. **Result**: `111` GEMMs **`894.9 -> 146.9 ms` (`6.09×`)** at `1024×1024` and **`3,369.4 -> 605.8 ms` (`5.56×`)** at `2048×2048`.

### 10.3 `FusedAttentionHy4Wmma`: `64×64` Tile, Q-in-Registers, `exp2f`, Full Unroll

1. **Tile & waves**: a `64×64` KV tile with **4 waves / 128 threads**, so the softmax row reduction is a pure intra-wave `__shfl_xor` butterfly (no cross-wave barrier in the inner loop).
2. **Q hoisted in registers**: the query block for the current row set lives entirely in registers across the whole KV walk, removing its LDS round-trip and its bank pressure.
3. **`uint4` union LDS for K/V**: K and V share one 16 B-aligned union slab read through `uint4`, halving distinct LDS allocations and guaranteeing aligned `ds_read_b128` traffic.
4. **Base-2 `exp2f` softmax**: score scaling is folded into the `log2(e)` constant so the exponential becomes a single `exp2` instruction instead of `exp` + multiply.
5. **`SCR = 80 -> 0`**: the probability vector `prob_reg[32]` is now **fully unrolled**, so the compiler stops demoting a partially indexed array into scratch (`SCR = 80` before). Final ELF: **`VGPR = 179, SGPR = 22, LDS = 28928 B, SCR = 0, VSP = 0, SSP = 0`**.
6. **Result**: `27` attention calls **`284.5 -> 184.6 ms` (`1.54×`)** at `1024×1024` and **`4,142.9 -> 2,854.6 ms` (`1.45×`)** at `2048×2048`.

### 10.4 End-to-End Effect & Gates

| Stage | `1024×1024` | `2048×2048` |
|---|---:|---:|
| ViT GPU kernel time (all kernels) | **`1,244.9 -> 389.3 ms` (`3.20×`)** | **`7,774.2 -> 3,716.3 ms` (`2.09×`)** |
| End-to-end multimodal TTFT (same-boot ABBA, 100% identical outputs) | **`2,099.3 -> 1,312.0 ms` (`-37.5%`)** | **`10,692.7 -> 6,514.6 ms` (`-39.1%`, `-4.18 s`)** |

- **Mixed image + text**: `1024×1024 + 2K` text prefill TTFT drops **`3,358.8 -> 2,581.2 ms` (`-23.2%`)** in the same ABBA run.

- **Parity gate**: [`check_vit_parity.py`](../../benchmarks/check_vit_parity.py) scores `cos = 0.999965–0.999967` against the reference ViT with **0 NaNs** and exact newline tokens.
- **Lossless contract**: only the ViT path changed; the `156.8 GiB` trunk, `TargetHead()` and greedy hashes (`4/4` exact) are untouched, and the full-protocol gate stays **`49/49 PASS`**.
- **General rule extracted**: on Strix Halo, a fixed-shape `BF16` GEMM that a library dispatches to `..._ISA000_..._FMA_...` should be replaced by an explicit WMMA kernel with a bank-conflict-free LDS stride; the win is an order of magnitude in the GEMM and `1.5×` in attention, and the audit cost is one `rocprofv3` trace plus one ELF check.

### 10.5 `FusedAttentionHy4WmmaV3` (Step 23, `v0.5.1`): `256×64`, Zero LDS Score Round-Trip, Two Barriers per K-Tile

V2 was already `1.54×` over the scalar fallback, but `rocprofv3` still showed it as the dominant ViT kernel (`76.8%` of the `2048×2048` ViT budget) because of three self-inflicted costs: a `16 KiB` `p_lds.f32` score round-trip per K tile, a `stats` LDS buffer for the softmax moments, and `5` `__syncthreads()` per K tile. Step 23 (`v0.5.1` · `b73-step23-ttft2`) rebuilds it as `FusedAttentionHy4WmmaV3` (`kV3Queries = 256`, `kV3Threads = 512`) in [`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip):

1. **`256×64` tile, 16 waves / `512` threads per workgroup**: one workgroup covers `256` query rows against a `kKeys = 64` KV tile. The `16` waves amortise the **two** remaining per-tile `__syncthreads()` (down from `5` in V2) over 4× more query rows, and one WG per CU re-reads each K/V tile for a quarter of the queries, halving global K/V traffic per query.
2. **QK scores stay in VGPRs**: no `p_lds.f32`, no `stats` LDS. The row max becomes a single **width-16 butterfly of 4 `__shfl_xor` shuffles** per tile (V2 serialised 32 `exp2f` + 32 BF16 casts per row across 2 lanes), and each lane's partial denominator is reduced **once**, in the epilogue.
3. **`Exp2Fast` + `PackBf16Pair` transpose into a wave-private `sP`**: probabilities are produced by `Exp2Fast` (`v_exp_f32` inline asm) and packed round-to-nearest-even by `PackBf16Pair` into a wave-private `sP[16][16][24]` (`12,288 B`) tile, then consumed by `P×V` after only a `__builtin_amdgcn_wave_barrier()` — **zero `__syncthreads()` in the P×V step**.
4. **ELF audit**: **`VGPR = 242, SGPR = 23, LDS = 35,072 B, SCR = 0, VSP = 0, SSP = 0`** (`242 VGPR` stays inside the `193..256` single-WG-per-WGP band, and `35,072 B` LDS confirms `1` WG/CU by design). V2 remains `179 / 28,928 / 0 / 0 / 0`, `Bf16GemmWmmaHy4` `138 / 20,480 / 0 / 0 / 0`, the scalar FMA fallback `154 / 27,392 / 0 / 0 / 0`, and all `24/24` Hy4 LLM `.hip.cpp` objects are untouched.

| `rocprofv3`, `27×` ViT attention | `1024×1024` | TFLOPS | `2048×2048` | TFLOPS | vs V2 | vs scalar |
|---|---:|---:|---:|---:|---:|---:|
| **`FusedAttentionHy4WmmaV3`** (`256×64`) | **`114.1–116.7 ms`** | **`18.1`** | **`1,756.7–1,759.3 ms`** | **`19.0`** | — | — |
| `FusedAttentionHy4Wmma` V2 (`64×64`) | `185.2–187.8 ms` | `11.2` | `2,806.5 ms` | `11.7` | **`1.61×` / `1.60×`** (`-1.05 s`) | — |
| Scalar FMA fallback | `267.6–268.1 ms` | `7.7` | `4,117.9 ms` | `8.1` | — | **`2.31×` / `2.34×`** |

- **Parity**: `cos = 0.9999697, rel_l2 = 7.88e-3, 0 NaN` (`1024×1024`) and `cos = 0.9999676, rel_l2 = 8.11e-3, 0 NaN` (`2048×2048`); the `992×992` partial tail scores `cos = 0.9999625, 0 NaN`.
- **Total ViT kernel time**: **`7,774.2 -> 3,716.3 -> 2,522 ms`** (`b71 -> b72 -> b73`, **`3.08×`** overall) with the attention share falling `76.8% -> 69.6%`.
- **End-to-end TTFT (same-boot ABBA)**: `1024×1024` pure image **`2,214.6 -> 1,376.9 -> 1,323.8 ms`** (`-3.9%` vs V2, **`-40.2%` / `1.67×`** vs `OFF`); `1024×1024 + 2K` text **`3,687.8 -> 3,578.1 ms`** (`-3.0%`); `2048×2048` pure image **`10,835.2 -> 6,637.1 -> 5,604.4 ms`** (`-15.6%` vs V2, **`-48.3%` / `1.93×`** vs `OFF`).
- **Escape hatches**: `HY4_NO_STEP23` (whole step), `HY4_NO_STEP23_VITV3` (V3 -> V2 only), or the `/tmp/hy4-no-step23*` sentinel files.
- **General rule extracted**: the win came from removing *round-trips*, not from more waves — treating softmax scores as register state and giving each wave a private probability tile removes both the LDS slab and the barrier count, which is why a `256`-row tile beats a `64`-row tile even though both issue the same WMMA instructions.

### 10.6 Step 24 (`v0.5.2`) — Vision *Experience*: `256 MiB` Embedding LRU, Lockstep Multi-Image TP2 Data Parallel & a `16,384`-Patch Pool

Step 23 finished the ViT kernel. Step 24 makes the kernel *not run at all* when it does not have to, and makes it run **once per image per machine** when it does.

1. **Cross-request `256 MiB` embedding LRU** ([`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip)): the whole-image ViT output is memoized in a device-byte LRU capped at `kEmbedCacheMaxBytes = 256 MiB`, **decoupled from the KV prefix cache** — an agent re-sending the same screenshot, or a request whose prompt was already evicted from KV, still hits. A hit costs `1.3–5.2 ms` and **0 GPU launches** versus `27` attention + `111` GEMM dispatches.
   - The key is a `sha256` over the resized pixel buffer, `(width, height, pixel_bytes)`, the adapter `output_width`, and **all four ViT dispatch toggles** (`use_wmma_gemm`, `use_wmma_pv`, `use_wmma_v3`, `use_wmma_v35`). Because the cache is a memo of a pure function, an A/B toggle flip can never return an embedding produced by the other path; the reserved V3.5 bit is in the key precisely so that re-enabling the experiment cannot reuse a V3 embedding.
   - The cache is bypassed when an observer requests the per-stage trace (it must see every kernel) and an embedding larger than the whole budget is never cached (it would evict everything and then itself).
2. **Lockstep multi-image TP2 data-parallel ViT** (`EncodeImagesDataParallel`, [`engine.cpp`](../../src/models/hy4_flash/engine.cpp)): before Step 24 both ranks encoded **every** image, so an `N`-image prompt cost `N` encodes per rank. Now rank 0 encodes the even image of a pair, rank 1 the odd one, and each embedding crosses the RDMA window in `<= 24 MiB` chunks (`comm_->ExchangePartial`).
   - **Deadlock-free by construction**: the pair list comes only from the prompt layout and the session's encode state (identical on both ranks), both ranks advance on the **larger** of the pair's two byte counts so chunk counts match exactly, and every pair always runs its full chunked exchange — a rank that already cached the peer image still sends and receives, because skipping one collective is how a lockstep pair spins into a timeout.
   - **Asymmetric sizes are padded, not special-cased**: the smaller rank zeroes one `chunk_bytes` pad buffer once and reuses it for the tail; a chunk wholly inside its own embedding is handed over as a live pointer with no copy.
   - Both ranks insert the peer embedding into their own LRU afterwards (`AllocateEmbedding()` + `CacheEmbedding()`), so later chunks and re-encodes hit on either rank.
3. **`kWorkspacePoolMaxPatches`: `8192 -> 16384`**: a `2048×2048` image (`16,384` patches) used to miss the Step 21 pool and pay six `hipMalloc` + one `hipHostMalloc` + one **synchronous** H2D upload + six `hipFree` per call. `CachedBuffer::Ensure()` still grows lazily, so `1024×1024` never touches the larger slabs.
4. **`FastUploadPool` per-worker `worker_scratch`**: `UploadExpertCols` allocated a fresh `~2 MiB` vector per `~32 MiB` chunk — **~`7,200` `mmap`/`munmap` pairs and ~`3.6M` minor faults** per `LoadWeights()`. `ParallelForIndexed` now hands every participant (worker `wi`, or `workers.size()` for the caller) a stable slot and reuses that thread's buffer.

| Step 24 vision (same-boot ABBA) | `OFF` | `v0.5.2` | Delta |
|---|---:|---:|---|
| `1024×1024` ViT prefill, KV cache MISS (embedding LRU only) | `1,260.3 ms` | **`962.2 ms`** | **`-298.1 ms` / `-23.7%`** |
| `2048×2048` ViT prefill, KV cache MISS (embedding LRU only) | `5,395.7 ms` | **`2,907.0 ms`** | **`-2,488.6 ms` / `-46.1%` / `1.86×`** |
| `2×1024²` multi-image, **LRU OFF** (data-parallel ViT only) | `2,217.7 ms` | **`1,894.5 ms`** | **`-323.2 ms` / `-14.6%`** |
| `1024² + 512²` asymmetric, **LRU OFF** | `1,437.4 ms` | **`1,391.3 ms`** | **`-46.1 ms` / `-3.2%`** |
| `2×2048²` (`8,320` tok, `2` chunks), **LRU OFF** | `10,767.3 ms` | **`8,240.4 ms`** | **`-2,526.9 ms` / `-23.5%`** |

- **Parity**: every ABBA pair above is `exact_match=True`; the LRU and the data-parallel split change scheduling, never numerics.
- **Escape hatches**: `HY4_NO_STEP24` (whole step), `HY4_NO_STEP24_VITPOOL`, `HY4_NO_STEP24_VITCACHE`, `HY4_NO_STEP24_IMGDP`, or the `/tmp/hy4-no-step24`, `/tmp/hy4-no-step24-vitpool`, `/tmp/hy4-no-step24-vitcache`, `/tmp/hy4-no-step24-imgdp` sentinel files.
- **General rule extracted**: for a fixed-shape vision sidecar, the cheapest kernel is the one you do not launch. A content-addressed memo whose key covers every dispatch toggle is strictly safer than a kernel-level optimization, because it can only ever skip work that would have reproduced the same bytes — and once the memo is in place, splitting the remaining encodes across the two ranks is pure win as long as the exchange is provably lockstep.

### 10.7 Step 25 (`v0.5.3`) — Single High-Res Image TP2 Parallel ViT: `8` Heads/Rank, a `2160 + 2144` FFN Split and a Commutative BF16 AllReduce

Steps 22–24 optimized **how** the ViT computes; Step 25 changes **which rank** computes it. Step 24's data parallelism halves the cost of many images but cannot help a **single** large image, which is exactly the request shape where the ViT dominates TTFT: at `2048²`, one rank ran all 27 layers while the peer waited at the exchange. `EncodeTp2()` ([`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip), [`vision_encoder.hpp`](../../src/models/hy4_flash/vision_encoder.hpp), [`engine.cpp`](../../src/models/hy4_flash/engine.cpp)) splits **inside** each layer instead, and only for images at or above `Step25TpVitMinPatches() = 8192` patches (`1536²`). A `1024×1024` image (`4,096` patches) stays on the single-GPU path and pays **zero** RDMA; multi-image requests keep Step 24's data parallelism.

1. **Attention split: `8` heads/rank, stride as a template parameter.** `kHalfHeads = 8`, `kHalfHidden = 576` (both `% 16 == 0`, so the head boundary always lands on a WMMA tile boundary). The single kernel change is that the output stride became a template argument, `FusedAttentionHy4WmmaV3<kOutStride>`, so `<1152>` (full width) and `<576>` (half width) compile as separate instantiations instead of sharing a runtime stride: both audit at **`VGPR = 242, SGPR = 23, LDS = 35,072 B, SCR = 0, VSP = 0, SSP = 0`**, identical to the Step 23 `256×64` V3 shape. The split therefore costs **no occupancy and no spill** — which is the only reason it is worth doing, because a half-width instantiation that dropped a residency band would have given back the sharded FLOPs in latency.
2. **FFN split: `2160` on Rank 0 + `2144` on Rank 1 = `4304`, both `% 16 == 0`.** The obvious even split (`2152 / 2152`) is the wrong answer: `2152 % 16 == 8`, so it would break `Bf16GemmWmmaHy4`'s 16-row WMMA alignment and push part of every layer onto a scalar tail. Rounding both halves **up** to the next multiple of 16 is impossible (they must sum to `4304`), so the split trades 16 rows of asymmetry for **100% Matrix Core coverage**: Rank 0 does `2160`, Rank 1 does `2144`, and both run the unchanged Step 22 GEMM at **`VGPR = 138, LDS = 20,480 B, SCR = 0`**.
3. **Zero-LDS split/merge helpers.** `QkvSplitHalfHy4` (`VGPR = 14`), `PackF32ToBf16Hy4` (`VGPR = 5`) and `AddBf16PairBiasResidualHy4` (`VGPR = 12`) are register/global passes with `SCR = 0, VSP = 0, SSP = 0`. Allocating **no LDS** is the design constraint, not an accident: the ViT already runs at `1` WG/CU on the V3 attention kernel (`LDS = 35,072 B`), so a helper that claimed even one LDS slab could evict a resident WMMA workgroup and cost more than the split saves.
4. **Chunked BF16 AllReduce + fused BiasResidual, issued on the default stream (`nullptr`).** The `Communicator` has a single-stream invariant; a private stream would need a flush plus a re-synchronisation per sub-layer, and the invariant check treats a second stream as a bug. Two properties make the BF16 reduce acceptable rather than merely cheap:
   - **Zero overflow**: `float(local_bf16) + float(peer_bf16)` is evaluated in FP32, so the full FP32 exponent range is available and BF16's narrow exponent can never overflow the sum.
   - **Bit-identical by commutativity**: IEEE-754 addition is commutative, so `hidden` is bit-identical on both ranks no matter which half arrives first — the property a split kernel needs to stay reproducible without a defined reduction order.
   - The fused BiasResidual epilogue applies bias and residual **once, on the reduced sum**, rather than twice on two halves (which would double the epilogue and reintroduce a rounding difference per rank).
5. **`SyncTpVitDecision`: an 8-byte AllReduce for LRU lockstep.** `InjectImageEmbeddings` runs one 8-byte AllReduce decision **before** anyone touches the embedding LRU, so both ranks agree hit/miss before any rank enters a collective. Consequences: a lockstep LRU hit (`LookupEmbedding(..., tp2 = true)`) skips the entire TP2 encode on **both** ranks, and an asymmetric toggle (one rank with `HY4_NO_STEP25_TPVIT`) is resolved instead of hanging — the classic way a rank-asymmetric dispatch turns into a deadlock is precisely a hit on one side and an encode on the other.

| Step 25 single-image ViT (cold ViT, LRU OFF, `cache_prompt=false`, same-boot ABBA) | `OFF` (single-GPU ViT) | `v0.5.3` TP2 parallel ViT | Delta |
|---|---:|---:|---|
| `2048×2048` (`16,384` patches) | `5,514.6 ms` | **`4,769.1 ms`** | **`-745.5 ms` / `-13.5%`** E2E TTFT; pure ViT **`-28.1%` (`1.39×`)** |
| `3072×3072` (`36,864` patches, 2-chunk `81 MiB` RDMA) | `16,933.5 ms` | **`13,351.4 ms`** | **`-3.58 s` / `-21.2%`** E2E TTFT |
| `1024×1024` (`4,096` patches, below the `8192` gate) | `1,231.9 ms` | **`1,233.9 ms`** | **`0.0%`** — the sub-gate path is untouched; the difference is run noise |
| Lockstep LRU hit (`2048²`, second encode of the same pixels) | `4,766.6 ms` | **`2,911.0 ms`** | both ranks skip the TP2 ViT entirely |
| Asymmetric toggle (`Rank 0 = OFF`, `Rank 1 = ON`) | — | `5,412.2 ms`, `200 OK` | **0 deadlocks** |

The `3072²` row is the one that shows the exchange is not the bottleneck yet: `36,864` patches in **`2`** chunks is **`81 MiB`** of RDMA, and the run still gains `-21.2%`. The `1024²` row is the control that proves the gate: below `8192` patches the new path is never entered, and the wall time does not move.

- **Correctness**: `hidden` is bit-identical across both ranks (commutative FP32 reduction of BF16 halves); the greedy hash gate stays `4/4` exact, so the split changes scheduling, never numerics.
- **Escape hatches**: `HY4_NO_STEP25_TPVIT` + `/tmp/hy4-no-step25-tpvit` (single rank-level off switch), `HY4_NO_STEP25` + `/tmp/hy4-no-step25` (whole step), plus `HY4_VIT_TP_MIN_PATCHES` / `/tmp/hy4-vit-tp-min-patches` to move the `8192`-patch gate (useful to force the path on at `1024²` for A/B).
- **General rule extracted**: sharding a kernel across ranks is only worth it when **three** things hold at once — the split point is tile-aligned so no work falls off Matrix Cores, the merge is exact under a reduction order you do not control, and the ranks agree on whether to enter the collective at all. The `2160/2144` split and the 8-byte decision are what those three look like in practice; a `2152/2152` split would have satisfied the third and failed the first two.

### 10.8 Step 26 (`v0.6.0`) — Twelve-Session Fused Kernels, the `40`-Kernel `Q8_0` MLA KV Suite, INT8 Overlapped TP2 ViT AllReduce & `FusedAttentionHy4WmmaV4` (`320×64`)

Step 26 changes operator **width** on two axes at once (sessions and ViT traffic) and adds one whole kernel file. Everything below is gated independently.

#### 10.8.1 Twelve-session fused kernels: `DflyMlaBlockKernel` & `dfly_slot_prep_batch_kernel`

`Hy4DflyMlaMeta` / `Hy4DflySlotMeta` ([`hy4_ops.hpp`](../../src/models/hy4_flash/kernels/rocm/hy4_ops.hpp), [`hy4_mla_fused.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_fused.hip.cpp), [`hy4_dense.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_dense.hip.cpp)) grew from `[8]` to `[12]`, so the fused DFly2 block-attention path keeps all twelve sessions in one launch instead of degrading to a per-session loop. **Ten lines of struct width, zero registers**:

| Kernel | `VGPR` | `VSP` | `SSP` | `SCR` | Sessions |
|---|---:|---:|---:|---:|---:|
| `DflyMlaBlockKernel` | `177 / 178` | **`0`** | **`0`** | **`0`** | up to `12` |
| `dfly_slot_prep_batch_kernel` | `13` | **`0`** | **`0`** | **`0`** | up to `12` |

FP16 same-boot ABBA: `12×48K` **`226.9 -> 257.1 tok/s`** (`+13.3%`), `conc 12` **`360.2 -> 385.9 tok/s`** (`+7.1%`), `6×48K` **`182.4 -> 190.1 tok/s`** (`+4.2%`). The reusable lesson is that a *bounded* metadata array is a dispatch decision: while it was `[8]`, the kernel was silently a six-session kernel no matter how wide the pool was.

#### 10.8.2 The `40`-kernel `Q8_0` MLA KV suite ([`hy4_mla_q8kv.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_q8kv.hip.cpp))

Compiled `-O3 -g0` with **no** `-ffast-math`; **`40/40`** kernels audit at `VSP=0, SSP=0, SCR=0`.

1. **`Hy4Q8KvRow` = `672 B` = `42 × uint4`**: `qs[512] @ 0`, `scales[16] @ 512` (FP32 per-group), exact FP16 `kpe[64] @ 544`. That is **`-41.7%`** against the `1,152 B` FP16 row, and the `kpe` tail is *bit-exact* by design (`hy4_q8kv_test` proves it, alongside `CompactTreeKvQ8Kernel`).
2. **`Hy4DflyMlaMeta12`** carries the twelve-session table into the Q8 path so the drafter and the trunk read the same layout.
3. **SP2 transfer is opaque `uint4`**: `sp2_kv_w = 336` `__half` units, `336 % 8 == 0`, so MLA `q_pack` RDMA falls **`-41.7%`** while cold `48K` prefill holds **`1,539.9 tok/s`**.
4. **Layout-6 checkpoints** add a `-q8kv` identity suffix and trim the SWA component to one live window (`4,607 -> 512` rows, exactly `lo_t = max(lo, p - window + 1)`): `50K` checkpoints `999 -> 529.3 MB` (**`-47.0%`**), `5` concurrent `512K` slots instead of `3`, `183.0 ms` `50K` disk-restore TTFT (`172.6 ms` restore, bit-exact `story` hash `5da759d0f79ca987`).
5. **Why it is opt-in** (`HY4_KV_Q8=1`): `46/49` on the real harness — burnt-orange `RGB(200, 60, 20)` BMP/GIF flips `'Red' -> 'Rust'`, strict `json_schema` high-effort reasoning lengthens `673 -> 978..1,130` chars, and non-SP2 `mixed-bench` dips `-20%` (`939.3` vs `1,169.3 tok/s`) because `MlaPrefillQ8FastKernel` blocks `16 heads × 1 token` against `SwaPrefill128`'s `8 heads × 16 tokens`. See §11.1, row twelve.

#### 10.8.3 INT8 per-group-64 overlapped TP2 ViT AllReduce ([`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip))

| ViT TP2 exchange packet | BF16 (Steps 25) | **INT8 per-group-64 (Step 26)** | Delta |
|---|---:|---:|---:|
| Bytes / patch | `2,304 B` | **`1,232 B`** | **`-46.5%`** |
| Payload | `576 × BF16` | `1,152 × int8 + 18 × FP32 scales + 8 B pad` | `16` groups of `64` |

1. **`PackF32ToInt8Group64Hy4`** (`VGPR=10, SGPR=10, SCR=0`) and **`AddInt8PairBiasResidualHy4`** (`VGPR=13, SGPR=14, SCR=0`).
2. The epilogue's explicit `MaterializeFp32` **defeats `-ffast-math` FMA contraction**, which is what makes `rank0 + rank1` strictly commutative — the reduced tensor is `0`-bit-different on both ranks regardless of arrival order. This is the same determinism trick as Step 25's BF16 reduce, applied to integer payloads.
3. **Two-half `StartPartial` / `FinishPartial`**: the second half is packed and posted while the first is in flight, with an exception-drain guard and a chunked fallback, so a partial failure degrades to the serial exchange instead of deadlocking.
4. **Measured** (live 2-host RDMA, cold ViT, LRU OFF, `cache_prompt=false`): `2048²` `4,715.0 -> 4,445.8 ms` (**`-5.7%`** E2E, **`-15.3%`** ViT encode + RDMA), `3072²` `13,506.6 -> 12,319.3 ms` (**`-8.8%`** E2E, **`-16.7%`** ViT encode + RDMA). A `2048²` invoice OCR check extracts every shape, colour, ID, total and line item **100% exactly** (`cos = 0.9987 / rel_l2 = 5.1e-2` on the 27-layer embedding, versus BF16's `1.1e-2`) — the INT8 is a transport compression, not a model approximation.

#### 10.8.4 `FusedAttentionHy4WmmaV4<kOutStride, 320>`

| ViT attention kernel | Tile | Waves / Threads | `VGPR` | `SGPR` | `LDS (B)` | `SCR` |
|---|---|---:|---:|---:|---:|---:|
| `FusedAttentionHy4WmmaV3` (Step 23) | `256×64` | `16` / `512` | `242` | `23` | `35,072` | **`0`** |
| **`FusedAttentionHy4WmmaV4`** (Step 26) | **`320×64`** | **`20` / `640`** | **`217`** | **`17`** | **`38,144`** | **`0`** |

1. `320` query rows per workgroup amortises the two per-tile barriers over 25% more queries than V3, and `20` waves (`640` threads) still fits one workgroup per CU (`LDS = 38,144 B`).
2. **Bit-identical to V3**: `cos = 0.9999971` against the scalar reference.
3. **`7.9–8.1%` faster attention** in `rocprofv3` ABBA. Two neighbouring tiles were measured and beaten: `256×64` gave `+2.1%`, `128×64` gave `+4.9%`.
4. The output stride stays a template parameter, so the Step 25 half-width TP2 instantiations (`<576>`) keep their own compiled shape.

**Escape hatches**: `HY4_NO_STEP26` (whole step), `HY4_NO_STEP26_KVQ8`, `HY4_NO_STEP26_PLD`, `HY4_NO_STEP26_CORPUS`, `HY4_NO_STEP26_WIDETREE`, `HY4_NO_STEP26_BATCH_PLD`, plus the `/tmp/hy4-no-step26*` sentinel files and the opt-in `HY4_KV_Q8=1` / `/tmp/hy4-kv-q8` pair.

### 10.9 Steps 27–28 (`v0.6.3`–`v0.6.5`, `b79`–`b81`) — 96-Row Verify/Indexer Widening, `batch_mode` SP2, Zero-Spill `routed_f16_64`/`wide`, Lossless ZLIB V2 & Elastic `4,607` Vision

Steps 27 and 28 target **multi-request TTFT, burst coalescing, and remaining kernel spills** with zero loss of mathematical bit-exactness:

#### 10.9.1 96-row batched speculative verification & indexer multi-token guard ([`hy4_f16_mm.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp), [`hy4_indexer.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_indexer.hip.cpp))
1. **Chunked `hy4_head_argmax` (`64 -> 96` rows)**: `HeadArgmaxScratch::kMaxTokens`, `kMaxVerifyRows`, `kMaxBatchVerifyRows`, `kBatchMetaMaxTokens`, and `Hy4IdxMultiMeta::tok_*` widen from `64` to `96`. Rather than inflating `head_argmax_quant_wmma_kernel` LDS or VGPRs, `hy4_head_argmax` executes in `<= 64`-row chunks at the same `[tok][block]` stride followed by one trailing reduce across all tokens — keeping every `head_argmax_*` kernel at **`PRIV = 0, VSP = 0, SSP = 0`**.
2. **96-row `SelectBatchMultiImpl` guard**: Step 28 introduces `kPruneMaxMultiTokens = 96` with `static_assert`s tied to `Hy4IdxMultiMeta`, closing the latent Step 27 `n_tokens > 64` guard while auditing all **`65/65`** kernels in `hy4_indexer.hip.cpp` at **`PRIV = 0, VSP = 0, SSP = 0`**.
3. **Batch-mode `T >= 128` FP16 attention heads & `batch_mode` SP2**: `PrefillBatchMulti` and `PrefillBesideDecode` run `_out_half` FP16 heads (`T >= 128`), lower the batch-mode XDNA2 NPU threshold `512 -> 256`, and extend `use_sp2_pipe` (`T >= 256`, overlapped RDMA AllReduce + compute) into `batch_mode` using linear `sp2_kv_all_` + per-run SWA/MLA scatter, per-run exact `EnsureIndexerScores` sizing (eliminating up to `2.1 GiB` VRAM bloat on mixed `512K` + short cold bursts), and final `b_hc_state_` tail gather.

#### 10.9.2 Zero-spill `routed_f16_64_kernel` & scratch-free `routed_f16_wide_kernel` ([`hy4_f16_mm.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp))
1. **`routed_f16_64_kernel` (`KLoop<..., kLazyWeight=true>`)**: defers weight-block loads until inside the active K sub-tile, eliminating every **`VSP = 43..85`** spill across all **`6/6`** production `Q4_K`/`Q6_K` variants (`PRIV = 0, VSP = 0, SSP = 0`), running **`1.23×–1.81×`** faster (`-28.7%..-44.8%`) bit-exactly in microbenchmarks. Production dispatch keeps `kind=128` (`hy4_f16_routed_coalesced`, 2 WGs/CU) because `kind=128` remains faster on `gfx1151`.
2. **`routed_f16_wide_kernel` (`__builtin_amdgcn_readfirstlane` uniform guard)**: guards tile loading via a strictly workgroup-uniform `if (t < live)` condition, eliminating **`PRIV = 416`** (`410` scratch ops) and all `6` `-Wpass-failed=transform-warning` diagnostics across all **`9/9`** variants (`PRIV = 0, VSP = 0, SSP = 0`, 100% deadlock-free).

#### 10.9.3 Vision wire ZLIB Format V2 (48 KiB fast probe) & elastic `<= 4,607` single-chunk prefill ([`vision_prompt.cpp`](../../src/models/hy4_flash/vision_prompt.cpp), [`engine.cpp`](../../src/models/hy4_flash/engine.cpp))
1. **Format V2 (`kHy4ImageContextFormatV2 = 2`)**: compresses RGB payloads `>= 4,096 B` with `Z_BEST_SPEED` DEFLATE (`35.8×` smaller at `2048²`, `12.58 MB -> 351 KB`; `36.0×` at `3072²`, `28.31 MB -> 786 KB`), preceded on images `>= 256 KiB` by a `3 × 16 KiB` (top/middle/bottom) compressibility probe so genuinely incompressible high-entropy noise skips full-image DEFLATE in `< 1 ms` and emits raw (`codec = 0`) cleanly.
2. **Elastic single-chunk `<= 4,607`**: preserves `ChunkTokens() == 4096` (keeping `;chunk=4096` L2 cache keys bit-identical) and respects lowered `HY4_CHUNK_TOKENS < 4096`, while widening default scratch to `4,608` (`ar_chunk_floats_ = 2304 × 3072`) and capping `ElasticChunkTokens()` to `min(4608, SwaRows() = 4607)` so cold `2048²` vision (`4,189–4,201` tokens) runs in a single SP2 pass instead of `4,096 + ~100` (`-124.7 ms` cold `2048²` E2E, `match=True`).

**Escape hatches**: `HY4_NO_STEP27*` (`_TTFT`, `_MULTIPREFILL`, `_BATCH_PREFILL`, `_MIXED_FINAL`, `_VERIFY96`, `_BATCH_HALF`) and `HY4_NO_STEP28*` (`_BATCH_SP2`, `_ELASTIC_CHUNK`, `_VIS_COMP`, `_ASYNC_RESTORE`) plus matching `/tmp/hy4-no-step27*` / `/tmp/hy4-no-step28*` sentinels; opt-in `HY4_STEP28_BATCH_TREE=1` / `/tmp/hy4-step28-batch-tree`.

### 10.10 Step 29 (`v0.7.0`, `b82`) — `FusedAttentionHy4WmmaV5` Register-Prefetched / `seg`-Major ViT Attention & the Three Zero-Spill Fused Batch-Tree Kernels

Step 29 spends its kernel budget on two places where a launch boundary or an LDS bank conflict was still visibly expensive: the ViT attention inner loop, and the `C=2..6` multi-session batch-tree verify/commit path.

#### 10.10.1 `FusedAttentionHy4WmmaV5` — 8-VGPR global K/V prefetch, `seg`-major `sVt`, unconditional loop-bottom barrier ([`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip))
1. **8-VGPR global K/V register prefetch**: V5 hoists the next K/V tile fetch into registers ahead of the `P×V` accumulation, so the MMA issue stream never stalls on a global load at the tile boundary. This is what costs the extra `17` VGPR versus V4.
2. **`seg`-major `sVt` staging**: the transposed V tile is written as `key = tid % 64, seg = tid / 64`, which removes the **9-way LDS bank conflict** that the previous layout generated on every staging round. LDS stays at **`38,144 B`** — the fix is pure address arithmetic, not more shared memory.
3. **Unconditional loop-bottom `__syncthreads()`**: making the barrier conditional (`if (next_base < count)`) split the LLVM AMDGPU loop latch CFG and immediately cost **`416–440 B` register spill (`VSP=142–143`)**; keeping it unconditional drops the spill straight back to **`0`** (see falsified assumption #15 in §11.1).
4. **ELF audit (`gfx1151`)**: **`VGPR=234, SGPR=17, LDS=38,144 B, PRIV=0, VSP=0, SSP=0`** (V4: `VGPR=217, LDS=38,144 B, PRIV=0`).
5. **Correctness**: `hy4_vision_check` is a **0-bit diff** (`max_abs=0.000e+00`, `0 NaN`) against V4 at `992×992`, `1024×1024` and `2048×2048`. `rocprofv3` measures the 27-layer `2048²` attention kernel alone at `1,612.6 -> 1,435.6 ms` (**`-11.0%`**), and the standalone `PrefTr_Q320` microbenchmark gives `1024²` TP2 `49.7 -> 44.8 ms` (`-9.9%`), `2048²` TP2 `777.3 -> 671.1 ms` (`-13.7%`), `3072²` TP2 `3,709.5 -> 3,259.1 ms` (**`-12.1%`**).

**Uncontaminated live TP2 same-boot ABBA (`8/8 clean=True`, `ans='Green'`, cold ViT, LRU off):**

| Workload | V4 | **V5** | Delta |
|---|---:|---:|---:|
| `2048×2048` cold TTFT | `4,205.0 ms` | **`4,074.3 ms`** | **`-130.7 ms` / `-3.11%`** E2E (`-62.4%` vs `v0.4.0`, `-12.5%` vs `v0.6.5`; LRU hit `2,685.7 ms`) |
| `3072×3072` cold TTFT | `12,295.8 ms` | **`11,778.0 ms`** | **`-517.8 ms` / `-4.21%`** E2E |
| `1024×1024` | `1,215.8–1,269.5 ms` cold | **`917.4 ms`** LRU hit | cold band unchanged |

#### 10.10.2 Three zero-spill fused batch-tree kernels (`HY4_STEP28_BATCH_TREE=1`, default OFF)
1. **`hy4_mla_prefill_tree_multi_f16[_out_half]`** ([`hy4_mla_fused.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_fused.hip.cpp)): replaces the per-session serial tree-masked MLA with one fused launch. `MlaPrefillFastKernel<true,true>` audits at `VGPR=169..174, SGPR=32..40, LDS=10,240 B, PRIV=0, VSP=0, SSP=0`; the sparse `MlaPrefillKernel<true,true,8>` variant at `VGPR=176..185, SGPR=28..38, LDS=27,904..37,056 B, PRIV=0, VSP=0, SSP=0`.
2. **`hy4_compact_tree_kv_batch_f16`** ([`hy4_layer.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_layer.hip.cpp)): batches tree KV compaction across every session behind a lazy 8-slot `3,760 B` metadata ring, at `VGPR=8, SGPR=24, LDS=0, PRIV=0, VSP=0, SSP=0`.
3. **`hy4_indexer_commit_tree_batch`** ([`hy4_indexer.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_indexer.hip.cpp)): `store` at `VGPR=7, SGPR=22, LDS=0, PRIV=0`, `pool` at `VGPR=20, SGPR=33, LDS=2,048 B, PRIV=0`, with a lazy 8-slot `11,872 B` metadata ring and 2 contiguous D2D `iv`/`ig` staging copies instead of per-session pointer chasing.
4. **Parity & ABBA**: `hy4_ops_test`'s `TestStep29BatchTreeOps` reports **`HY4_OPS_OK`** with a **0-bit diff** fused-vs-serial across dense, sparse, mixed dense/sparse, ring wrap, multi-layer KV compact and indexer pool commits. On pre-warmed `C=6` prefixes, fusion beats the serial tree by **`+1.4% .. +5.2%`** (`4K` greedy `116.5` vs `114.9`, `4K` sampled `79.9` (`clean=80.8`) vs `76.8`, `48K` sampled `74.9` vs `74.5`) yet still loses to the linear batch on sampled stories (`-3.1% .. -4.2%` at `4K`, `-5.12%` at `48K`) because doubling verify rows `T=30 -> 54` costs **~`+11%`** per pass (falsified assumption #14). It therefore ships **default-active only behind the opt-in**, and the shipped default stays OFF.

**Escape hatches**: `HY4_NO_STEP29`, `HY4_NO_STEP29_MIXED_SPEC`, `HY4_NO_STEP29_MIXED_SCHED`, `HY4_NO_STEP29_SWA_TRIM`, `HY4_NO_STEP29_PERSIST`, `HY4_NO_STEP29_FUSED_TREE`, `HY4_NO_STEP29_VIT_V5` plus matching `/tmp/hy4-no-step29*` sentinels and the live overrides `/tmp/hy4-mixed-rider-k`, `/tmp/hy4-mixed-decode-rounds`, `/tmp/hy4-persist-yield-ms`, `/tmp/hy4-prefill-slice`.

### 10.11 Step 30 (`v0.8.0`, `b83`) — `Bf16GemmWmmaHy4V2` Fused-Epilogue ViT GEMM, the Zero-Spill `hy4_head_top4`, and the Opt-In Arena-2 Epilogues

Step 30 spends its kernel budget on three places where a separate launch was still being paid: the ViT projection epilogues, the sampled Top-4 vocabulary head, and a second XDNA2 weight arena.

#### 10.11.1 `Bf16GemmWmmaHy4V2<VitGemmEpilogue>` — six fused epilogues, a width-16 INT8 butterfly, `VGPR=156/180` ([`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip))
1. **Shape and prefetch**: `128×128×32`, 8 waves, `LDS = 20,480 B`. The last K-tile is peeled so its fetch lands in registers ahead of the MMA issue stream, and the kernel carries **zero conditional barriers** — a conditional barrier anywhere in this loop is what previously split the AMDGPU loop latch and spilled (see §10.10.1 point 3).
2. **Six epilogues in one launch**, selected as `VitGemmEpilogue`:
   - `kPlainF32` (0): plain GEMM, F32 out.
   - `kBiasGeluBf16` (1): `ffn_up` bias + GELU, BF16 out.
   - `kBiasBf16` (2): bias only, BF16 out.
   - `kBiasResidualF32` (3): single-GPU `attn_out` / `ffn_down` bias + FP32 residual.
   - `kInt8Group64` (4): a **width-16 butterfly** reduction that writes the `1,232 B` TP2 INT8 AllReduce packet (per-group-64 symmetric, `1,152` int8 + `18` FP32 scales + `8` pad) **directly** — the old path round-tripped the whole tile through F32 global memory just to re-read it for `PackF32ToInt8Group64Hy4`.
   - `kBiasErfGeluBf16` (5): exact erf-GELU for the `mm.0` projector (GELU's tanh approximation is not bit-exact there).
3. **V1 remains byte-identical as the fallback**: `Bf16GemmWmmaHy4`, `ActivateHy4`, `BiasResidualHy4` and `PackF32ToInt8Group64Hy4` are untouched and reachable behind `HY4_NO_STEP30_VIT_GEMM` / `/tmp/hy4-no-step30-vit-gemm`; `use_gemm_v2` joins `EmbeddingCacheKey` so a toggle flip can never serve a stale cached embedding.
4. **ELF audit (`gfx1151`)**: modes `0, 1, 2, 3, 5` at **`VGPR=156, LDS=20,480 B, PRIV=0, VSP=0, SSP=0`**; mode `4` (`kInt8Group64`) at **`VGPR=180, LDS=20,480 B, PRIV=0, VSP=0, SSP=0`**. The `1,232 B` packet is built in registers, so the extra 24 VGPR buy the entire removed global round trip.
5. **Correctness**: `hy4_vision_check` reports **`bit_diffs=0, max_abs=0.000e+00, cos=1.000000000`** against V1 at `992²` (`3,047,424` floats), `1024²` (`3,244,032` floats) and `2048²` (`12,779,520` floats).
6. **`rocprofv3`, single GPU, `2048²`**: V1 `GEMM 558.55 ms + EPI 115.15 ms (ActivateHy4 62.70 + BiasResidualHy4 52.45) = 673.70 ms` -> V2 `GEMM 500.66 ms + EPI 0.00 ms = 500.66 ms`, i.e. **`-173.04 ms` / `-25.7%`** on GEMM+EPI and `2,179.18 -> 1,995.21 ms` (**`-8.4%`**) on total ViT. Live TP2 same-boot ABBA (cold unique-shade PNG, CPU `queue_ms` subtracted): `2048²` `4,215.7 -> 4,143.0 ms` (**`-72.7 ms`**), `3072²` `11,563.8 -> 11,474.4 ms` (**`-89.4 ms`**).

#### 10.11.2 `hy4_head_top4` — `Q4_K` GEMV + WMMA fallbacks and a 4-step branchless swap-network reduce ([`hy4_f16_mm.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp), [`hy4_ops.hpp`](../../src/models/hy4_flash/kernels/rocm/hy4_ops.hpp))
1. **Three tiers, all zero-spill**: `head_top4_q4k_gemv_kernel<1,2,4,6>` at `VGPR=50..76, LDS=128..768 B` covers the thin-batch `Q4_K` draft-head traffic; `head_top4_bf16_wmma_kernel` and `head_top4_quant_wmma_kernel` at `VGPR=89..129, LDS=4,608 B` cover the `T >= 9` and quantized-weight regimes. `10/10` audited entries report `PRIV=0 / VSP=0 / SSP=0`.
2. **The reduce kernel was the spill risk**: the first draft of `head_top4_reduce_kernel` used branchy partial-sort code and audited at **`PRIV=48`** — a private-memory segment per lane. Replacing it with a **4-step branchless swap network** brought it to **`VGPR=32, LDS=8,192 B, PRIV=0, VSP=0, SSP=0`**, because every compare-exchange is unconditional and the register allocator never has to keep a diverged candidate set live across a branch.
3. **Gating**: the head is entered only under `uses_random_sampling() && cfg.constraint == nullptr`, agreed across TP2 by `SyncRank0Flag`, so greedy and grammar cycles never enter it and pay zero extra RDMA and zero hash impact. `TestStep30HeadTop4` passes `HY4_OPS_OK`.
4. **Why a wide tree cannot be fast here (the 512-expert roofline)**: a wide `N = 16, K = 6` sampled tree raised accepted tokens `+17%..+65%` and cut rounds `-11%..-21%` yet stayed flat (`32.6 -> 31.4 tok/s`), because every extra verify row activates `~7.5` new routed experts × `41` layers × `3.98 MB` = **`+1.22 GB` of LPDDR5X reads per row**, i.e. **`+5.5 ms/row`** (`T=2: 35.3 ms`, `T=4: 45.2 ms`, `T=6: 52.0 ms`, `T=16: 58.5 ms`). The break-even marginal hit probability is **`> ~0.18` per node**, which real sampled traffic does not reach, so Step 30 ships the physics-tightened `TIGHT_1.0` tree instead: `max_nodes=5`, `max_frontier=4`, `k=3`, `root_max_gap=1.0`, `branch_max_gap=1.2`, `branch_min_accept=0.22`, `min_accept=0.32` (live-tunable via `/tmp/hy4-sampled-*`). Same-boot no-corpus ABBA: `temp=0.7` `31.82 -> 32.35 tok/s` (**`+1.7%`**), `temp=0.9` `30.94 -> 31.24 tok/s` (**`+1.0%`**), zero extra memory.

#### 10.11.3 Opt-in Arena-2 zero-spill epilogues (`HY4_STEP30_NPU_ARENA2=1`, default OFF) ([`hy4_npu.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_npu.hip.cpp), [`npu_offload.*`](../../src/models/hy4_flash/npu_offload.cpp))
1. **`hy4_npu_swiglu_epilogue_f16_kernel`** at **`VGPR=66, LDS=0, PRIV=0, VSP=0, SSP=0`**: applies SwiGLU directly to the NPU-returned stacked `shexp` (`gate; up`) halves and writes FP16 `mid` without an extra global-memory round trip.
2. **`hy4_npu_linear_add_epilogue_f32_kernel`** (`2/2` variants) at **`VGPR=22, LDS=0, PRIV=0, VSP=0, SSP=0`**: unpacks bfpgemm BF16 tiles and performs FP32 residual accumulate-add (`out_f32 += val`) in a single launch.
3. **Arena plumbing**: a second `<= 2 GiB` weight BO (`arena2_`, `1,296.00 MiB`) holding `207` ops (`shexp`, `routed_up`, `wq_a`, `wq_b`), uploaded in `286.9–299.0 ms` on both NPUs with `0` errors when opted in (`HY4_STEP30_NPU_ARENA2=1`), leaving Arena-0 (`2,045 MiB`, 88 ops) untouched. Keeping Arena-2 default **OFF** saves `1,296 MiB/rank` (`2.53 GiB` total) host RAM and `~290 ms` first-chunk upload latency.
4. **Honest verdict (falsified assumption #17)**: same-boot `16K` cold prefill (`17,882` tok) gives `SHEXP_ONLY` `1,515.7 tok/s` (`+0.77%` first pass, `0.0%..+0.8%` net at thermal steady state across caps `512..2048`) but `ROUTED_UP_ONLY` `1,264.8 tok/s` (**`-15.9%`**), `WQA_ONLY` `1,356.8 tok/s` (**`-9.8%`**, and it *shifts* the canonical `4K-64`/`4K-256` hashes through BFP16 Q-RoPE sensitivity), `WQB_ONLY` `1,403.0 tok/s` (**`-6.7%`**) and `ARENA2_ALL` `1,328.9 tok/s` (**`-11.7%`**). The GPU already hides `shared_expert` behind `kArLatent` RDMA and both engines share the same `120 W` PPT socket, so moving work sideways creates no headroom. Hence **default OFF**, opt-in only.

**Escape hatches (default-ON Step 30 tracks)**: `HY4_NO_STEP30`, `HY4_NO_STEP30_AR_F16`, `HY4_NO_STEP30_SAMPLED_TREE`, `HY4_NO_STEP30_VIT_GEMM` plus matching `/tmp/hy4-no-step30`, `/tmp/hy4-no-step30-ar-f16`, `/tmp/hy4-no-step30-sampled-tree`, `/tmp/hy4-no-step30-vit-gemm` sentinels, and the live sampled-tree tunables `/tmp/hy4-sampled-{max-nodes,max-frontier,k,root-gap,branch-gap,min-accept}`. **Opt-in (default OFF under the honesty gate)**: `HY4_DFLY_Q4K=1` (override `/tmp/hy4-no-step30-dfly-q4k`) and `HY4_STEP30_NPU_ARENA2=1` (per-op `/tmp/hy4-no-step30-npu{,-shexp,-routed-up,-wqa,-wqb}` and `/tmp/hy4-npu-{shexp,routed-up,wqa,wqb}-max-rows`).

---

## 11. Counter-Intuitive Negative Results & Three-Tier Lossless Precision Gates

### 11.1 Seventeen Empirically Falsified Assumptions

| Naive Intuition | Measured Reality on Strix Halo | Physical Root Cause & Architectural Decision |
|---|---|---|
| "`N = 8` DFly2 draft blocks should use `16×16` WMMA" | Wave32 `hy4_gemv` **`5.73 ms`** vs `16×16` WMMA **`6.20 ms`** | `16×16` WMMA wastes 50% of rows on zero-padding at `N = 8` and adds FP16 conversion; keep SIMT GEMV for `T <= 8`, WMMA for `T >= 9..16` |
| "Split-K on narrow `wkv_a` (`576` rows) improves CU utilization" | Regressed from `0.068 ms` to **`0.113 ms`** | On tiny row counts, Split-K doubles activation reads and atomic barrier overhead; use **horizontal multi-matrix fusion (`hy4_gemv_triple`)** instead |
| "Sub-slicing `wv_b + attn_gate + wo` hides RDMA latency" | Slower by **`+45 to +80 ms/chunk`** under `118 W` clamp or `T = 516` | Re-reading multi-GB weights 2–3× costs far more unified bandwidth & power than hiding a tiny RDMA tail; keep **single-pass weight streaming** |
| "One fixed `Spec-K` works for both single-stream and 6-way batch" | `1×` `k=6` tree beats `k=0` by `+50%` on prose, whereas `6×` `k=0` beats fixed `k=3` by **`+41%`** on prose | 6-way linear chains add `96` MoE expert hits per draft step; use an **online deterministic integer EMA controller** (`k = 4 / 3 / 2 / 0` + `1/16` probe) |
| "Changing Engram slice rows `384 -> 512` cannot change greedy output" | `512 % 256 == 0` switched GEMM tiling templates, causing a 1-ULP greedy divergence | Deep MoE routing & Top-1 ties are 1-ULP sensitive; preserve exact reduction trees and enforce bit-exact gates |
| "A `32`-row Split-K=2 small GEMM must be faster than the `64`-row one" | `dense_f16_small_sk2_32_kernel` passed the zero-spill ELF audit and `memcmp == 0`, yet measured **`-1.06% .. 0%`** in same-boot ABBA | At `T = 32` the doubled activation reads and atomic last-finisher reduction cost more than the tail-wave drain they hide; rolled back and kept all `24/24` Hy4 LLM `.hip_fatbin` `.text` sections unchanged |
| "Mid-`T` MoE (`T = 65..512`) wastes `128`-slot padding, so 16/32-slot coalesced tiles must be faster there too" | Extending `hy4_f16_routed_coalesced_16/32` to `T = 65..255` (non-SP2) and `T <= 512` (SP2) regressed **`+2.1% .. +12.3%`** in same-boot ABBA | `T = 72..504` MoE is **LPDDR5X expert-weight bandwidth bound**: `128`/`160`-slot tiles read every active expert strictly once, while splitting hot experts across small tiles re-reads their weights; reverted, `24/24` Hy4 LLM `.text` sections unchanged |
| "V3 attention is serialised on `P×V`, so a `2×` wave-private `sP` double buffer must beat it" | V3.5 (`2× sP`, `LDS = 47,616 B`, `VGPR = 208`, `SCR = 0`, bit-identical output) measured **`121.3–124.0 ms`** vs V3's **`113.9–115.5 ms`** at `1024×1024` — **`6–9%` slower** | The barrier the double buffer removes is already hidden behind V3's wave-private single `sP` write, so the extra `12,544 B` of LDS per tile buys no latency; rejected, V3 remains the only WMMA attention path with a byte-identical `.text` |
| "The direct `::pread()` loader is random-access, so `POSIX_FADV_RANDOM` must help it" | Adding `POSIX_FADV_RANDOM` before the `::pread()` stream made dual-host cold boot **`+9 s`** slower (`70.1 s` vs `60.7 s`) | It **disables the kernel's async readahead overlap**, which `UploadExpertCols`' `~2 MiB` batched contiguous reads depend on; only post-upload `POSIX_FADV_DONTNEED` is kept |
| "Greedy verification cannot change the output, so the sampled adaptive `Spec-K` controller can be extended to bare greedy (`K = 6 -> 2`) on low-acceptance prose" | `48K story` measured **`28.63 tok/s` vs `28.91 tok/s`** (**`-1.0%`**), and the exact greedy hash changed | `K = 2` gives `T = 3` and `K = 6` gives `T = 7`; both sit on the same `T <= 8` weight-bandwidth verify floor (~`36 ms`), so the narrower draft saves no verify time while giving up the rare `3–6` token bursts — and crossing the verify `T`-regime boundary changes the reduction-tree shape enough to rebase the deterministic hash. Greedy stays fixed at `K = 6` |
| "`GrowAhead(2 GiB)` during a long `48K` GPU prefill is hidden behind the prefill" | `1,515.6 -> 1,000.0 tok/s` (**`-34%`**, **`+17.0 s`** on the same `48K` chunk) | `hipMemCreate/Map/SetAccess` on unified-memory KFD take MMU-notifier locks and force **UTCL2 shootdowns** across a page table live GPU kernels are walking, which also preempts the GPU queue — the prefill stalls behind the allocation and loses its in-flight waves. Only the **idle boot-time** `4.00 GiB` pre-commit is kept |
| "Quantizing the MLA KV cache to per-32 symmetric `Q8_0` (`rel_l2 ~ 4e-3`) is a safe default because the `Q4_K_M` trunk weights are already quantized" | `46/49` on the live harness: burnt-orange `RGB(200, 60, 20)` BMP/GIF flips `'Red' -> 'Rust'` (2 checks), and strict `json_schema` high-effort reasoning lengthens `673 -> 978..1,130` chars, overflowing `max_tokens=256` when combined with wide PLD. Non-SP2 `mixed-bench` also dips **`-20%`** (`939.3` vs `1,169.3 tok/s`), while `conc 12` is *worse* with Q8 (`312.3`) than lossless FP16 (`385.9`) | `c_kv` is the one tensor where `4e-3` relative error is read by three separate consumers (colour naming, JSON grammar prefixing, and the drafter's own MLP), so a *payload* tolerance is not a *decision* tolerance. On the perf side `MlaPrefillQ8FastKernel` blocks `16 heads × 1 token` against `SwaPrefill128`'s `8 heads × 16 tokens`. `Q8_0` KV therefore stays opt-in behind `HY4_KV_Q8=1` for `5 × 512K` slots and `-47%` checkpoints, while the production default stays 100% lossless FP16 (`49/49`, `~7.6 GiB` of `23.4 GB` for `12 × 48K`, existing `64 GiB` layout-5 cache untouched) |
| "Replacing linear batch drafts at `C = 2..6` with a Top-2 batched mini-tree (`hy4_head_top2`) improves net throughput because acceptance per round rises `+10%..+26.5%`" | Acceptance/round rose (`1.02 -> 1.29` at `C=4`, `1.20 -> 1.38` at `C=6`, 4/4 exact parity), yet net throughput regressed **`-0.9%..-3.9%`** greedy (`-3.8%` at `C=2`, `-0.9%` at `C=4`, `-3.9%` at `C=6`) and **`-5.8%`** sampled (`T=0.7`) | At `C = 2..6`, a single linear verify batch (`T = 10..30`) runs fused multi-session MLA (`MlaPrefillMulti`) and bulk KV store, whereas a tree requires serial per-session tree-masked MLA, tree KV compaction (`CompactTreeKv`), and tree indexer commit; the extra per-session launch and bandwidth overhead outweighs `+0.18..+0.27` extra accepted tokens/round. Defaulted **OFF** (opt-in `HY4_STEP28_BATCH_TREE=1`, `path_nodes[16]` sync-hardened in `b81`) |
| "Fusing the `C = 2..6` tree verify/commit into single mega-kernels must make the batched mini-tree win, since fusion beats the serial tree by `+1.4%..+5.2%`" | Fused (`hy4_mla_prefill_tree_multi_f16` + `hy4_compact_tree_kv_batch_f16` + `hy4_indexer_commit_tree_batch`) beat serial by **`+1.43%`** (`4K` greedy) and **`+4.0%..+5.2%`** (`4K` sampled), yet still trailed the **linear** batch by `-3.1%..-4.2%` (`4K` sampled) and `-5.12%` (`48K` sampled) | Fusion removes the per-session launch overhead, but a fused verify batch runs at `T = 54` rows instead of the single-tile `T <= 32` regime, and each pass costs **~`+11%`**; the `+6.6%` extra tokens/round on low-acceptance sampled stories cannot amortize it. The fused path therefore stays **default-active only when `HY4_STEP28_BATCH_TREE=1` is opted in**, and the shipped default remains OFF |
| "Interleaving `Exp2Fast` into the ViT attention `P×V` loop and guarding the loop-bottom `__syncthreads()` behind `if (next_base < count)` should both be free wins" | The interleaved `CandC_PvPipeOnly` variant required an extra `wave_barrier()` and measured **`3.4%` slower** (`58.47` vs `56.53 ms/L`); the conditional barrier split the LLVM AMDGPU loop latch CFG and produced **`416–440 B` register spill (`VSP=142–143`)** | The `P×V` stage already hides its LDS round trip behind wave-private writes, so the extra barrier costs more than the interleaved scheduling saves; and any control flow that splits the loop latch forces the register allocator to keep the whole K/V prefetch set live across the branch. Keeping `__syncthreads()` unconditional restored **`VGPR=234, VSP=0, PRIV=0`** at `LDS=38,144 B`, which is what shipped as `FusedAttentionHy4WmmaV5` (`-11.0%` attention, `-3.11%` / `-4.21%` E2E TTFT) |
| "The DFly2 drafter's five dense backbone layers are the cheapest weights in the stack, so quantizing them from `Q8_0` to `Q4_K` (`434.5 MiB/rank`) must lower draft time more than it costs" | Online `Q4_K` mirrors kept both canonical hashes (`6f6094b2c58153a6`, `bde5b43a5e7985b2`) and gained **`+0.9%`** on single-stream `code 512` (`57.51 -> 58.04 tok/s`), yet **regressed** `story 512` (**`31.49 -> 30.96`**, `-1.7%`), `4K code 256` (**`63.56 -> 61.08`**, `-3.9%`) and `conc 12` against Track 1A (**`274.2 -> 265.7 tok/s`**, `-3.1%`) | The drafter is only a proposer; the exact greedy verifier is what pays. `Q4_K` quantization noise slightly reduces draft acceptance, so a fraction of cheap `T <= 8` draft steps turn into expensive full verify rows whose cost (`~7.5` new experts × `41` layers × `3.98 MB`) dwarfs the `~29%` weight-byte saving. Shipped **default OFF** behind `HY4_DFLY_Q4K=1` (override `/tmp/hy4-no-step30-dfly-q4k`) — falsified assumption #16 |
| "The 88-op Arena-0 already breaks the `118 W` GPU wall, so a second `<= 2 GiB` XDNA2 weight arena (`207` more ops) can only add headroom" | Arena-2 uploaded cleanly (`1,296.00 MiB`, `207` ops, `286.9–299.0 ms`, `0` errors on both NPUs) and `SHEXP_ONLY` was mildly positive (`1,515.7 tok/s`, `+0.77%` first pass; `0.0%..+0.8%` net at thermal steady state), but `ROUTED_UP_ONLY` **`-15.9%`** (`1,264.8`), `WQA_ONLY` **`-9.8%`** (`1,356.8`, **and it shifts the canonical `4K-64`/`4K-256` hashes** via BFP16 Q-RoPE sensitivity), `WQB_ONLY` **`-6.7%`** (`1,403.0`) and `ARENA2_ALL` **`-11.7%`** (`1,328.9`) | The GPU already hides `shared_expert` behind `kArLatent` RDMA, `shexp_dn` then waits on the NPU right after MoE, and the NPU and GPU draw from the **same `120 W` PPT socket** — moving work sideways creates no power headroom, it only creates a new serialisation point. Arena-2 therefore ships default **OFF** (opt-in via `HY4_STEP30_NPU_ARENA2=1`), saving `1,296 MiB/rank` (`2.53 GiB` total) of host RAM and `~290 ms` of first-chunk upload latency while leaving Arena-0 (`2,045 MiB`, 88 ops) untouched — falsified assumption #17 |

### 11.2 Three-Tier Lossless Verification Gates
1. **L1 Operator Unit Gate ([`hy4_ops_test.hip`](../../tests/models/hy4_flash/hy4_ops_test.hip) -> `HY4_OPS_OK`)**: bit-exact `memcmp == 0` (`0-bit-diff`) on same-algorithm fused/Split-K/narrow-slice kernels across edge shapes.
2. **L2 End-to-End Deterministic Greedy Hash Gate ([`hy4bench.py`](../../benchmarks/hy4bench.py))**: cold prefill and warm prefix-cache restore must both emit `sha256=6f6094b2c58153a6` while keeping `kNumericsId` compatible with existing L2 NVMe checkpoints.
3. **L3 Full-Protocol & 4K Vision Regression Gate ([`verify-harness.py`](../../benchmarks/verify-harness.py) -> `49/49 PASS`)**: 4-gear native reasoning, tool calls, strict `json_schema` constrained speculation, Anthropic `/v1/messages`, and multi-image 4K SigLIP vision — **`62.4–64.4 s`** on `v0.6.0` (`64.0 s` on `v0.5.3`, `70.6 s` on `v0.5.1`, `150.9 s` at `b48`). The Step 26 INT8 ViT exchange and `FusedAttentionHy4WmmaV4` do **not** relax this gate: the `49/49` run is executed on the shipped default (FP16 KV, INT8 ViT transport), and the `2048²` invoice OCR check is a separate 100%-exact assertion on top of it.

---

## 12. Panoramic Operator Source Reference Table

| Subsystem | Source File | Representative Kernels | Active `T` Regime | `gfx1151` Resources (VGPR / LDS / Spill) | Key Engineering Mechanisms |
|---|---|---|---|---|---|
| **Thin-Batch GEMV & Fusion** | [`hy4_gemv.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_gemv.hip.cpp#L153-L845) | `gemv_kernel` / `split_gemv_kernel` | `T = 1..8` | `27–94` / `0–4 KB` / **`0/0`** | Wave32 FP32 regs, `triple/pair/swiglu` fusion, narrow-`K` `kSlices=1/2/4/8` |
| **Small WMMA & SK=2** | [`hy4_f16_mm.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp#L663-L1486) | `dense_f16_small3_kernel`<br>`dense_f16_small_sk2_kernel`<br>`dense_f16_small_swiglu_kernel` | `T = 9..64` | `127–190` / `4.6–13.8 KB` / **`0/0`** | `17..64` 3-way fusion, `80–96 WG` atomic Split-K=2, `160`-block SwiGLU |
| **Prefill Dense WMMA** | [`prefill_fp16.hip`](../../src/families/qwen/kernels/prefill_fp16.hip#L849-L865) | `HalfPrefillGemmKernel<128,128,4,4>` | `T >= 512` | `140–164` / `32 KB` / **`0/0`** | Eliminates `<128,256>` spill; sustains **2 WGs/WGP** |
| **MoE Router & Decode** | [`hy4_router.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_router.hip.cpp#L39)<br>[`hy4_f16_mm.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp#L2941) | `router_topk_warp512_kernel`<br>`routed_f16_small512_kernel` | `T = 2..64` | `98–124` / **`8.5 KB`** / **`0/0`** | 1-warp 512->16 top-k; 16-slot + FP16 epilogue LDS + `Q6_K` prefetch -> **3 WGs/WGP** |
| **MoE Long Prefill** | [`hy4_f16_mm.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp#L2432-L2455)<br>[`hy4_dense.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_dense.hip.cpp#L209) | `routed_f16_160_512_kernel`<br>`routed_f16_160_dn_2wg_kernel`<br>`moe_wsum_16x1536_fast_kernel` | `T >= 1024` | GU: `186` / `46.7 KB` / **`0/0`**<br>DN: **`168`** / `46.7 KB` / **`0/0`** (2 WG)<br>WSum: `69–77` / `0` / **`0/0`** | Asymmetric 160-slot GU + 2-WG/WGP `Q6_K` Down; `uint4` modulo-free weighted sum |
| **MLA Absorb + RoPE** | [`hy4_proj_gemm.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_proj_gemm.hip.cpp#L406-L615) | `absorb_q_128x512_kernel`<br>`proj_batched_256x256_grid_kernel` | `T >= 128` | `156–174` / `40–64 KB` / **`0/0`** | Single-WG 512-col absorption + exact 64-dim RoPE; single `67.1 MB` `b_q_` read |
| **SWA / MLA Attention** | [`hy4_mla_fused.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_fused.hip.cpp#L111-L1835) | `SwaPrefill128Kernel`<br>`MlaPrefillFastKernel`<br>`MlaPrefillKernel<kSplitD=8>`<br>`DflyMlaBlockKernel` | Prefill `T >= 512`<br>Decode `T = 1..64`<br>DFly2 `8×ns` | SWA128: `192` / `59.1 KB` / **`0/0`**<br>MLAFast: **`167` / `10 KB` (32 waves)**<br>DecSplit8: `182–188` / **`0/0`** | SWA `16q×8h` prefetch; register-staged sparse KV + wave-private reduction; direct KV DFly2 |
| **Sparse Indexer** | [`hy4_indexer.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_indexer.hip.cpp#L3126) | `prune_exact_reg_kernel<false/true>` | 1-stream & batch | `190` / `4 KB` / **`0/0`** | Register-pinned `iq` + 2-way double-buffered pool prefetch (`29 -> 1.0 ms`) |
| **iHC & RDMA Stage** | [`hy4_dense.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_dense.hip.cpp#L1931-L2945) | `hc_step_fused_1024_kernel`<br>`hy4_stage_partial_f16_kernel` | All `T` | `12–19` / `0.25–1.3 KB` / **`0/0`** | 5-step 1-launch iHC fusion; self-resetting last-WG counter (~95 fewer `hipMemsetAsync`/step) |
| **Vocab Heads & DFly2** | [`hy4_f16_mm.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp#L3396-L3650)<br>[`hy4_layer.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_layer.hip.cpp#L684-L1092) | `head_q4k_gemv_kernel<1..6,kTop2>`<br>`head_argmax_quant_wmma_kernel`<br>`dfly_residual_norm_f16_kernel`<br>`dfly_fuse_prep/gate_batch_kernel` | Draft `1..6`<br>Verify `1..64` | HeadQ4K: **`49–76`** / **`0/0`**<br>HeadWMMA: `120–248` / **`0/0`**<br>DflyFuse: **`9–32`** / **`0/0`** | `-47%` `Q4_K` draft head traffic; zero-DRAM verify argmax; `18->2` batched DFly2 prep |
| **XDNA2 NPU Bridges** | [`hy4_npu.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_npu.hip.cpp#L54-L325) | `hy4_npu_encode_q8_weights_kernel`<br>`hy4_npu_pack_a_f16_kernel`<br>`hy4_npu_attn_gate_epilogue_f16`<br>`hy4_npu_linear_epilogue_f32` | `T >= 512`<br>(incl. mixed `T=516`) | `8–24` / `0` / **`0/0`** | 88-op `2.00 GiB` BFP16 tile encode & fused gate/linear epilogues + 4-thread WB coherent staging |
| **KV Ring Store & Batch Tables** (Step 16) | [`hy4_layer.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_layer.hip.cpp)<br>[`engine.cpp`](../../src/models/hy4_flash/engine.cpp) | `hy4_kv_store_ring_f16_multi` + single `BatchKvTables` upload | `T = 2..64` batch step | `~40` / `0` / **`0/0`** | One multi-layer ring-store launch + one table upload removes **`210` small launches and `30+` H2D copies** per batch step |
| **Indexer Thin Prune** (Step 16) | [`hy4_indexer.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_indexer.hip.cpp) | `prune_thin` | Decode `T = 1..64` | **`70–74`** (was `213`) / `2–4 KB` / **`0/0`** | VGPR `213 -> 70/74` + self-clearing arrival -> **`24` fewer `hipMemsetAsync`/step** |
| **Vision ViT WMMA** (Steps 22–23) | [`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip) | **`Bf16GemmWmmaHy4`**<br>**`FusedAttentionHy4Wmma`** (V2)<br>**`FusedAttentionHy4WmmaV3`** | ViT prefill (any image size) | GEMM: **`138` / `20,480 B` / `0/0`**, `SCR = 0`<br>Attn V2: **`179` / `28,928 B` / `0/0`**, `SCR = 0`<br>Attn V3: **`242` / `35,072 B` / `0/0`**, `SCR = 0` (`1` WG/CU) | Replaces `hipblasGemmEx` scalar-FMA fallback; `128×128×32` tile + `80 B` conflict-free LDS stride; V2 `64×64` tile, Q-in-regs, `uint4` K/V union LDS, `exp2f`, `prob_reg[32]` unroll; V3 `256×64` + 16 waves, scores stay in VGPR (no `p_lds.f32`/`stats`), width-16 row-max butterfly, `Exp2Fast` + `PackBf16Pair` wave-private `sP[16][16][24]`, `2` barriers/K-tile -> **`18.1–19.0 TFLOPS`**, **`1.60×`** over V2 / **`2.34×`** over scalar |
| **16-Thread Direct `::pread` Loader** (Step 23) | [`engine.cpp`](../../src/models/hy4_flash/engine.cpp) | `FastUploadPool` + `GgufReader::GetMappedRegions()` + `posix_fadvise(POSIX_FADV_DONTNEED)` | Dual-host cold boot | — (host I/O path, no kernel) | 15 reader workers / 16 threads, binary-search span resolution, pinned `pinned[slot]` double-buffer staging (`100%` SVM invariant, `std::memcpy` fallback on short read), `1 MiB` stripes, `~2 MiB` batched expert-row `::pread()`; cold boot **`59.3–61.7 s`** (**`-37% .. -40%`** vs `v0.5.0`, `5.5×–5.7×` vs `v0.4.0`) |
| **Hardware SDMA Restore** (Step 20) | [`copy_engine.cpp`](../../src/core/hip/copy_engine.cpp)<br>[`tp_executor.cpp`](../../src/cli/serve/tp_executor.cpp) | `HsaCopyEngine` (`restore_beside_decode`) + FIFO `LoadWorkerLoop` | Warm/cold L2 restore during decode | — (DMA queues, no kernel) | NVMe→H2D offloaded to SDMA hardware queues; concurrent `49K` restore stall **`-58.3%`**, cold stall **`-96.6%`** |
| **Lock-Free RDMA Completion** (Step 21) | [`verbs.cpp`](../../src/models/qwen38_flash_next/kernels/rocm/verbs.cpp) | atomic `poisoned_` / `queued_` CQ + `job_spin_us_ = 2000` | All collectives | — (host/verbs path) | Zero-mutex completion + `2 ms` spin: warm `6×48K` **`+5.8%`**, idle **`0.0%` CPU / `16.0 W`** |
| **Pinned RDMA Chassis** (Step 24, P0) | [`verbs.cpp`](../../src/models/qwen38_flash_next/kernels/rocm/verbs.cpp) | `MapFixedBuffer` / `UnmapFixedBuffer` (`memset` -> `MADV_DONTFORK` -> `mlock` -> `hipHostRegister(Mapped)`) | Dual-host cold boot & all exchanges | — (host memory registration) | Pre-faults the `288 MiB` fixed send/recv windows (`0x6000_0000_0000..0x6000_1200_0000`) before registration; live `smaps` **`Locked: 147456 kB × 2`** with `VmFlags: lo dc`, **0 GPU faults** across `1.76 s` / `0.89 s` compaction spikes |
| **VMM Reclaim Brake & Retention UX** (Step 24, upstream `#1363` / `#1894` / `#1938`) | [`ledger.*`](../../src/mem/ledger.cpp)<br>[`state_page_pool.*`](../../src/core/hip/state_page_pool.cpp)<br>[`retention.*`](../../src/cache/retention.cpp) | `HostRefaultedFileBytes()` + `kReclaimPause` / `kHighPages` return; mutex `HostReserve` + underflow-safe floors; `turn_reused` / `frontier_used` + 6-tuple `PressureOrder` | RAM/VRAM cache pressure | — (host policy path) | `/proc/vmstat` `workingset_refault_file` pauses reclaim `60 s` and returns surplus pages above `kHighPages`; `2× HostFreeFloorBytes()` gate for warm-up pages; deep resumed conversations & restored retry copies outlive newly admitted short checkpoints (`sizeof(RetentionPolicy) = 11,392 B` unchanged) |
| **Vision Embedding LRU & Multi-Image TP2 DP** (Step 24) | [`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip)<br>[`engine.cpp`](../../src/models/hy4_flash/engine.cpp) | `Encode()` embed LRU (`EmbeddingCacheKey`) + `EncodeImagesDataParallel` + `kWorkspacePool16kMaxPatches` | Multi-image vision prefill | — (device buffers; reuses Step 22–23 ViT kernels) | `256 MiB` sha256 memo keyed on pixels + grid + width + all four dispatch toggles (hit `1.3–5.2 ms`, 0 launches); lockstep even/odd rank split with `<= 24 MiB` `ExchangePartial` chunks and zero-padded asymmetric tails; `8192 -> 16384` patch pool; `worker_scratch` reuse kills ~`7,200` `mmap`/`munmap` + ~`3.6M` minor faults per `LoadWeights()` |
| **Single High-Res TP2 Parallel ViT** (Step 25) | [`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip)<br>[`vision_encoder.hpp`](../../src/models/hy4_flash/vision_encoder.hpp)<br>[`engine.cpp`](../../src/models/hy4_flash/engine.cpp) | `EncodeTp2` + `FusedAttentionHy4WmmaV3<kOutStride>`<br>`QkvSplitHalfHy4`<br>`PackF32ToBf16Hy4`<br>`AddBf16PairBiasResidualHy4`<br>`SyncTpVitDecision` | Single image `>= 8192` patches (`1536²`+) | Attn `<1152>` / `<576>`: **`242` / `35,072 B` / `0/0`**, `SCR = 0`<br>`Bf16GemmWmmaHy4` FFN: **`138` / `20,480 B` / `0/0`**, `SCR = 0`<br>Helpers: `14` / `5` / `12` VGPR, all `SCR = 0` | `8` heads/rank (`kHalfHeads = 8`, `kHalfHidden = 576`); stride-as-template keeps both halves in the `129..170`-band-resident V3 shape with **no spill**; FFN `2160 + 2144 = 4304`, both `% 16 == 0` so `Bf16GemmWmmaHy4` stays **100% WMMA**; zero-LDS helpers cannot evict a resident WG; chunked **BF16 AllReduce + fused BiasResidual** on default stream `nullptr` (zero overflow, commutative, `hidden` bit-identical); 8-byte `SyncTpVitDecision` gives lockstep LRU hits and asymmetric-toggle immunity -> `2048²` **`-13.5%`** E2E / **`-28.1%`** pure ViT, `3072²` **`-21.2%`**, `1024²` **`0.0%`** |
| **First-Token Preview & Boot Reserve** (Step 25) | [`runner.cpp`](../../src/models/hy4_flash/runner.cpp)<br>[`component_cache_resources.cpp`](../../src/core/hip/component_cache_resources.cpp) | `Hy4TextRunner::PreviewFirstToken()`<br>`Step25BootReserveEnabled()` + `GrowAhead(min(4 GiB, budget / 2))` | Disk-restore / warm TTFT & boot | — (host logits + `hipMemCreate` path, no kernel) | Preview selects token #1 from per-session host logits on Rank 0 **before** the blocking L1 `Capture()`, guarded by `hy4.pending() < 0` so `CheckPreviewResult` stays bit-exact (zero RDMA); `disk_step != 0` sizing fixed so `--cache-ram-bytes 16G` pre-commits **`4.00 GiB`** on both ranks before `StartServing()` (`743 / 730 ms`) while `--cache-ram-bytes off` keeps `512 MiB` -> `48K code` disk TTFT `3,605.2 -> 329.8 ms` (**`10.9×`**), `48K story` `5,209.3 -> 222.1 ms` (**`23.5×`**), warm `p50` `-20.8%` |
| **12-Session Fused Pool** (Step 26, Track 1A) | [`tp_control.cpp`](../../src/cli/serve/tp_control.cpp)<br>[`hy4_ops.hpp`](../../src/models/hy4_flash/kernels/rocm/hy4_ops.hpp)<br>[`hy4_mla_fused.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_fused.hip.cpp)<br>[`hy4_dense.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_dense.hip.cpp) | `DflyMlaBlockKernel`<br>`dfly_slot_prep_batch_kernel`<br>`Hy4DflyMlaMeta` / `Hy4DflySlotMeta` `[8] -> [12]` | up to `12` sessions | `DflyMlaBlockKernel`: **`177 / 178` / `37,056 B` / `0/0`**, `SCR = 0`<br>`dfly_slot_prep_batch_kernel`: **`13` / `SCR = 0`** | `kMaxBatchMembers 8 -> 16`, `kMaxBatchSessions` / `kDflyMaxSessions` `6 -> 12`, `kDflyBatchRows = 96`, `kMaxBatchSyncWords = 792`, `SupportedPlans 2..12`, decode width `12`; the ten-line metadata widening keeps both kernels **fused** for all twelve sessions on FP16 -> `12×48K` **`+13.3%`**, `conc 12` **`+7.1%`**, `6×48K` **`+4.2%`** |
| **`Q8_0` MLA KV Suite** (Step 26, Track 1B — opt-in `HY4_KV_Q8=1`) | [`hy4_mla_q8kv.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_q8kv.hip.cpp)<br>[`hy4_ops.hpp`](../../src/models/hy4_flash/kernels/rocm/hy4_ops.hpp)<br>[`cache_adapter.*`](../../src/models/hy4_flash/cache_adapter.cpp) | `Hy4Q8KvRow` (`672 B = 42 × uint4`)<br>`Hy4DflyMlaMeta12`<br>`CompactTreeKvQ8Kernel`<br>`hy4_q8kv_test` | MLA full-attention rows & layout-6 restore | **`40/40`** kernels `VSP=0, SSP=0, SCR=0` (`-O3 -g0`, no `-ffast-math`) | `qs[512]@0` + `scales[16]@512` + exact FP16 `kpe[64]@544` = **`-41.7%`** vs `1,152 B`; SP2 opaque `uint4` chunks (`sp2_kv_w = 336`, `336 % 8 == 0`) cut MLA `q_pack` RDMA `-41.7%` at **`1,539.9 tok/s`** cold `48K`; layout-6 trims SWA `4,607 -> 512` rows (`lo_t = max(lo, p - window + 1)`) -> `50K` checkpoints `999 -> 529.3 MB` (**`-47.0%`**), `512K` slots `3 -> 5`, `183.0 ms` `50K` restore TTFT (bit-exact hash `5da759d0f79ca987`); default stays FP16 because `46/49` (see §11.1) |
| **Wide-Tree / PLD Speculation** (Step 26, Track 2) | [`engine.cpp`](../../src/models/hy4_flash/engine.cpp)<br>[`runner.cpp`](../../src/models/hy4_flash/runner.cpp) | `LookupPromptNgram` (`mlen < 8u -> 24u`)<br>`SharedNgramCorpus` (`262,144`-token ring)<br>`IngestContinuation`<br>Hybrid Batch PLD + `SyncRank0Int` | single-stream, sampled, batch & grammar | — (host-side Rank-0 index, **zero** RDMA) | `k1_extra = 26` fixed packet keeps asymmetric toggles in sync; `15`-token zero-DFly2 bypass incl. sampled (`SampleVerifier`); corpus `~4.3 MiB`, `uint64_t` slot stamps, `-1` session/image sentinels, RAII `ScopedSpecVerifyFlag`; tree defaults `kMaxTreeFrontier 4 -> 6`, `max_tree_nodes 12 -> 16`, `max_frontier 4 -> 6`; batch PLD skips `HasConstraint()` members for one 4-byte sync -> `4K 64` **`2.71×–2.76×`**, `4K 256` **`2.00×`**, `48K story` **`2.15×`**, code-edit `temp=0` **`+23.6%`** / `temp=0.7` **`+37.8%`**, all exact hashes |
| **INT8 ViT TP2 Exchange & `FusedAttentionHy4WmmaV4`** (Step 26, Track 3) | [`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip)<br>[`engine.cpp`](../../src/models/hy4_flash/engine.cpp) | `PackF32ToInt8Group64Hy4`<br>`AddInt8PairBiasResidualHy4`<br>`StartPartial` / `FinishPartial` (2-half overlap)<br>**`FusedAttentionHy4WmmaV4<kOutStride, 320>`** | ViT prefill + TP2 exchange | Pack: **`10` / `0`**, `SGPR = 10`, `SCR = 0`<br>Add: **`13` / `0`**, `SGPR = 14`, `SCR = 0`<br>Attn V4: **`217` / `38,144 B` / `0/0`**, `SGPR = 17`, `SCR = 0` | `1,232 B/patch` per-group-64 symmetric INT8 (`1,152` int8 + `18` FP32 scales + `8` pad) = **`-46.5%`** vs `2,304 B` BF16; `MaterializeFp32` defeats `-ffast-math` contraction so `rank0 + rank1` is strictly commutative (0-bit-diff); `320×64` / `20` waves / `640` threads, bit-identical to V3 (`cos = 0.9999971`), **`7.9–8.1%`** faster attention (`256×64` `+2.1%` and `128×64` `+4.9%` rejected) -> `2048²` **`-5.7%`** E2E / `-15.3%` ViT, `3072²` **`-8.8%`** / `-16.7%`, `2048²` invoice OCR 100% exact |
| **Multi-Prefill Coalescing, 96-Row Verify & `batch_mode` SP2** (Steps 27–28) | [`engine.cpp`](../../src/models/hy4_flash/engine.cpp)<br>[`hy4_f16_mm.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp)<br>[`hy4_indexer.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_indexer.hip.cpp)<br>[`text_generation_scheduler.cpp`](../../src/cli/serve/text_generation_scheduler.cpp) | `PrefillBatchMulti` + `use_sp2_pipe` (`batch_mode`)<br>`hy4_head_argmax` (`<=64`-row chunks to `96`)<br>`SelectBatchMultiImpl` (`kPruneMaxMultiTokens = 96`)<br>`routed_f16_64` (`kLazyWeight`) & `routed_f16_wide` | Burst prefill `T <= 4,096`, verify `T <= 96`, `T >= 128` batch | `head_argmax_*`: **`0/0`**, `SCR = 0`<br>`hy4_indexer`: **`65/65` `0/0`**, `SCR = 0`<br>`routed_f16_64` (`6/6`) & `wide` (`9/9`): **`0/0`**, `PRIV = 0` | `kPrefillBatch = 23` (`kVersion = 25`), `StepPrefillBatch` pure-burst budget `2,048/req` & `4,096` total + `batch_mode` SP2 with per-run `EnsureIndexerScores`, burst-aware `AcquireDeferred` + `event_leases = 217` on both TP2 ranks, `PublishImmediateFirstTokenPreview`, and `Z_BEST_SPEED` V2 vision wire (`35.8×–36.0×` + 48 KiB fast probe) + `<= 4,607` elastic single-chunk `2048²` -> Steady `C=12` TTFT **`-75.7%`**, 32K Warm Agent `C=12` **`-66.6%`** (Step 27) + **`-20.4%`** (Step 28), 1K Cold Burst P95 **`-27.1%`** |
| **ViT Attention V5** (Step 29) | [`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip) | **`FusedAttentionHy4WmmaV5<kHidden / kHalfHidden>`** | ViT prefill, single-image TP2 and data-parallel multi-image | **`VGPR=234` / `LDS=38,144 B` / `PRIV=0, VSP=0, SSP=0`**, `SGPR=17` (V4: `217` / `38,144 B` / `0`) | 8-VGPR global K/V register prefetch; `seg`-major `sVt` staging (`key = tid % 64, seg = tid / 64`) removes the 9-way LDS bank conflict at identical `38,144 B` LDS; loop-bottom `__syncthreads()` kept unconditional (a conditional form split the loop latch CFG and spilled `416–440 B`, `VSP=142–143`) -> 0-bit diff vs V4 at `992²`/`1024²`/`2048²`, `-11.0%` attention, `-9.9%..-12.1%` microbench, `2048²` E2E `-3.11%`, `3072²` E2E `-4.21%` |
| **Fused Batch-Tree Verify & Commit** (Step 29, opt-in `HY4_STEP28_BATCH_TREE=1`) | [`hy4_mla_fused.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_fused.hip.cpp)<br>[`hy4_layer.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_layer.hip.cpp)<br>[`hy4_indexer.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_indexer.hip.cpp)<br>[`hy4_ops.hpp`](../../src/models/hy4_flash/kernels/rocm/hy4_ops.hpp) | `hy4_mla_prefill_tree_multi_f16[_out_half]`<br>`hy4_compact_tree_kv_batch_f16`<br>`hy4_indexer_commit_tree_batch` | `C = 2..6` tree verify `T <= 96` | MLAFast: **`169–174` / `10,240 B` / `0/0`**<br>MLA sparse: `176–185` / `27,904–37,056 B` / **`0/0`**<br>KV batch: **`8` / `0` / `0/0`**<br>Indexer: `7` (`store`) / `20` (`pool`) / `2,048 B` / **`0/0`** | Replaces serial per-session tree MLA + KV compaction + indexer commit with one fused launch each (lazy 8-slot `3,760 B` / `11,872 B` meta rings + 2 contiguous D2D `iv`/`ig` copies); `TestStep29BatchTreeOps` `HY4_OPS_OK` with 0-bit diff fused-vs-serial -> `+1.4%..+5.2%` over SerialTree, still `-3.1%..-5.12%` vs Linear on sampled stories (`T = 30 -> 54` verify roofline, falsified assumption #14) |
| **Mixed-Load Speculative Riders & `layout 7` Checkpoint Trim** (Step 29) | [`policy.cpp`](../../src/sched/policy.cpp)<br>[`text_generation_scheduler.cpp`](../../src/cli/serve/text_generation_scheduler.cpp)<br>[`runner.cpp`](../../src/models/hy4_flash/runner.cpp)<br>[`cache_adapter.hpp`](../../src/models/hy4_flash/cache_adapter.hpp)<br>[`component_text_cache.cpp`](../../src/cli/serve/component_text_cache.cpp) | `PrefillBesideDecode` riders (`LookupBatchPld` + `DraftBatchNext` + `SyncBatchSpec`)<br>`kCheckpointLayoutFp16Trim = 7`<br>`BesideDecodersSlice 512 -> 768` | Mixed prefill-beside-decode; `4K..48K` checkpoint restore | — (scheduler / host cache path, no new kernel) | `TextMixedDecode::max_tokens` packed into `BatchMember::token` (zero TP2 wire break, rank digest parity), `rider_toks = 16–24` per `~750 ms` pass under `kMaxVerifyRows = 96` and live cap `HY4_MIXED_RIDER_K` (default `5`); adaptive `prefer_decode_rounds` at `350 ms`; SWA trim `4,607 -> 512` rows keeps MLA rows exact FP16 (`1,152 B/row`) with `-swatrim` `state_abi` parity -> mixed `4×1024 + 16K` prefill `+14.9%` and 4-stream decode `+57%..+81%`, `~4K` checkpoints `221.7 -> 88.0 MB` (**`-60.3%`**), `15 s` persistence yield `+2.74%` cold-prefill mean |
| **ViT Fused-Epilogue GEMM V2** (Step 30) | [`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip) | **`Bf16GemmWmmaHy4V2<VitGemmEpilogue>`** (`kPlainF32`, `kBiasGeluBf16`, `kBiasBf16`, `kBiasResidualF32`, `kInt8Group64`, `kBiasErfGeluBf16`) | ViT prefill (any image size) | **`156`** (modes `0,1,2,3,5`) / **`180`** (mode `4`) / `LDS = 20,480 B` / `PRIV=0, VSP=0, SSP=0` | `128×128×32`, 8 waves, peeled last K-tile in registers, **zero conditional barriers**; `kInt8Group64` builds the `1,232 B` TP2 INT8 packet in registers with a width-16 butterfly (no F32 global round trip), `kBiasErfGeluBf16` gives the `mm.0` projector its exact erf-GELU; `use_gemm_v2` in `EmbeddingCacheKey`; V1 kept byte-identical behind `HY4_NO_STEP30_VIT_GEMM` -> `0-bit diff` at `992²`/`1024²`/`2048²`, `rocprofv3` GEMM+EPI `-25.7%` (`673.70 -> 500.66 ms`), total ViT `-8.4%`, live TP2 `-72.7 ms` / `-89.4 ms` |
| **Sampled Top-4 Head & Tightened Tree** (Step 30) | [`hy4_f16_mm.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp)<br>[`hy4_ops.hpp`](../../src/models/hy4_flash/kernels/rocm/hy4_ops.hpp) | **`hy4_head_top4`**: `head_top4_q4k_gemv_kernel<1,2,4,6>`, `head_top4_bf16_wmma_kernel`, `head_top4_quant_wmma_kernel`, `head_top4_reduce_kernel` | sampled decode `1..6`, verify `T <= 96` | Q4K GEMV: **`50–76` / `128–768 B` / `0/0`**<br>WMMA: **`89–129` / `4,608 B` / `0/0`**<br>Reduce: **`32` / `8,192 B` / `0/0`** (`PRIV=0`) | 4-step **branchless swap network** reduce (the branchy first draft audited at `PRIV=48`); strictly gated on `uses_random_sampling() && cfg.constraint == nullptr` via `SyncRank0Flag`, so greedy/grammar pay zero RDMA; `TestStep30HeadTop4` `HY4_OPS_OK`; the 512-expert roofline (`+1.22 GB` reads = `+5.5 ms` per extra verify row, break-even hit prob `> ~0.18`/node) is why the default ships the physics-tightened `TIGHT_1.0` tree (`max_nodes=5`, `max_frontier=4`, `k=3`) -> sampled `temp=0.7` **`+1.7%`**, `temp=0.9` **`+1.0%`** |
| **NPU Arena-2 Epilogues** (Step 30, opt-in `HY4_STEP30_NPU_ARENA2=1`) | [`hy4_npu.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_npu.hip.cpp)<br>[`npu_offload.*`](../../src/models/hy4_flash/npu_offload.cpp) | `hy4_npu_swiglu_epilogue_f16_kernel`<br>`hy4_npu_linear_add_epilogue_f32_kernel` | `T >= 512` | SwiGLU: **`66` / `0` / `0/0`**<br>LinearAdd: **`22` / `0` / `0/0`** | Second `<= 2 GiB` weight BO (`arena2_`, `1,296.00 MiB`, `207` ops: `shexp`/`routed_up`/`wq_a`/`wq_b`) uploaded in `286.9–299.0 ms` on both NPUs with `0` errors; SwiGLU tail avoids re-reading stacked `shexp` NPU output through global memory, LinearAdd folds BF16 unpack + FP32 residual accumulate-add in one launch; every op group loses to GPU overlap (`SHEXP_ONLY` `+0.77%`, `ROUTED_UP -15.9%`, `WQA -9.8%` **+ hash shift**, `WQB -6.7%`, `ALL -11.7%`) -> **default OFF** (saving `1,296 MiB/rank` / `2.53 GiB` host RAM and `~290 ms` first-chunk upload), falsified assumption #17 |
