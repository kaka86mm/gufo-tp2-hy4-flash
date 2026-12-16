#!/usr/bin/env bash
# Example cluster configuration for ops/hy4-tp2.sh and ops/start-pair.sh.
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

# GGUF trunk, vision sidecar (set empty "" to disable), and DFly2 drafter
export HY4_MODEL_R0="${HY4_MODEL_R0-/data/hy4/Q4_K_M/Hy4-flash-Q4_K_M-00001-of-00002.gguf}"
export HY4_MODEL_R1="${HY4_MODEL_R1-/data/hy4/Q4_K_M/Hy4-flash-Q4_K_M-00001-of-00002.gguf}"
export HY4_MMPROJ_R0="${HY4_MMPROJ_R0-/data/hy4/mmproj-Hy4-flash-bf16.gguf}"
export HY4_MMPROJ_R1="${HY4_MMPROJ_R1-/data/hy4/mmproj-Hy4-flash-bf16.gguf}"
export HY4_DFLY_MODEL_R0="${HY4_DFLY_MODEL_R0-/data/hy4/dfly2.safetensors}"
export HY4_DFLY_MODEL_R1="${HY4_DFLY_MODEL_R1-/data/hy4/dfly2.safetensors}"

# Tiered prefix cache: 16 GiB RAM checkpoints + 64 GiB NVMe disk cache per rank
# (`v0.9.0` · `b89-step35`): Step 34 lends L1 RAM symmetrically up to +8 GiB per rank
# (max 24 GiB/rank / +50%) when `--cache-ram-bytes 17179869184` (the 16 GiB baseline
# here) is set; use `--cache-ram-bytes off` for disk-only L2 runs. Step 35 switches
# L2 NVMe I/O to zero-page-cache `O_DIRECT + io_uring` with 8-lane pipelined Rank 1
# restore (opt out with HY4_NO_STEP35=1).
# Note: cache directories MUST be real directories (not symlinks).
export HY4_CACHE_DIR_R0="${HY4_CACHE_DIR_R0-/data/hy4-cache/hy4-cache-r0}"
export HY4_CACHE_DIR_R1="${HY4_CACHE_DIR_R1-/data/hy4-cache/hy4-cache-r1}"
export HY4_CACHE_RAM_BYTES="${HY4_CACHE_RAM_BYTES-17179869184}"
export HY4_CACHE_DISK_BYTES="${HY4_CACHE_DISK_BYTES-68719476736}"

# Serving pool, XDNA2 NPU designs & speculative decoding defaults (12 x 512K sessions)
export GUFO_NPU_DESIGNS="${GUFO_NPU_DESIGNS-$HOME/gufo-tp2-hy4-flash/ops/npu-designs}"
export HY4_SESSIONS="${HY4_SESSIONS-12}"
export HY4_CONTEXT="${HY4_CONTEXT-524288}"
export HY4_THINK="${HY4_THINK-auto}"
export HY4_SPEC_K="${HY4_SPEC_K-6}"
# Leave HY4_BATCH_SPEC_K unset to enable online adaptive batch Spec-K
# (k=4 for N<=2, k=3 for N>=3, auto-downshift to k=0 + 1/16 probe on prose).
# export HY4_BATCH_SPEC_K=3
export HY4_CHUNK_TOKENS="${HY4_CHUNK_TOKENS-4096}"
export HY4_VISION_MAX_PIXELS="${HY4_VISION_MAX_PIXELS-16777216}"

# Default MLA KV / checkpoint layout: lossless FP16 `layout 7` (`v0.9.0` · `b89-step35`).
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
# Step 31-35 (`v0.9.0` · `b89-step35`) ship default-ON lossless improvements with nothing to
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
#     cache); opt out with HY4_NO_STEP35=1 or /tmp/hy4-no-step35. Combined: HY4_NO_STEP31..35
#     plus the matching HY4_NO_STEP3x_* sub-toggles or /tmp/hy4-no-step3x-* sentinels.

# Optional: opt-in Q8_0 MLA KV cache (`HY4_KV_Q8=1`, `layout 6`, 672 B/row, `-47%` 50K
# checkpoints, 5 x 512K slots) layered on top of the lossless `layout 7` default; only enable
# this for ultra-long / compact-disk runs, and give it its own cache identity by
# pointing HY4_CACHE_DIR_R0/R1 at a dedicated directory, e.g.
#   HY4_CACHE_DIR_R0=/data/hy4-cache/hy4-cache-r0-q8kv
#   HY4_CACHE_DIR_R1=/data/hy4-cache/hy4-cache-r1-q8kv
# export HY4_KV_Q8=1
