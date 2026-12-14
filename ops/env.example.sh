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

# Default MLA KV / checkpoint layout: lossless FP16 `layout 7` (`v0.7.0` · `b82-step29`).
# Full-attention MLA rows stay 100% mathematically lossless FP16 (1,152 B/row) while SWA window
# components are trimmed 4,607 -> 512 rows, so 4K checkpoints shrink 221.7 -> 88.0 MB (-60.3%),
# 8K -47.5%, 16K -30.6% and 48K -14.6%. Trimmed checkpoints carry a `-swatrim` `state_abi`
# suffix, so they can never be restored as untrimmed ones (and vice versa) across ranks.
# Nothing to configure: to A/B the legacy untrimmed path, export HY4_NO_STEP29_SWA_TRIM=1
# (resumes `layout 5`) or touch /tmp/hy4-no-step29-swa-trim. The same release also widens the
# persistence yield 2 s -> 15 s (/tmp/hy4-persist-yield-ms) so fsync no longer dips cold prefill.

# Optional: opt-in Q8_0 MLA KV cache (`HY4_KV_Q8=1`, `layout 6`, 672 B/row, `-47%` 50K
# checkpoints, 5 x 512K slots) layered on top of the lossless `layout 7` default; only enable
# this for ultra-long / compact-disk runs, and give it its own cache identity by
# pointing HY4_CACHE_DIR_R0/R1 at a dedicated directory, e.g.
#   HY4_CACHE_DIR_R0=/data/hy4-cache/hy4-cache-r0-q8kv
#   HY4_CACHE_DIR_R1=/data/hy4-cache/hy4-cache-r1-q8kv
# export HY4_KV_Q8=1
