#!/usr/bin/env bash
# Hy4-Flash TP2 single-rank launcher (`v1.0.1` / `b102-step44-512k`).
# Usage: ops/hy4-tp2.sh {start|stop|status} <rank:0|1>
#
# Reads defaults from ops/env.sh (copy ops/env.example.sh -> ops/env.sh) if present;
# every setting can also be overridden via environment variables.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
if [ -f "$SCRIPT_DIR/env.sh" ]; then
  # shellcheck disable=SC1091
  source "$SCRIPT_DIR/env.sh"
fi

RANK="${2:-0}"
BOOTSTRAP="${HY4_TP_HOST:-192.0.2.10}"
WIRED_IF="${HY4_WIRED_IF:-eno1}"
RDMA_DEV="${HY4_RDMA_DEV:-auto}"
if [ "$RDMA_DEV" = "auto" ]; then
  RDMA_DEV="usb4_rdma0"
  while IFS= read -r name; do
    [ -n "$name" ] || continue
    idx="${name#usb4_rdma}"
    [[ "$idx" =~ ^[0-9]+$ ]] || continue
    d="/sys/class/infiniband/$name"
    sib="/sys/class/infiniband/usb4_rdma$((10#$idx + 1))"
    [ -d "$d" ] && [ -d "$sib" ] || continue
    grep -q "ACTIVE" "$d/ports/1/state" 2>/dev/null || continue
    grep -q "ACTIVE" "$sib/ports/1/state" 2>/dev/null || continue
    dev0="$(readlink -f "$d/device" 2>/dev/null || true)"
    dev1="$(readlink -f "$sib/device" 2>/dev/null || true)"
    if [ -n "$dev0" ] && [ "$dev0" = "$dev1" ]; then
      g0="$(cat "$d/node_guid" 2>/dev/null || true)"
      g1="$(cat "$sib/node_guid" 2>/dev/null || true)"
      if [[ "$g0" =~ ^[0-9a-fA-F]{4}(:[0-9a-fA-F]{4}){3}$ ]] &&
         [[ "$g1" =~ ^[0-9a-fA-F]{4}(:[0-9a-fA-F]{4}){3}$ ]] &&
         [ "${g0%:*}" = "${g1%:*}" ] &&
         (( 0x${g1##*:} == 0x${g0##*:} + 1 )); then
        RDMA_DEV="$name"
        break
      fi
    fi
  done < <(ls -1 /sys/class/infiniband 2>/dev/null | grep -E '^usb4_rdma[0-9]+$' | sort -V || true)
fi
TP_TOKEN="${HY4_TP_TOKEN:-tp2m}"
BOOTSTRAP_PORT="${HY4_TP_BOOTSTRAP_PORT:-18515}"
CONTROL_PORT="${HY4_TP_CONTROL_PORT:-18516}"

DEFAULT_BIN="$REPO_ROOT/build-hy4-serve/gufo"
BIN_R0="${HY4_BIN_R0:-$DEFAULT_BIN}"
BIN_R1="${HY4_BIN_R1:-$DEFAULT_BIN}"

VISION_MAX_PIXELS="${HY4_VISION_MAX_PIXELS-16777216}"
DFLY_ENV=""

build_ld_path() {
  local extra_ld="$1"
  local parts=()
  local d
  for d in "$extra_ld" /opt/rocm/lib /opt/rocm-7.2.4/lib /opt/xilinx/xrt/lib /opt/xrt/lib "$HOME/hy4-libs"; do
    if [ -n "$d" ] && [ -d "$d" ]; then
      parts+=("$d")
    fi
  done
  if [ -n "${LD_LIBRARY_PATH:-}" ]; then
    parts+=("$LD_LIBRARY_PATH")
  fi
  local IFS=":"
  printf '%s' "${parts[*]}"
}

VARIANT="${HY4_VARIANT:-hy4.1}"
if [ "$VARIANT" = "hy4" ]; then
  DEFAULT_MODEL_R0="/data/hy4/Q4_K_M/Hy4-flash-Q4_K_M-00001-of-00002.gguf"
  DEFAULT_MODEL_R1="/data/hy4/Q4_K_M/Hy4-flash-Q4_K_M-00001-of-00002.gguf"
  DEFAULT_MMPROJ_R0="/data/hy4/mmproj-Hy4-flash-bf16.gguf"
  DEFAULT_MMPROJ_R1="/data/hy4/mmproj-Hy4-flash-bf16.gguf"
  DEFAULT_CACHE_R0="/data/hy4-cache/hy4-cache-r0"
  DEFAULT_CACHE_R1="/data/hy4-cache/hy4-cache-r1"
  DEFAULT_DFLY_R0="/data/hy4/dfly2.safetensors"
  DEFAULT_DFLY_R1="/data/hy4/dfly2.safetensors"
  DEFAULT_CONTEXT=524288
  DEFAULT_SESSIONS=12
  DEFAULT_SPEC_K=6
  MODEL_NAME_ARGS=()
else
  DEFAULT_MODEL_R0="/data/hy4.1/Q4_K_M/Hy4.1-flash-Q4_K_M-00001-of-00002.gguf"
  DEFAULT_MODEL_R1="/data/hy4.1/Q4_K_M/Hy4.1-flash-Q4_K_M-00001-of-00002.gguf"
  DEFAULT_MMPROJ_R0="/data/hy4.1/mmproj-Hy4.1-flash-bf16.gguf"
  DEFAULT_MMPROJ_R1="/data/hy4.1/mmproj-Hy4.1-flash-bf16.gguf"
  DEFAULT_CACHE_R0="/data/hy4-cache/hy41-cache-r0"
  DEFAULT_CACHE_R1="/data/hy4-cache/hy41-cache-r1"
  DEFAULT_DFLY_R0="/data/hy4.1/dfly2_1.safetensors"
  DEFAULT_DFLY_R1="/data/hy4.1/dfly2_1.safetensors"
  DEFAULT_CONTEXT=524288
  DEFAULT_SESSIONS=16
  DEFAULT_SPEC_K=6
  MODEL_NAME_ARGS=(--served-model-name hy4-flash --served-model-name hy4.1-flash)
fi

if [ "$RANK" = "0" ]; then
  BIN="${HY4_BIN:-$BIN_R0}"
  MODEL="${HY4_MODEL_R0:-$DEFAULT_MODEL_R0}"
  MMPROJ="${HY4_MMPROJ_R0-$DEFAULT_MMPROJ_R0}"
  CACHE="${HY4_CACHE_DIR:-${HY4_CACHE_DIR_R0:-$DEFAULT_CACHE_R0}}"
  PORT="${HY4_PORT_R0:-8080}"
  HOST="${HY4_HOST_R0:-0.0.0.0}"
  LD_PATH=$(build_ld_path "${HY4_LD_LIBRARY_PATH_R0:-}")
  # Rank 1 sends its bulk Hello only after slots, backing, TpPeerStore
  # recovery, and constraint vocabulary are ready; keep a minimal 2s settle.
  GRACE="GUFO_TP_LOAD_GRACE_SECONDS=${GUFO_TP_LOAD_GRACE_SECONDS:-2}"
  DFLY_CANDIDATE="${HY4_DFLY_MODEL_R0:-$DEFAULT_DFLY_R0}"
else
  BIN="${HY4_BIN:-$BIN_R1}"
  MODEL="${HY4_MODEL_R1:-$DEFAULT_MODEL_R1}"
  MMPROJ="${HY4_MMPROJ_R1-$DEFAULT_MMPROJ_R1}"
  CACHE="${HY4_CACHE_DIR:-${HY4_CACHE_DIR_R1:-$DEFAULT_CACHE_R1}}"
  PORT="${HY4_PORT_R1:-8081}"
  HOST="${HY4_HOST_R1:-127.0.0.1}"
  LD_PATH=$(build_ld_path "${HY4_LD_LIBRARY_PATH_R1:-}")
  GRACE=""
  DFLY_CANDIDATE="${HY4_DFLY_MODEL_R1:-$DEFAULT_DFLY_R1}"
fi

ld_env_arg=()
if [ -n "$LD_PATH" ]; then
  ld_env_arg=("LD_LIBRARY_PATH=$LD_PATH")
elif [ -n "${HY4_LIBENV_R1:-}" ] && [ "$RANK" != "0" ]; then
  ld_env_arg=("$HY4_LIBENV_R1")
fi

CTX="${HY4_CONTEXT:-$DEFAULT_CONTEXT}"
# Keep lossless FP16 (`layout 7`) and Q8_0 (`layout 6`) checkpoints in separate cache dirs.
# `HY4_KV_Q8=1` always enables Q8; `HY4_KV_Q8=auto` enables it at or above the context gate.
Q8_MIN_CTX="${HY4_KV_Q8_AUTO_MIN_CTX:-1048576}"
kv_q8_active=0
if [ "${HY4_KV_Q8:-}" = "1" ]; then
  kv_q8_active=1
elif [ "${HY4_KV_Q8:-}" = "auto" ] && [ "$CTX" -ge "$Q8_MIN_CTX" ] 2>/dev/null; then
  kv_q8_active=1
fi
if [ "$kv_q8_active" = "1" ]; then
  CACHE="${CACHE%/}"
  case "$CACHE" in
    *-q8kv) ;;
    *) CACHE="${CACHE}-q8kv" ;;
  esac
fi

# Forward optional tuning env vars only when set so empty values never break `env`.
extra_env_args=()
[ -n "${HY4_KV_Q8:-}" ] && extra_env_args+=("HY4_KV_Q8=$HY4_KV_Q8")
[ -n "${HY4_KV_Q8_AUTO_MIN_CTX:-}" ] && extra_env_args+=("HY4_KV_Q8_AUTO_MIN_CTX=$HY4_KV_Q8_AUTO_MIN_CTX")
[ -n "${HY4_ENGRAM_CACHE_MB:-}" ] && extra_env_args+=("HY4_ENGRAM_CACHE_MB=$HY4_ENGRAM_CACHE_MB")
[ -n "${HY4_STATE_CAPACITY_GIB:-}" ] && extra_env_args+=("HY4_STATE_CAPACITY_GIB=$HY4_STATE_CAPACITY_GIB")
[ -n "${HY4_NO_STEP44_STATE_CAP:-}" ] && extra_env_args+=("HY4_NO_STEP44_STATE_CAP=$HY4_NO_STEP44_STATE_CAP")

if [ -n "$DFLY_CANDIDATE" ] && [ -f "$DFLY_CANDIDATE" ]; then
  DFLY_ENV="HY4_DFLY_MODEL=$DFLY_CANDIDATE"
fi

MMPROJ_ARGS=()
if [ -n "$MMPROJ" ] && [ -f "$MMPROJ" ]; then
  MMPROJ_ARGS=(--mmproj "$MMPROJ")
fi

VISION_PIXEL_ARGS=()
if [ -n "${VISION_MAX_PIXELS:-}" ]; then
  VISION_PIXEL_ARGS=(--vision-max-pixels "$VISION_MAX_PIXELS")
fi

LOG="/tmp/hy4-tp2-r${RANK}.log"
PRELOAD=""
[ -n "${HY4_LD_PRELOAD:-}" ] && PRELOAD="LD_PRELOAD=$HY4_LD_PRELOAD"

extra=()
[ -n "${HY4_EXTRA_ENV:-}" ] && read -r -a extra <<< "$HY4_EXTRA_ENV"

wrapper=()
[ -n "${HY4_WRAPPER:-}" ] && read -r -a wrapper <<< "$HY4_WRAPPER"

# Match only the TP2 production process. Root NPU sidecars can share the
# `gufo` process name; `pkill/pgrep -x gufo` would match them too, stalling
# stop by 20 s and (as root) killing the 8090/8091 services.
PROD_CMD_RE='^/[^ ]*/gufo(-hy4)? serve .*--tp-world-size 2'
prod_pgrep() { pgrep -f -- "$PROD_CMD_RE" 2>/dev/null || true; }
prod_pkill() { pkill "-$1" -f -- "$PROD_CMD_RE" 2>/dev/null || true; }

case "${1:-}" in
  start)
    if [ ! -x "$BIN" ]; then
      echo "error: gufo binary not executable at $BIN" >&2
      exit 1
    fi
    if [ ! -f "$MODEL" ]; then
      echo "error: model file not found at $MODEL" >&2
      exit 1
    fi
    mkdir -p "$CACHE"

    prod_pkill 9
    sleep 1

    if [ "$RANK" = "1" ] && [ -n "$WIRED_IF" ] && \
       ! ip route get "$BOOTSTRAP" 2>/dev/null | grep -q "dev $WIRED_IF "; then
      sudo -n ip route replace "$BOOTSTRAP/32" dev "$WIRED_IF" metric 50 \
        || echo "warning: $BOOTSTRAP is not routed over $WIRED_IF"
    fi

    if [ -f /sys/class/accel/accel0/device/power/control ] && \
       [ "$(cat /sys/class/accel/accel0/device/power/control 2>/dev/null || true)" != "on" ]; then
      if [ -w /sys/class/accel/accel0/device/power/control ]; then
        echo on > /sys/class/accel/accel0/device/power/control 2>/dev/null || true
      else
        echo on | sudo -n tee /sys/class/accel/accel0/device/power/control >/dev/null 2>&1 || true
      fi
    fi

    batch_spec_arg=()
    if [ -n "${HY4_BATCH_SPEC_K:-}" ]; then
      batch_spec_arg=("HY4_BATCH_SPEC_K=$HY4_BATCH_SPEC_K")
    fi
    # Serving pool defaults to 16 fused sessions for `hy4.1` (`16 × 512K`, `524288`; legacy `hy4`
    # stays 12 sessions / `524288`). `HY4_CONTEXT=1048576` remains an explicit opt-in `1M`
    # override. The default checkpoint layout is lossless FP16
    # `layout 7` (`v1.0.1` · `b102-step44-512k`): full-attention MLA rows stay 100% lossless FP16
    # (1,152 B/row) while SWA window components are trimmed 4,607 -> 512 rows, so 4K checkpoints
    # shrink 221.7 -> 88.0 MB (-60.3%), 8K -47.5%, 16K -30.6% and 48K -14.6%; the `-swatrim`
    # `state_abi` suffix keeps trimmed/untrimmed checkpoints apart, and the persistence yield is
    # widened 2 s -> 15 s so fsync stays out of cold prefill. Opt out of the trim only for A/B
    # runs: HY4_NO_STEP29_SWA_TRIM=1 (resumes legacy `layout 5`) or /tmp/hy4-no-step29-swa-trim.
    # Step 30 adds three default-ON lossless wins with nothing to configure: the 96-row FP16
    # all-reduce verify cap (+8.1% on 12-way concurrency; HY4_NO_STEP30_AR_F16=1 or
    # /tmp/hy4-no-step30-ar-f16 reverts to 64 rows), Bf16GemmWmmaHy4V2 + 6 fused ViT epilogues
    # (-25.7% GEMM+EPI; HY4_NO_STEP30_VIT_GEMM=1 or /tmp/hy4-no-step30-vit-gemm) and the
    # hy4_head_top4 TIGHT_1.0 sampled Top-4 tree (HY4_NO_STEP30_SAMPLED_TREE=1 or
    # /tmp/hy4-no-step30-sampled-tree; live shape /tmp/hy4-sampled-{max-nodes,max-frontier,k,
    # root-gap,branch-gap,min-accept}). HY4_NO_STEP30=1 disables all three at once.
    # Opt-in Step 30 experiments measured net-negative and stay OFF: HY4_DFLY_Q4K=1 (Q4_K drafter
    # backbone, with a Q4_K drafter copy under /data/hy4/dfly2-q4k.safetensors) and
    # HY4_STEP30_NPU_ARENA2=1 (second 207-op / 1,296 MiB NPU arena, +2.53 GiB host RAM).
    # Opt-in Q8_0 MLA KV on top: leave HY4_KV_Q8 unset (or `0`) for lossless FP16 (`layout 7`);
    # `HY4_KV_Q8=1` forces Q8 (`672 B/row`, `layout 6`, `-41.7%` MLA KV) and `HY4_KV_Q8=auto`
    # enables it when the resolved context >= HY4_KV_Q8_AUTO_MIN_CTX (default `1048576`, so
    # `512K` stays lossless FP16 `layout 7` and only opt-in `1M` can auto-enable Q8). This
    # script automatically appends `-q8kv` to the resolved cache dir when Q8 is active (unless
    # it already ends in `-q8kv`), so `layout 6` and `layout 7` never share checkpoints.
    #
    # Steps 31-44 (`v1.0.1` · `b102-step44-512k`) are default-ON lossless paths with nothing to configure:
    #   * Step 31: mid-T dispatch cliffs + fused ViT kQkvSplitBf16; opt out with HY4_NO_STEP31=1
    #     or /tmp/hy4-no-step31.
    #   * Step 32: unsplit in-pass checkpoints (+17.1% ~1.4K prefill) + MlaPrefillFastKernel hole
    #     fills; opt out with HY4_NO_STEP32=1 or /tmp/hy4-no-step32.
    #   * Step 33: sampled/constrained mixed riders, disk-to-RAM promotion and zero-spill
    #     indexer/router kernels; opt out with HY4_NO_STEP33=1 or /tmp/hy4-no-step33.
    #   * Step 34: post-image multimodal Tree + PLD (+79.5% corpus-warm), ViT <= 64-row slice
    #     yield, half-vocab TP2 stitch + subset verify logits, --sessions > 8 queue auto-scaling,
    #     and symmetric L1 RAM borrowing (+8 GiB up to 24 GiB/rank with the default
    #     `--cache-ram-bytes 17179869184`; use `--cache-ram-bytes off` for disk-only L2); opt out
    #     with HY4_NO_STEP34=1, HY4_NO_STEP34_L1_LEND=1 or /tmp/hy4-no-step34.
    #   * Step 35: zero-page-cache `O_DIRECT + io_uring` L2 NVMe I/O + 8x4 MiB parallel prefetch
    #     with 4-deep pipelined SDMA CopyRowsIn on Rank 1 (2.55x faster 40K restore, 0.0 MiB page
    #     cache); opt out with HY4_NO_STEP35=1 or /tmp/hy4-no-step35.
    #   * Step 36: hipGraph DFly replay + zero-DFly PLD pre-bypass; opt out with HY4_NO_STEP36=1
    #     or /tmp/hy4-no-step36.
    #   * Step 37: Hy4.1-flash + DFly2.1 default (`HY4_VARIANT=hy4` rolls back to Hy4-flash +
    #     DFly2), intra-block causal DFly2.1 block MLA (`HY4_NO_STEP37_CAUSAL=1` or
    #     /tmp/hy4-no-step37-causal reverts to non-causal), compact batch base_logits, and
    #     always-resident Q8_0 LC mirror (promoted default-ON in Step 38).
    #   * Step 38 (`b94-step38`): official AngelSlim imatrix Q4_K_M Shard 1 (`hy4.1` defaults
    #     to 16x512K `524288` lossless FP16; legacy `hy4` stays `524288`; opt-in `1M` via
    #     `HY4_CONTEXT=1048576` with optional `HY4_KV_Q8=auto`),
    #     auto-scaled 6,672 MiB / 67.1M-row mlocked Engram RAM cache on >= 96 GiB hosts
    #     (`HY4_ENGRAM_CACHE_MB` override), DflyDraftBatch hipGraph capture across na=1..12,
    #     and default-ON DFly2.1 Q8_0 LC mirror (`HY4_DFLY21_LC_Q8=0` or
    #     /tmp/hy4-no-step38-lc-q8 reverts to BF16). Opt out via HY4_NO_STEP38=1,
    #     HY4_NO_STEP38_{ENGRAM_CACHE,BATCH_GRAPH,LC_Q8}=1 or /tmp/hy4-no-step38*.
    #   * Step 39 (`b95-step39`): default-ON lazy 64-probe-overflow SessionSam (2x32,768 =
    #     65,536-token online Suffix Automaton waking only when a 3-gram chain hits 64 probes
    #     with best_mlen < 8, 0 B idle overhead; +19.75% on 80-record audit-log blindspots; opt
    #     out via HY4_NO_STEP39=1, HY4_NO_STEP39_SAM=1 or /tmp/hy4-no-step39-sam; eager mode
    #     via HY4_STEP39_SAM_EAGER=1). Opt-in OFF after dual-APU ABBA: HY4_STEP39_LOCAL_DFLY=1
    #     (-3.35%), HY4_STEP39_LOCAL_SLOTS_ONLY=1 (-2.69%), HY4_STEP39_MOE_PRUNE=1 (-0.48%),
    #     HY4_STEP39_SAM_GRAFT=1 (-0.06%).
    #   * Step 40 (`b97-step40`): zero-`userptr` lendable 2 MiB VMM `state_pages` L1 cache
    #     (boot pre-commit capped by `HY4_STEP40_BOOT_RESERVE_GIB`, default `16`; refuses runtime
    #     `hipHostRegister` fallback so `long_term_pinned_bytes=0`; opt out via
    #     `HY4_NO_STEP40_STATE_PAGES=1` or `/tmp/hy4-no-step40-state-pages`), foreground
    #     `PagePool::Acquire` auto-borrow (`HY4_NO_STEP40_BORROW=1` or `/tmp/hy4-no-step40-borrow`;
    #     master opt-out `HY4_NO_STEP40=1` or `/tmp/hy4-no-step40`), and the `>512K`
    #     `PrefillBesideDecode` `prefill_lookahead` non-overlap fix.
    #   * Step 41 (`b98-step41`): default-ON lossless 41B `s^2/27` 2-bit dithered head screen
    #     (`HY4_NO_STEP41_HEAD_SCREEN=1`), 41C XOR-swizzled F16 LDS + `Q8Half` with `kWholeFrag`
    #     spill guard (`HY4_NO_STEP41_F16_SWIZZLE=1`), 41D `InstantiateGraph` stream-query fence
    #     (`HY4_NO_STEP41_GRAPH_FENCE=1`), and 41E cache tail trim / `returns_memory` / `grid_reach`
    #     (`HY4_NO_STEP41_CACHE_TAIL=1`). Master opt-out: `HY4_NO_STEP41=1` or `/tmp/hy4-no-step41`.
    #     Track 41A knobs stay opt-in OFF by default after dual-cable APU ABBA falsification
    #     (`HY4_STEP41_{IRQ_AFFINITY,BLOCKING_SYNC,DEVICE_SEND_WINDOWS}=1` / `/tmp/hy4-step41-*`).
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
    #   * Step 43 (`b100-step43`): default-ON lossless 43A token-healing byte-aligned PLD with
    #     BPE-divergence guard, 1-shot sub-token streak-break cooldown heal, and 7-tok cold cap
    #     (`HY4_NO_STEP43_BYTE_PLD=1`), 43C concurrent `C=2..12` asymmetric `k_s` (`ema>=760`
    #     promote, `ema<180` trim) + wider batch PLD + `SyncBatchSpec` fix
    #     (`HY4_NO_STEP43_ASYM_BATCH=1`), 43D `spin_yield_mask=511` + `IBV_SEND_INLINE=256`
    #     (`HY4_NO_STEP43_RDMA=1`), and 43D fused Indexer top-k candidate remap
    #     (`HY4_NO_STEP43_LONGCTX=1`). Master opt-out: `HY4_NO_STEP43=1` or `/tmp/hy4-no-step43`.
    #     Honesty-gated opt-in OFF by default after same-boot ABBA falsification:
    #     `HY4_STEP43_DFLY=1` (`>3`-tok `DFly2.1` GEMV, +0.20 ms/r slower than WMMA),
    #     `HY4_STEP43_HOST_AR=1` (CPU-span `AllReduceHost`, 0.00% neutral), and
    #     `HY4_STEP43_HOST_AR_SLOTS=1` (GPU-slot D2H host-AR, +0.47 ms/r slower).
    #   * Step 44 (`b101-step44`, `v1.0.0`): default-ON lossless zero-copy `BorrowRowsView` +
    #     `512 MiB` unlent floor + idle long-slot reclaim + near-tail `PersistGrid` (`378K`
    #     request persisted both `376,832`/`5.91 GB` and `378,180`/`5.94 GB` in `30 ms`
    #     chunk-shared, `0` `capture_refused`), sub-8K `256`-tok in-pass grids (`pt=5975` warm
    #     turn `0.0% / 4.612 s -> 98.5% / 0.420 s`, `11.0x` faster), `C=16` single-pass
    #     `batched-w16` (`16×1M`, `860` kernels `PRIV=0`), `>=128K/256K` depth isolation
    #     (`1×378K` + `4×685` coalesced at `32.8–35.2 t/s` in `9.86–10.21 s` vs `37–58 s`),
    #     `T=160..287` short-tail SP2 (`-30.1 ms` / `-6.1%` TTFT), opt-in `HY4_KV_Q8=auto`
    #     (`>=1M`, `-41.7%` MLA KV) with `-q8kv` isolation, and thread-safe `Reset`/`Invalidate`
    #     (`current_` clobber removed, `reset_stream_`, `shared_corpus_mu_`, `STRESS_OK 11/11`,
    #     `0` errors). Opt-out: `HY4_NO_STEP44=1` or `/tmp/hy4-no-step44`, plus `HY4_NO_STEP44_*`
    #     sub-toggles / `/tmp/hy4-no-step44-*` sentinels.
    #   * Step 44.1 (`b102-step44-512k`, `v1.0.1`): default `16 × 512K` lossless FP16 `layout 7`
    #     pool (`full_context_sessions=2`, `shared_state_bytes=13,771,530,640` / `12.83 GiB`,
    #     `VmSwap: 0 kB` on both nodes), `Step44StateCapEnabled()` `16 GiB` L1-cache/Rank 1
    #     headroom reservation in `StateCapacityBytes()` (opt out with
    #     `HY4_NO_STEP44_STATE_CAP=1`; capacity override `HY4_STATE_CAPACITY_GIB`), `>=256K`
    #     solo tree isolation extended to `StepPrefillBesideDecode` (`512K` depth decode
    #     `2.5 -> 30.9 tok/s`, `12.4×`), `C=5..8` `verify_budget` capped at `T <= 32`
    #     (`ema >= 460` row-cap promotion restricted to `C <= 4`; Distinct Cold `C8`
    #     `102.3 -> 120.4 agg`, `16.7 med`, `TTFT p95 765 ms`, `SLO max_streams 4 -> 8`), and
    #     `Step44AutoKvQ8Enabled` default `min_ctx` `524288 -> 1048576` (`512K` stays lossless
    #     FP16 `layout 7`; opt-in `HY4_CONTEXT=1048576` still supports `HY4_KV_Q8=auto` -> `-q8kv`).
    env ${ld_env_arg[@]+"${ld_env_arg[@]}"} ${GRACE:+$GRACE} ${DFLY_ENV:+$DFLY_ENV} ${PRELOAD:+$PRELOAD} \
      ${batch_spec_arg[@]+"${batch_spec_arg[@]}"} \
      ${extra_env_args[@]+"${extra_env_args[@]}"} \
      "${extra[@]}" \
      GUFO_NPU_DESIGNS="${GUFO_NPU_DESIGNS:-$SCRIPT_DIR/npu-designs}" \
      HY4_MTP=1 \
      HY4_SPEC_K="${HY4_SPEC_K:-$DEFAULT_SPEC_K}" \
      HY4_DRAFT_Q8="${HY4_DRAFT_Q8:-1}" \
      HY4_Q8_OUTPUT_HEAD="${HY4_Q8_OUTPUT_HEAD:-1}" \
      HY4_CHUNK_TOKENS="${HY4_CHUNK_TOKENS:-4096}" \
      HSA_OVERRIDE_GFX_VERSION=11.5.1 \
      "${wrapper[@]}" "$BIN" serve \
      --host "$HOST" --port "$PORT" llm \
      --model "$MODEL" \
      "${MODEL_NAME_ARGS[@]}" \
      "${MMPROJ_ARGS[@]}" "${VISION_PIXEL_ARGS[@]}" \
      --tp-world-size 2 --tp-rank "$RANK" \
      --tp-bootstrap-host "$BOOTSTRAP" \
      --tp-bootstrap-port "$BOOTSTRAP_PORT" --tp-control-port "$CONTROL_PORT" \
      --tp-control-token "$TP_TOKEN" \
      --tp-rdma-device "$RDMA_DEV" \
      --cache-ram-bytes "${HY4_CACHE_RAM_BYTES:-17179869184}" \
      --cache-disk "$CACHE" --cache-disk-bytes "${HY4_CACHE_DISK_BYTES:-68719476736}" \
      --sessions "${HY4_SESSIONS:-$DEFAULT_SESSIONS}" --context "$CTX" \
      --think "${HY4_THINK:-auto}" --speculative mtp > "$LOG" 2>&1 &
    echo "rank $RANK starting, log $LOG"
    if [ "$RANK" = "0" ] && [ -n "${HY4_WARMUP_SCRIPT:-}" ] && [ -x "${HY4_WARMUP_SCRIPT}" ]; then
      nohup "${HY4_WARMUP_SCRIPT}" > /tmp/hy4-warmup.log 2>&1 &
    fi
    ;;
  stop)
    prod_pkill TERM
    n=0
    while [ "$n" -lt 40 ]; do
      [ -z "$(prod_pgrep)" ] && break
      sleep 0.5
      n=$((n + 1))
    done
    prod_pkill 9
    echo "rank $RANK stopped"
    ;;
  status)
    if [ "$RANK" = "0" ]; then
      curl -sf -m 3 "http://127.0.0.1:${PORT}/v1/models" || echo "not up"
    else
      pgrep -af -- "$PROD_CMD_RE" | head -2 || echo "not up"
    fi
    ;;
  *)
    echo "usage: $0 {start|stop|status} <rank:0|1>" >&2
    exit 2
    ;;
esac
