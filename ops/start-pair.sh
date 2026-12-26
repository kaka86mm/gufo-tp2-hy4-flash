#!/usr/bin/env bash
# Start both ranks of the Hy4-Flash TP2+SP2 pair from Rank 0's host (`v1.0.1` / `b102-step44-512k`):
# Rank 0 locally, then Rank 1 over SSH as soon as Rank 0's control listener is up,
# then waits until `/ready` reports `hy4.1-flash` / `hy4-flash` ("pair up"). Older builds without
# a `/ready` endpoint fall back to `/v1/models` advertising `hy4`.
#
# Usage:
#   cp ops/env.example.sh ops/env.sh   # first time
#   ./ops/start-pair.sh
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="$SCRIPT_DIR/env.sh"
if [ -f "$ENV_FILE" ]; then
  # shellcheck disable=SC1090
  source "$ENV_FILE"
fi

peer="${HY4_PEER:-192.0.2.11}"
remote_ops="${HY4_REMOTE_OPS_DIR:-$SCRIPT_DIR}"
port_r0="${HY4_PORT_R0:-8080}"

variant="${HY4_VARIANT:-hy4.1}"
if [ "$variant" = "hy4" ]; then
  default_ctx=524288
  default_sessions=12
else
  default_ctx=524288
  default_sessions=16
fi
base=( "HY4_CONTEXT=${HY4_CONTEXT:-$default_ctx}" "HY4_SESSIONS=${HY4_SESSIONS:-$default_sessions}" )
# Default MLA KV / checkpoint layout is lossless FP16 `layout 7` (`v1.0.1` · `b102-step44-512k`):
# full-attention MLA rows keep 100% lossless FP16 (1,152 B/row) while SWA window components are
# trimmed 4,607 -> 512 rows, cutting 4K checkpoints 221.7 -> 88.0 MB (-60.3%), 8K -47.5%,
# 16K -30.6% and 48K -14.6%; trimmed checkpoints carry a `-swatrim` `state_abi` suffix. The same
# release widens the persistence yield 2 s -> 15 s so fsync stays out of cold prefill. Export
# HY4_NO_STEP29_SWA_TRIM=1 (or touch /tmp/hy4-no-step29-swa-trim) to resume the legacy untrimmed
# `layout 5` path for A/B runs.
#
# Step 30 (`v0.8.0`) ships three default-ON lossless wins with nothing to configure: the 96-row
# FP16 all-reduce verify cap (+8.1% on 12-way concurrency, HY4_NO_STEP30_AR_F16=1 or
# /tmp/hy4-no-step30-ar-f16 reverts to 64 rows), Bf16GemmWmmaHy4V2 + 6 fused ViT epilogues
# (-25.7% GEMM+EPI, HY4_NO_STEP30_VIT_GEMM=1 or /tmp/hy4-no-step30-vit-gemm) and the
# hy4_head_top4 TIGHT_1.0 sampled Top-4 tree (HY4_NO_STEP30_SAMPLED_TREE=1 or
# /tmp/hy4-no-step30-sampled-tree; live shape via /tmp/hy4-sampled-{max-nodes,max-frontier,k,
# root-gap,branch-gap,min-accept}). HY4_NO_STEP30=1 disables all three at once.
#
# Optional Step 30 experiments are opt-in only because both measured net-negative for the pair:
#   * Track 1B Q4_K drafter backbone (+0.9% code / -1.7% story / -3.9% 4K code / -3.1% conc 12,
#     +434.5 MiB/rank VRAM) with a Q4_K drafter copy kept under /data/hy4:
#       # export HY4_DFLY_MODEL_R0=/data/hy4/dfly2-q4k.safetensors
#       # export HY4_DFLY_MODEL_R1=/data/hy4/dfly2-q4k.safetensors
#       # export HY4_DFLY_Q4K=1
#   * Track 3 second XDNA2 NPU arena (207 ops / 1,296 MiB; SHEXP_ONLY 0.0%..+0.8% but
#     ROUTED_UP -15.9%, WQA -9.8%, WQB -6.7%, +2.53 GiB host RAM):
#       # export HY4_STEP30_NPU_ARENA2=1
#
# Steps 31-44 (`v1.0.1` · `b102-step44-512k`) ship default-ON lossless improvements with nothing to
# configure; each keeps a live opt-out:
#   * Step 31: mid-T dispatch cliffs + fused ViT kQkvSplitBf16 (HY4_NO_STEP31=1 / /tmp/hy4-no-step31)
#   * Step 32: unsplit in-pass checkpoints (+17.1% ~1.4K prefill) + MlaPrefillFastKernel hole fills
#     (HY4_NO_STEP32=1 / /tmp/hy4-no-step32)
#   * Step 33: sampled/constrained mixed riders, disk-to-RAM promotion, zero-spill indexer/router
#     kernels (HY4_NO_STEP33=1 / /tmp/hy4-no-step33)
#   * Step 34: post-image multimodal Tree + PLD (+79.5%), ViT <= 64-row slice yield (+23.7%),
#     half-vocab TP2 stitch + subset verify logits, --sessions > 8 queue auto-scaling, and
#     symmetric +8 GiB L1 RAM borrowing up to 24 GiB/rank with `--cache-ram-bytes 17179869184`
#     (use `--cache-ram-bytes off` for disk-only L2); opt out with HY4_NO_STEP34=1,
#     HY4_NO_STEP34_L1_LEND=1 or /tmp/hy4-no-step34
#   * Step 35: zero-page-cache `O_DIRECT + io_uring` L2 NVMe I/O + 8-lane Rank 1 restore
#     (2.55x faster 40K restore, 0.0 MiB page cache); opt out with HY4_NO_STEP35=1 or
#     /tmp/hy4-no-step35.
#   * Steps 36-44 (`b90..b101`, `v1.0.0`): zero-DFly PLD pre-bypass + DFly2 hipGraph replay;
#     `Hy4.1-Flash` + `DFly2.1` drafter (`HY4_VARIANT=hy4` rolls back); auto-scaled Engram RAM
#     cache (`HY4_ENGRAM_CACHE_MB`) + default-ON DFly2.1 Q8 LC mirror; default-ON lazy SessionSam;
#     native 1M context + zero-`userptr` VMM `state_pages` L1 pool; dithered output-head screen,
#     XOR-swizzled F16 MLA LDS & graph-fence fix; anti-jitter FP32 verify AR, session-slot
#     isolation, `mode=3` `5+2` dual-branch Y-tree PLD + `N7_F3` Greedy tree; byte-aligned
#     token-healing PLD, asymmetric `k_s` batch scheduling, RDMA `spin=511/inline=256` and fused
#     Indexer top-k remap; Step 44 zero-copy `BorrowRowsView`, sub-8K in-pass grids (11.0x warm
#     turn), `C=16` single-pass `batched-w16` (16x1M, 860 kernels PRIV=0), depth isolation,
#     short-tail SP2, opt-in `HY4_KV_Q8=auto` (`-q8kv` isolation) and thread-safe
#     `Reset`/`Invalidate`. Opt out with HY4_NO_STEP36..44 / `/tmp/hy4-no-step36..44` and
#     sub-toggles `HY4_NO_STEP3x_*` / `HY4_NO_STEP44_*` / `/tmp/hy4-no-step3x-*`.
#   * Step 44.1 (`b102-step44-512k`, `v1.0.1`): `hy4.1` defaults to `16 × 512K` (`524288`)
#     lossless FP16 `layout 7` (`full_context_sessions=2`, `shared_state_bytes=13,771,530,640`
#     / `12.83 GiB`, `VmSwap: 0 kB` on both nodes; `HY4_CONTEXT=1048576` remains opt-in `1M`),
#     `Step44StateCapEnabled()` `16 GiB` L1-cache/Rank 1 headroom reservation in
#     `StateCapacityBytes()` (`HY4_NO_STEP44_STATE_CAP=1` opts out; `HY4_STATE_CAPACITY_GIB`
#     overrides capacity), `>=256K` solo tree isolation extended to `StepPrefillBesideDecode`
#     (`512K` depth decode `2.5 -> 30.9 tok/s`, `12.4×`), `C=5..8` `verify_budget` capped at
#     `T <= 32` (Distinct Cold `C8` `102.3 -> 120.4 agg`, `16.7 med`, `TTFT p95 765 ms`,
#     `SLO max_streams 4 -> 8`), and `Step44AutoKvQ8Enabled` default `min_ctx`
#     `524288 -> 1048576` (`512K` stays lossless FP16 `layout 7`; opt-in `HY4_CONTEXT=1048576`
#     still supports `HY4_KV_Q8=auto` -> `-q8kv`).
#
# Optional: opt-in Q8_0 MLA KV (`HY4_KV_Q8=auto|1`, `layout 6`, 672 B/row, `-41.7%` MLA KV,
# 5 x 512K slots) layered on the lossless FP16 `layout 7` default. `auto` enables Q8 when the
# resolved context >= `HY4_KV_Q8_AUTO_MIN_CTX` (default `1048576`, so `512K` stays lossless
# FP16 and only opt-in `1M` auto-enables Q8); `ops/hy4-tp2.sh` appends
# `-q8kv` to the cache dir automatically so layout 6 and layout 7 never share checkpoints.
[ -n "${HY4_VARIANT:-}" ] && base+=( "HY4_VARIANT=$HY4_VARIANT" )
[ -n "${HY4_KV_Q8:-}" ] && base+=( "HY4_KV_Q8=$HY4_KV_Q8" )
[ -n "${HY4_KV_Q8_AUTO_MIN_CTX:-}" ] && base+=( "HY4_KV_Q8_AUTO_MIN_CTX=$HY4_KV_Q8_AUTO_MIN_CTX" )
[ -n "${HY4_ENGRAM_CACHE_MB:-}" ] && base+=( "HY4_ENGRAM_CACHE_MB=$HY4_ENGRAM_CACHE_MB" )
[ -n "${HY4_STATE_CAPACITY_GIB:-}" ] && base+=( "HY4_STATE_CAPACITY_GIB=$HY4_STATE_CAPACITY_GIB" )
[ -n "${HY4_NO_STEP44_STATE_CAP:-}" ] && base+=( "HY4_NO_STEP44_STATE_CAP=$HY4_NO_STEP44_STATE_CAP" )
[ -n "${HY4_WRAPPER:-}" ] && base+=( "HY4_WRAPPER=$HY4_WRAPPER" )
[ -n "${HY4_THINK:-}" ] && base+=( "HY4_THINK=$HY4_THINK" )
[ -n "${HY4_NO_GPU_WINDOWS:-}" ] && base+=( "HY4_NO_GPU_WINDOWS=$HY4_NO_GPU_WINDOWS" )
[ -n "${HY4_EXTRA_ENV:-}" ] && base+=( "HY4_EXTRA_ENV=$HY4_EXTRA_ENV" )
[ -n "${HY4_CACHE_RAM_BYTES:-}" ] && base+=( "HY4_CACHE_RAM_BYTES=$HY4_CACHE_RAM_BYTES" )
[ -n "${HY4_CACHE_DISK_BYTES:-}" ] && base+=( "HY4_CACHE_DISK_BYTES=$HY4_CACHE_DISK_BYTES" )
[ -n "${HY4_DFLY_MODEL_R0:-}" ] && base+=( "HY4_DFLY_MODEL_R0=$HY4_DFLY_MODEL_R0" )
[ -n "${HY4_DFLY_MODEL_R1:-}" ] && base+=( "HY4_DFLY_MODEL_R1=$HY4_DFLY_MODEL_R1" )

r0_env=( "${base[@]}" )
r1_env=( "${base[@]}" )
[ -n "${HY4_BIN_R0:-}" ] && r0_env+=( "HY4_BIN=$HY4_BIN_R0" )
[ -n "${HY4_BIN_R1:-}" ] && r1_env+=( "HY4_BIN=$HY4_BIN_R1" )

wire() {
  local out="" item
  for item in "$@"; do
    out+=" $(printf '%q' "$item")"
  done
  printf '%s' "${out# }"
}

echo "[$(date +%T)] rank 0: $(wire "${r0_env[@]}") $SCRIPT_DIR/hy4-tp2.sh start 0"
log="/tmp/hy4-tp2-r0.log"
started=$(date +%s)
nohup env "${r0_env[@]}" "$SCRIPT_DIR/hy4-tp2.sh" start 0 > /dev/null 2>&1 < /dev/null &

fresh() { [ "$(stat -c %Y "$log" 2>/dev/null || echo 0)" -ge "$started" ]; }
for _ in $(seq 1 60); do
  fresh && grep -q "event=queue_budget" "$log" 2>/dev/null && break
  sleep 0.5
done

echo "[$(date +%T)] rank 0 listens; rank 1 ($peer): $(wire "${r1_env[@]}") $remote_ops/hy4-tp2.sh start 1"
# shellcheck disable=SC2029
ssh -n -o BatchMode=yes -o ConnectTimeout=5 "$peer" \
    "nohup env $(wire "${r1_env[@]}") $(printf '%q' "$remote_ops/hy4-tp2.sh") start 1 > /dev/null 2>&1 < /dev/null &" \
    || echo "rank 1 did not start"

# `v0.5.0` (`b72-step22-ttft`) serves `/ready` with the model name and a
# `p50 = 0.33 ms` fast lane under full load; builds up to `v0.4.0` only expose
# `/v1/models`, so keep that as the compatibility fallback.
serving() {
  local body
  body=$(curl -fs -m 2 "http://127.0.0.1:${port_r0}/ready" 2>/dev/null || true)
  if [ -n "$body" ]; then
    printf '%s' "$body" | grep -Eq 'hy4(\.1)?-flash'
    return $?
  fi
  curl -s -m 2 "http://127.0.0.1:${port_r0}/v1/models" 2>/dev/null | grep -q hy4
}

for _ in $(seq 1 240); do
  if serving; then
    echo "[$(date +%T)] pair up"
    exit 0
  fi
  if fresh && grep -q "timed out\|Error creating" "$log" 2>/dev/null; then
    echo "[$(date +%T)] rank 0 failed: $(grep 'timed out\|Error creating' "$log" | tail -1)"
    exit 1
  fi
  sleep 5
done

echo "[$(date +%T)] rank 0 not serving after twenty minutes"
exit 1
