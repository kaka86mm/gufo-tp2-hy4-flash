#!/usr/bin/env bash
# DEPRECATED legacy v0.x Hy4-flash launcher: one rank per host.
# Kept only so existing script paths and docs keep working. Use the maintained
# release launcher at ../../ops/hy4-tp2.sh instead.
# Usage: hy4-tp2.sh {start|stop|status} <rank>
#   rank 0 -> host 0 (192.0.2.10), model + cache on /data
#   rank 1 -> host 1 (192.0.2.11), model + cache on /data
set -uo pipefail

RANK="${2:-0}"
BOOTSTRAP="${HY4_TP_HOST:-192.0.2.10}"
BIN_R0="${HY4_BIN_R0:-./build-hy4-serve/gufo}"
BIN_R1="${HY4_BIN_R1:-$HOME/gufo-hy4}"
DFLY_ENV=""
if [ "$RANK" = "0" ]; then
  BIN="$BIN_R0"
  MODEL=/data/hy4/Q4_K_M/Hy4-flash-Q4_K_M-00001-of-00002.gguf
  CACHE=/data/hy4-accept512-r0
  PORT=8080
  HOST=0.0.0.0
  LIBENV=""
  EXTRA=""
  # Rank 1 sends its bulk Hello only after slots, backing, TpPeerStore
  # recovery, and constraint vocabulary are ready; keep a minimal 2s settle.
  GRACE="GUFO_TP_LOAD_GRACE_SECONDS=${GUFO_TP_LOAD_GRACE_SECONDS:-2}"
  if [ -f /data/hy4/dfly2.safetensors ]; then
    DFLY_ENV="HY4_DFLY_MODEL=/data/hy4/dfly2.safetensors"
  elif [ -f /data/hy4/dfly2-zero.safetensors ]; then
    DFLY_ENV="HY4_DFLY_MODEL=/data/hy4/dfly2-zero.safetensors"
  fi
else
  BIN="$BIN_R1"
  MODEL=/data/hy4/Q4_K_M/Hy4-flash-Q4_K_M-00001-of-00002.gguf
  CACHE=/data/hy4-accept512-r1
  PORT=8081
  HOST=127.0.0.1
  LIBENV="LD_LIBRARY_PATH=/opt/rocm-7.2.4/lib:$HOME/hy4-libs"
  EXTRA=""
  GRACE=""
  if [ -f /data/hy4/dfly2.safetensors ]; then
    DFLY_ENV="HY4_DFLY_MODEL=/data/hy4/dfly2.safetensors"
  elif [ -f /data/hy4/dfly2-zero.safetensors ]; then
    DFLY_ENV="HY4_DFLY_MODEL=/data/hy4/dfly2-zero.safetensors"
  fi
fi
LOG="/tmp/hy4-tp2-r${RANK}.log"

case "${1:-}" in
  start)
    pkill -9 -x gufo 2>/dev/null
    pkill -9 -x gufo-hy4 2>/dev/null
    sleep 1
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
    RDMA_DEV="${HY4_RDMA_DEVICE:-auto}"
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
    BATCH_SPEC_ENV=()
    [ -n "${HY4_BATCH_SPEC_K:-}" ] && BATCH_SPEC_ENV=("HY4_BATCH_SPEC_K=$HY4_BATCH_SPEC_K")
    # Serving pool defaults to 12 fused sessions. Opt-in Q8_0 MLA KV: export HY4_KV_Q8=1
    # (672 B/row, `layout 6`, "-q8kv" cache identity) with a dedicated
    # /data/hy4-cache/hy4-cache-r*-q8kv cache dir; the default FP16 path is 100% lossless.
    env $LIBENV $GRACE $DFLY_ENV "${BATCH_SPEC_ENV[@]}" \
      GUFO_NPU_DESIGNS="${GUFO_NPU_DESIGNS:-$REPO_ROOT/ops/npu-designs}" \
      HY4_MTP=1 HY4_SPEC_K=${HY4_SPEC_K:-6} HY4_DRAFT_Q8=${HY4_DRAFT_Q8:-1} \
      HY4_Q8_OUTPUT_HEAD=${HY4_Q8_OUTPUT_HEAD:-1} HY4_CHUNK_TOKENS=${HY4_CHUNK_TOKENS:-4096} \
      HSA_OVERRIDE_GFX_VERSION=11.5.1 "$BIN" serve \
      --host "$HOST" --port "$PORT" llm \
      --model "$MODEL" \
      --tp-world-size 2 --tp-rank "$RANK" \
      --tp-bootstrap-host "$BOOTSTRAP" \
      --tp-bootstrap-port 18515 --tp-control-port 18516 --tp-control-token tp2m \
      --tp-rdma-device "$RDMA_DEV" \
      --cache-ram-bytes ${HY4_CACHE_RAM_BYTES:-17179869184} \
      --cache-disk "$CACHE" --cache-disk-bytes ${HY4_CACHE_DISK_BYTES:-68719476736} \
      --sessions ${HY4_SESSIONS:-12} --context ${HY4_CONTEXT:-524288} --think ${HY4_THINK:-auto} --speculative mtp > "$LOG" 2>&1 &
    echo "rank $RANK starting, log $LOG"
    if [ "$RANK" = "0" ] && [ "${HY4_NO_WARMUP:-0}" != "1" ]; then
      nohup "$HOME/hy4-warmup.sh" > /tmp/hy4-warmup.log 2>&1 &
    fi
    ;;
  stop)
    # Terminate cleanly so the component cache flushes its manifest;
    # SIGKILL only when the process ignores SIGTERM.
    pkill -TERM -x gufo 2>/dev/null
    pkill -TERM -x gufo-hy4 2>/dev/null
    n=0
    while [ "$n" -lt 40 ]; do
      pgrep -x gufo >/dev/null 2>&1 || pgrep -x gufo-hy4 >/dev/null 2>&1 || break
      sleep 0.5
      n=$((n + 1))
    done
    pkill -9 -x gufo 2>/dev/null
    pkill -9 -x gufo-hy4 2>/dev/null
    echo "rank $RANK stopped"
    ;;
  status)
    if [ "$RANK" = "0" ]; then
      curl -s -m 3 http://127.0.0.1:8080/v1/models || echo "not up"
    else
      pgrep -ax gufo-hy4 | head -2 || echo "not up"
    fi
    ;;
  *)
    echo "usage: $0 {start|stop|status} <rank>"; exit 2
    ;;
esac
