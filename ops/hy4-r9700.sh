#!/usr/bin/env bash
# Single-GPU (32 GB GDDR6) or dual-GPU (2x 32 GB GDDR6, TP2 over HIP IPC)
# launcher for Hy4-Flash on AMD Radeon AI PRO R9700 (gfx1201 / RDNA 4).
#
# No InfiniBand/RoCE RDMA hardware or libibverbs is required for single-host
# 2x R9700 TP2: both ranks exchange partials directly via HIP IPC P2P over
# PCIe 5.0 (with automatic host-pinned POSIX shared-memory fallback).
#
# Usage:
#   ops/hy4-r9700.sh single [start|stop|status]
#   ops/hy4-r9700.sh tp2    [start|stop|status]
#
# Key environment overrides:
#   GUFO_BIN              Path to gfx1201 gufo binary (default: ./build-gfx1201/gufo)
#   HY4_MODEL             Path to Hy4-Flash GGUF (default: /data/hy4/model.gguf)
#   HY4_VISION_MODEL      Optional mmproj GGUF path (default: empty)
#   HY4_HOST / HY4_PORT   OpenAI API bind address/port (default: 0.0.0.0:8080)
#   HY4_CONTEXT           Max context tokens (default: 65536 single / 131072 tp2)
#   HY4_SESSIONS          Max concurrent sessions (default: 4 single / 8 tp2)
#   HY4_HIP_DEVICE        GPU index for single mode (default: 0)
#   HY4_TP_DEV0 / DEV1    GPU indices for tp2 mode (default: 0 / 1)
#   HY4_TP_TRANSPORT      "ipc" (P2P + auto SHM fallback) or "ipc-shm" (force SHM)
#   HY4_IPC_CHANNEL       Shared IPC channel name (default: hy4_r9700_tp2)
#   HY4_EXPERT_MANAGED    "auto" (default on discrete GPU), "1", or "0"
#   HY4_VRAM_RESERVE_MIB  VRAM kept free for KV/scratch before spilling experts (default: 4096)
#   HY4_KV_Q8             Set to 1 for opt-in Q8_0 MLA KV cache (-41.7% KV VRAM)
#   HY4_LOG_DIR           Log & PID directory (default: /tmp/hy4-r9700)

set -euo pipefail

MODE="${1:-tp2}"
ACTION="${2:-start}"

if [[ "$MODE" != "single" && "$MODE" != "tp2" ]]; then
  echo "Usage: $0 {single|tp2} [start|stop|status]" >&2
  exit 1
fi
if [[ "$ACTION" != "start" && "$ACTION" != "stop" && "$ACTION" != "status" ]]; then
  echo "Usage: $0 {single|tp2} [start|stop|status]" >&2
  exit 1
fi

GUFO_BIN="${GUFO_BIN:-./build-gfx1201/gufo}"
HY4_MODEL="${HY4_MODEL:-/data/hy4/Hy4-Flash-Q4_K_M.gguf}"
HY4_VISION_MODEL="${HY4_VISION_MODEL:-}"
HY4_HOST="${HY4_HOST:-0.0.0.0}"
HY4_PORT="${HY4_PORT:-8080}"
HY4_TP_PORT="${HY4_TP_PORT:-29500}"
HY4_HIP_DEVICE="${HY4_HIP_DEVICE:-0}"
HY4_TP_DEV0="${HY4_TP_DEV0:-0}"
HY4_TP_DEV1="${HY4_TP_DEV1:-1}"
HY4_TP_TRANSPORT="${HY4_TP_TRANSPORT:-ipc}"
HY4_IPC_CHANNEL="${HY4_IPC_CHANNEL:-hy4_r9700_tp2}"
HY4_EXPERT_MANAGED="${HY4_EXPERT_MANAGED:-auto}"
HY4_VRAM_RESERVE_MIB="${HY4_VRAM_RESERVE_MIB:-4096}"
HY4_KV_Q8="${HY4_KV_Q8:-0}"
HY4_LOG_DIR="${HY4_LOG_DIR:-/tmp/hy4-r9700}"

if [[ "$MODE" == "single" ]]; then
  HY4_CONTEXT="${HY4_CONTEXT:-65536}"
  HY4_SESSIONS="${HY4_SESSIONS:-4}"
else
  HY4_CONTEXT="${HY4_CONTEXT:-131072}"
  HY4_SESSIONS="${HY4_SESSIONS:-8}"
fi

mkdir -p "$HY4_LOG_DIR"

pid_alive() {
  local pf="$1"
  [[ -f "$pf" ]] || return 1
  local pid
  pid="$(cat "$pf" 2>/dev/null || true)"
  [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null
}

stop_pid() {
  local name="$1" pf="$2"
  if pid_alive "$pf"; then
    local pid
    pid="$(cat "$pf")"
    echo "[r9700] stopping $name (pid $pid)..."
    kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 30); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 0.2
    done
    kill -KILL "$pid" 2>/dev/null || true
  fi
  rm -f "$pf"
}

if [[ "$ACTION" == "stop" ]]; then
  stop_pid "rank0" "$HY4_LOG_DIR/rank0.pid"
  stop_pid "rank1" "$HY4_LOG_DIR/rank1.pid"
  stop_pid "single" "$HY4_LOG_DIR/single.pid"
  echo "[r9700] stopped."
  exit 0
fi

if [[ "$ACTION" == "status" ]]; then
  for role in single rank0 rank1; do
    pf="$HY4_LOG_DIR/${role}.pid"
    if pid_alive "$pf"; then
      echo "[r9700] $role: RUNNING (pid $(cat "$pf"))"
    else
      echo "[r9700] $role: stopped"
    fi
  done
  exit 0
fi

if [[ ! -x "$GUFO_BIN" ]]; then
  echo "[r9700] ERROR: gufo binary not found or not executable: $GUFO_BIN" >&2
  echo "[r9700] Build with: cmake -S . -B build-gfx1201 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DGUFO_EXTENSIONS=hy4_flash -DGUFO_ENABLE_TP2_RDMA=OFF && cmake --build build-gfx1201 --target gufo -j" >&2
  exit 1
fi
if [[ ! -f "$HY4_MODEL" ]]; then
  echo "[r9700] ERROR: model GGUF not found: $HY4_MODEL" >&2
  exit 1
fi

COMMON_ARGS=(
  serve
  --model "$HY4_MODEL"
  --max-context "$HY4_CONTEXT"
  --max-sessions "$HY4_SESSIONS"
)
if [[ -n "$HY4_VISION_MODEL" ]]; then
  COMMON_ARGS+=(--vision-model "$HY4_VISION_MODEL")
fi

# Export common runtime tuning for discrete R9700 (gfx1201)
export HY4_EXPERT_MANAGED
export HY4_VRAM_RESERVE_MIB
export HY4_KV_Q8

if [[ "$MODE" == "single" ]]; then
  stop_pid "single" "$HY4_LOG_DIR/single.pid"
  echo "[r9700] starting single-GPU R9700 on GPU ${HY4_HIP_DEVICE} (${HY4_HOST}:${HY4_PORT}, ctx=${HY4_CONTEXT}, expert_managed=${HY4_EXPERT_MANAGED}, vram_reserve=${HY4_VRAM_RESERVE_MIB} MiB)"
  HY4_HIP_DEVICE="$HY4_HIP_DEVICE" \
    nohup "$GUFO_BIN" "${COMMON_ARGS[@]}" \
      --host "$HY4_HOST" --port "$HY4_PORT" \
      >"$HY4_LOG_DIR/single.log" 2>&1 &
  echo $! >"$HY4_LOG_DIR/single.pid"
  echo "[r9700] single started (pid $(cat "$HY4_LOG_DIR/single.pid")), log: $HY4_LOG_DIR/single.log"
  exit 0
fi

# Dual-GPU single-host TP2 over HIP IPC P2P (with auto SHM staging fallback)
stop_pid "rank0" "$HY4_LOG_DIR/rank0.pid"
stop_pid "rank1" "$HY4_LOG_DIR/rank1.pid"

echo "[r9700] starting 2x R9700 TP2 (${HY4_TP_TRANSPORT}, channel=${HY4_IPC_CHANNEL}, GPUs=${HY4_TP_DEV0},${HY4_TP_DEV1}, ctx=${HY4_CONTEXT})"

# Rank 0 creates the IPC shared channel and binds the control/HTTP ports.
HY4_TP_TRANSPORT="$HY4_TP_TRANSPORT" \
HY4_IPC_CHANNEL="$HY4_IPC_CHANNEL" \
  nohup "$GUFO_BIN" "${COMMON_ARGS[@]}" \
    --host "$HY4_HOST" --port "$HY4_PORT" \
    --tp-world-size 2 --tp-rank 0 \
    --tp-hip-device "$HY4_TP_DEV0" \
    --tp-rdma-device "$HY4_TP_TRANSPORT" \
    --tp-bootstrap-host 127.0.0.1 \
    --tp-bootstrap-port "$HY4_TP_PORT" \
    >"$HY4_LOG_DIR/rank0.log" 2>&1 &
echo $! >"$HY4_LOG_DIR/rank0.pid"

# Give rank 0 a brief moment to create the POSIX SHM segment & control listener.
sleep 0.5

HY4_TP_TRANSPORT="$HY4_TP_TRANSPORT" \
HY4_IPC_CHANNEL="$HY4_IPC_CHANNEL" \
  nohup "$GUFO_BIN" "${COMMON_ARGS[@]}" \
    --tp-world-size 2 --tp-rank 1 \
    --tp-hip-device "$HY4_TP_DEV1" \
    --tp-rdma-device "$HY4_TP_TRANSPORT" \
    --tp-bootstrap-host 127.0.0.1 \
    --tp-bootstrap-port "$HY4_TP_PORT" \
    >"$HY4_LOG_DIR/rank1.log" 2>&1 &
echo $! >"$HY4_LOG_DIR/rank1.pid"

echo "[r9700] tp2 started: rank0 pid=$(cat "$HY4_LOG_DIR/rank0.pid") (GPU $HY4_TP_DEV0), rank1 pid=$(cat "$HY4_LOG_DIR/rank1.pid") (GPU $HY4_TP_DEV1)"
echo "[r9700] logs: $HY4_LOG_DIR/rank0.log , $HY4_LOG_DIR/rank1.log"
