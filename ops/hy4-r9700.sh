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
#   HY4_TP_PORT           TP2 bootstrap port (default: 29500)
#   HY4_TP_CONTROL_PORT   TP2 worker control port (default: 29501)
#   HY4_TP_TOKEN          TP2 worker control token (default: r9700-tp2)
#   HY4_PORT_R1           rank-1 bind port (default: 8081)
#   HY4_TP_TRANSPORT      "ipc" (P2P + auto SHM fallback) or "ipc-shm" (force SHM)
#   HY4_IPC_CHANNEL       Shared IPC channel name (default: hy4_r9700_tp2)
#   HY4_EXPERT_MANAGED    "auto" (default on discrete GPU), "1", or "0"
#   HY4_VRAM_RESERVE_MIB  VRAM kept free for KV/scratch/vision before spilling
#                         experts (default: 8192 single / 6144 tp2; the engine
#                         adds 2048 MiB on top when --mmproj is loaded)
#   HY4_KV_Q8             Set to 1 for opt-in Q8_0 MLA KV cache (-41.7% KV VRAM)
#   HY4_CACHE_DIR         Optional restart-safe continuation cache directory
#   HY4_THINK             Optional reasoning mode default: on, off, or auto
#   HY4_SPECULATIVE       Optional speculative backend selection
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
HY4_PORT_R1="${HY4_PORT_R1:-8081}"
HY4_TP_PORT="${HY4_TP_PORT:-29500}"
HY4_TP_CONTROL_PORT="${HY4_TP_CONTROL_PORT:-29501}"
HY4_TP_TOKEN="${HY4_TP_TOKEN:-r9700-tp2}"
HY4_HIP_DEVICE="${HY4_HIP_DEVICE:-0}"
HY4_TP_DEV0="${HY4_TP_DEV0:-0}"
HY4_TP_DEV1="${HY4_TP_DEV1:-1}"
HY4_TP_TRANSPORT="${HY4_TP_TRANSPORT:-ipc}"
HY4_IPC_CHANNEL="${HY4_IPC_CHANNEL:-hy4_r9700_tp2}"
HY4_EXPERT_MANAGED="${HY4_EXPERT_MANAGED:-auto}"
HY4_KV_Q8="${HY4_KV_Q8:-0}"
HY4_CACHE_DIR="${HY4_CACHE_DIR:-}"
HY4_THINK="${HY4_THINK:-}"
HY4_SPECULATIVE="${HY4_SPECULATIVE:-}"
HY4_LOG_DIR="${HY4_LOG_DIR:-/tmp/hy4-r9700}"

if [[ "$MODE" == "single" ]]; then
  HY4_CONTEXT="${HY4_CONTEXT:-65536}"
  HY4_SESSIONS="${HY4_SESSIONS:-4}"
  # Leave HY4_VRAM_RESERVE_MIB unset unless the user overrode it, so the
  # engine applies its own default (8192 MiB, or 10240 MiB with --mmproj).
  VRAM_RESERVE_DESC="${HY4_VRAM_RESERVE_MIB:-auto(8192/10240+vis)}"
else
  HY4_CONTEXT="${HY4_CONTEXT:-131072}"
  HY4_SESSIONS="${HY4_SESSIONS:-8}"
  # Leave HY4_VRAM_RESERVE_MIB unset unless the user overrode it, so the
  # engine applies its own default (6144 MiB, or 8192 MiB with --mmproj).
  VRAM_RESERVE_DESC="${HY4_VRAM_RESERVE_MIB:-auto(6144/8192+vis)}"
  # serve.cpp rejects an equal bootstrap/control port pair.
  if [[ "$HY4_TP_PORT" == "$HY4_TP_CONTROL_PORT" ]]; then
    echo "[r9700] ERROR: HY4_TP_PORT and HY4_TP_CONTROL_PORT must differ" >&2
    exit 1
  fi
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

# Grammar matches `serve.cpp`: the server options precede the `llm`
# subcommand and the model options follow it. Each rank splices in its own
# bind address around these fragments.
MODEL_ARGS=(
  llm
  --model "$HY4_MODEL"
  --context "$HY4_CONTEXT"
  --sessions "$HY4_SESSIONS"
)
if [[ -n "$HY4_VISION_MODEL" ]]; then
  MODEL_ARGS+=(--mmproj "$HY4_VISION_MODEL")
fi
if [[ -n "$HY4_CACHE_DIR" ]]; then
  MODEL_ARGS+=(--cache-disk "$HY4_CACHE_DIR")
fi
if [[ -n "$HY4_THINK" ]]; then
  MODEL_ARGS+=(--think "$HY4_THINK")
fi
if [[ -n "$HY4_SPECULATIVE" ]]; then
  MODEL_ARGS+=(--speculative "$HY4_SPECULATIVE")
fi

# Export common runtime tuning for discrete R9700 (gfx1201)
export HY4_EXPERT_MANAGED
if [[ -n "${HY4_VRAM_RESERVE_MIB:-}" ]]; then
  export HY4_VRAM_RESERVE_MIB
fi
export HY4_KV_Q8

if [[ "$MODE" == "single" ]]; then
  stop_pid "single" "$HY4_LOG_DIR/single.pid"
  echo "[r9700] starting single-GPU R9700 on GPU ${HY4_HIP_DEVICE} (${HY4_HOST}:${HY4_PORT}, ctx=${HY4_CONTEXT}, expert_managed=${HY4_EXPERT_MANAGED}, vram_reserve=${VRAM_RESERVE_DESC} MiB)"
  HY4_HIP_DEVICE="$HY4_HIP_DEVICE" \
    nohup "$GUFO_BIN" serve --host "$HY4_HOST" --port "$HY4_PORT" \
      "${MODEL_ARGS[@]}" --tp-device "$HY4_HIP_DEVICE" \
      >"$HY4_LOG_DIR/single.log" 2>&1 &
  echo $! >"$HY4_LOG_DIR/single.pid"
  echo "[r9700] single started (pid $(cat "$HY4_LOG_DIR/single.pid")), log: $HY4_LOG_DIR/single.log"
  exit 0
fi

# Dual-GPU single-host TP2 over HIP IPC P2P (with auto SHM staging fallback).
# Rank 1 never serves HTTP, but it still binds its own loopback address/port
# so a leftover process cannot collide with rank 0's listener.
stop_pid "rank0" "$HY4_LOG_DIR/rank0.pid"
stop_pid "rank1" "$HY4_LOG_DIR/rank1.pid"

TP_ARGS=(
  --tp-world-size 2
  --tp-rdma-device "$HY4_TP_TRANSPORT"
  --tp-bootstrap-host 127.0.0.1
  --tp-bootstrap-port "$HY4_TP_PORT"
  --tp-control-port "$HY4_TP_CONTROL_PORT"
  --tp-control-token "$HY4_TP_TOKEN"
)

echo "[r9700] starting 2x R9700 TP2 (${HY4_TP_TRANSPORT}, channel=${HY4_IPC_CHANNEL}, GPUs=${HY4_TP_DEV0},${HY4_TP_DEV1}, ctx=${HY4_CONTEXT}, vram_reserve=${VRAM_RESERVE_DESC} MiB, tp=${HY4_TP_PORT}, control=${HY4_TP_CONTROL_PORT})"

# Rank 0 creates the IPC shared channel and binds the control/HTTP ports.
HY4_TP_TRANSPORT="$HY4_TP_TRANSPORT" \
HY4_IPC_CHANNEL="$HY4_IPC_CHANNEL" \
  nohup "$GUFO_BIN" serve --host "$HY4_HOST" --port "$HY4_PORT" \
    "${MODEL_ARGS[@]}" "${TP_ARGS[@]}" \
    --tp-rank 0 --tp-device "$HY4_TP_DEV0" \
    >"$HY4_LOG_DIR/rank0.log" 2>&1 &
echo $! >"$HY4_LOG_DIR/rank0.pid"

# Give rank 0 a brief moment to create the POSIX SHM segment & control listener.
sleep 0.5

HY4_TP_TRANSPORT="$HY4_TP_TRANSPORT" \
HY4_IPC_CHANNEL="$HY4_IPC_CHANNEL" \
  nohup "$GUFO_BIN" serve --host 127.0.0.1 --port "$HY4_PORT_R1" \
    "${MODEL_ARGS[@]}" "${TP_ARGS[@]}" \
    --tp-rank 1 --tp-device "$HY4_TP_DEV1" \
    >"$HY4_LOG_DIR/rank1.log" 2>&1 &
echo $! >"$HY4_LOG_DIR/rank1.pid"

echo "[r9700] tp2 started: rank0 pid=$(cat "$HY4_LOG_DIR/rank0.pid") (GPU $HY4_TP_DEV0, $HY4_HOST:$HY4_PORT), rank1 pid=$(cat "$HY4_LOG_DIR/rank1.pid") (GPU $HY4_TP_DEV1, 127.0.0.1:$HY4_PORT_R1)"
echo "[r9700] logs: $HY4_LOG_DIR/rank0.log , $HY4_LOG_DIR/rank1.log"
