#!/usr/bin/env bash
# Hy4-Flash TP2+SP2 production watchdog (`v1.0.1` / `b102-step44-512k`).
#
# Runs on Rank 0's host. Every HY4_WATCHDOG_INTERVAL seconds it verifies that
#   * Rank 0 answers `GET /ready` with a body naming `hy4.1-flash` (or legacy `hy4-flash`), and
#   * Rank 1 still has a live `gufo` / `gufo-hy4` serving process.
# After HY4_WATCHDOG_FAILS consecutive failures it stops both ranks, refreshes
# the Rank 1 wired route towards HY4_TP_HOST, restarts the pair through
# `hy4-tp2.sh` on both hosts, and waits up to HY4_WATCHDOG_BOOT_GRACE seconds
# for `/ready` to come back.
#
# Usage:
#   cp ops/env.example.sh ops/env.sh      # first time
#   nohup ./ops/hy4-watchdog.sh >>/tmp/hy4-watchdog.log 2>&1 &
#   ./ops/hy4-watchdog.sh --once          # single probe, for smoke tests
#   touch /tmp/hy4-maintenance            # pause restarts during manual work
#   rm /tmp/hy4-maintenance
#
# Every setting can be overridden through the environment (or `ops/env.sh`).
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="$SCRIPT_DIR/env.sh"
if [ -f "$ENV_FILE" ]; then
  # shellcheck disable=SC1090
  source "$ENV_FILE"
fi

PEER="${HY4_PEER:-192.0.2.11}"
PEER_FALLBACK="${HY4_PEER_FALLBACK:-}"
TP_HOST="${HY4_TP_HOST:-192.0.2.10}"
WIRED_IF="${HY4_WIRED_IF:-eno1}"
PORT="${HY4_PORT_R0:-8080}"
REMOTE_OPS="${HY4_REMOTE_OPS_DIR:-$SCRIPT_DIR}"
LOG_FILE="${HY4_WATCHDOG_LOG:-/tmp/hy4-watchdog.log}"
INTERVAL="${HY4_WATCHDOG_INTERVAL:-30}"
FAIL_THRESHOLD="${HY4_WATCHDOG_FAILS:-3}"
BOOT_GRACE_SEC="${HY4_WATCHDOG_BOOT_GRACE:-600}"
MAINT_FILE="${HY4_WATCHDOG_MAINT_FILE:-/tmp/hy4-maintenance}"

# Every ssh call must fail fast and never block the loop on a dead peer.
SSH_OPTS=(
  -n
  -o BatchMode=yes
  -o ConnectTimeout=5
  -o ServerAliveInterval=5
  -o ServerAliveCountMax=2
)

log() {
  printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG_FILE"
}

# Run a command on Rank 1. Exit code 255 means ssh itself failed (transport,
# auth or timeout); only then do we retry through HY4_PEER_FALLBACK.
ssh_peer() {
  local cmd="$1" out rc
  # shellcheck disable=SC2029
  out=$(ssh "${SSH_OPTS[@]}" "$PEER" "$cmd" 2>&1)
  rc=$?
  if [ "$rc" -eq 255 ] && [ -n "$PEER_FALLBACK" ] && [ "$PEER_FALLBACK" != "$PEER" ]; then
    log "ssh ${PEER} failed (255); retrying via fallback ${PEER_FALLBACK}"
    # shellcheck disable=SC2029
    out=$(ssh "${SSH_OPTS[@]}" "$PEER_FALLBACK" "$cmd" 2>&1)
    rc=$?
  fi
  [ -n "$out" ] && printf '%s\n' "$out" >&2
  return "$rc"
}

# Rank 0 is serving the expected model: `/ready` names `hy4.1-flash` (or legacy `hy4-flash`).
rank0_ready() {
  curl -fs -m 3 "http://127.0.0.1:${PORT}/ready" 2>/dev/null | grep -Eq '"hy4(\.1)?-flash"'
}

# Rank 1 still has a live TP2 serving process (not a root NPU sidecar named
# `gufo`).
rank1_alive() {
  ssh_peer "pgrep -f -- '^/[^ ]*/gufo(-hy4)? serve .*--tp-world-size 2' >/dev/null"
}

wait_ready() {
  local limit="$1" deadline
  deadline=$(( $(date +%s) + limit ))
  while [ "$(date +%s)" -lt "$deadline" ]; do
    rank0_ready && return 0
    sleep 5
  done
  return 1
}

restart_pair() {
  if ! ssh_peer 'true' >/dev/null 2>&1; then
    log "restart: rank 1 SSH unreachable; rank 0 left untouched"
    return 1
  fi
  log "restart: stopping both ranks"
  "$SCRIPT_DIR/hy4-tp2.sh" stop 0 >/dev/null 2>&1 || true
  ssh_peer "$(printf '%q' "$REMOTE_OPS/hy4-tp2.sh") stop 1" >/dev/null 2>&1 || true

  log "restart: refreshing Rank 1 wired route ${TP_HOST}/32 dev ${WIRED_IF}"
  ssh_peer "ip route replace ${TP_HOST}/32 dev ${WIRED_IF} 2>/dev/null \
    || sudo -n ip route replace ${TP_HOST}/32 dev ${WIRED_IF} 2>/dev/null || true" \
    >/dev/null 2>&1 || true

  # Pass the serving pool size/context and optional wrapper explicitly; other settings still come
  # from ops/env.sh on each host (which keeps 192.0.2.10 / 192.0.2.11 placeholders).
  local restart_env=( "HY4_SESSIONS=${HY4_SESSIONS:-16}" "HY4_CONTEXT=${HY4_CONTEXT:-524288}" ) env_wire="" item
  [ -n "${HY4_WRAPPER:-}" ] && restart_env+=( "HY4_WRAPPER=$HY4_WRAPPER" )
  for item in "${restart_env[@]}"; do
    env_wire+=" $(printf '%q' "$item")"
  done
  env_wire="${env_wire# }"

  log "restart: rank 0 $(printf '%q' "$SCRIPT_DIR/hy4-tp2.sh") start 0"
  nohup env "${restart_env[@]}" "$SCRIPT_DIR/hy4-tp2.sh" start 0 >/dev/null 2>&1 </dev/null &

  log "restart: rank 1 (${PEER}) $(printf '%q' "$REMOTE_OPS/hy4-tp2.sh") start 1"
  ssh_peer "nohup env ${env_wire} $(printf '%q' "$REMOTE_OPS/hy4-tp2.sh") start 1 >/dev/null 2>&1 </dev/null &" \
    >/dev/null 2>&1 || true

  if wait_ready "$BOOT_GRACE_SEC"; then
    log "restart: /ready restored within ${BOOT_GRACE_SEC}s"
    return 0
  fi
  log "restart: /ready still missing after ${BOOT_GRACE_SEC}s grace"
  return 1
}

probe() {
  if rank0_ready && rank1_alive; then
    return 0
  fi
  return 1
}

if [ "${1:-}" = "--once" ]; then
  if probe; then
    log "probe: pair healthy"
    exit 0
  fi
  log "probe: pair unhealthy"
  exit 1
fi

log "watchdog start: peer=${PEER} tp_host=${TP_HOST} port=${PORT} if=${WIRED_IF} \
interval=${INTERVAL}s fails=${FAIL_THRESHOLD} grace=${BOOT_GRACE_SEC}s log=${LOG_FILE}"

fails=0
started=$(date +%s)

while :; do
  if [ -e "$MAINT_FILE" ]; then
    fails=0
    started=$(date +%s)
    log "maintenance pause (${MAINT_FILE} present); skipping probes"
    sleep "$INTERVAL"
    continue
  fi

  if [ $(( $(date +%s) - started )) -lt "$BOOT_GRACE_SEC" ]; then
    sleep "$INTERVAL"
    continue
  fi

  if probe; then
    if [ "$fails" -ne 0 ]; then
      log "pair recovered after ${fails} failed probe(s)"
    fi
    fails=0
  else
    fails=$(( fails + 1 ))
    log "probe failed (${fails}/${FAIL_THRESHOLD})"
    if [ "$fails" -ge "$FAIL_THRESHOLD" ]; then
      restart_pair
      fails=0
      started=$(date +%s)
    fi
  fi

  sleep "$INTERVAL"
done
