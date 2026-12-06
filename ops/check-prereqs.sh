#!/usr/bin/env bash
# Preflight doctor for Hy4-Flash TP2+SP2 on dual AMD Strix Halo hosts.
# Checks GPU permissions, memlock ulimit, USB4/TB4 RDMA (`usb4_rdma0`),
# write-striping module params, wired control routing, binaries, weights, and caches.
#
# Usage:
#   ./ops/check-prereqs.sh               # check Rank 0 locally + Rank 1 over SSH
#   ./ops/check-prereqs.sh --local-only  # check only the local host (default rank 0, or --rank 1)
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
if [ -f "$SCRIPT_DIR/env.sh" ]; then
  # shellcheck disable=SC1091
  source "$SCRIPT_DIR/env.sh"
fi

LOCAL_ONLY=0
RANK=0
while [ $# -gt 0 ]; do
  case "$1" in
    --local-only) LOCAL_ONLY=1; shift ;;
    --rank) RANK="${2:-0}"; shift 2 ;;
    -h|--help)
      echo "usage: $0 [--local-only] [--rank 0|1]"
      exit 0
      ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

BOOTSTRAP="${HY4_TP_HOST:-192.168.100.10}"
PEER="${HY4_PEER:-192.168.100.11}"
WIRED_IF="${HY4_WIRED_IF:-eno1}"
RDMA_DEV="${HY4_RDMA_DEV:-usb4_rdma0}"
DEFAULT_BIN="$REPO_ROOT/build-hy4-serve/gufo"

pass_cnt=0
warn_cnt=0
fail_cnt=0

ok()   { echo "  [PASS] $*"; pass_cnt=$((pass_cnt + 1)); }
warn() { echo "  [WARN] $*"; warn_cnt=$((warn_cnt + 1)); }
fail() { echo "  [FAIL] $*"; fail_cnt=$((fail_cnt + 1)); }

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

check_local_host() {
  local r="$1"
  local bin model mmproj dfly cache extra_ld
  if [ "$r" = "0" ]; then
    bin="${HY4_BIN_R0:-$DEFAULT_BIN}"
    model="${HY4_MODEL_R0:-/mnt/data4t/hy4/Q4_K_M/Hy4-flash-Q4_K_M-00001-of-00002.gguf}"
    mmproj="${HY4_MMPROJ_R0-/mnt/data4t/hy4/mmproj-Hy4-flash-bf16.gguf}"
    dfly="${HY4_DFLY_MODEL_R0:-/mnt/data4t/hy4/dfly2.safetensors}"
    cache="${HY4_CACHE_DIR_R0:-/mnt/data4t/hy4-cache/hy4-cache-l5-r0}"
    extra_ld="${HY4_LD_LIBRARY_PATH_R0:-}"
  else
    bin="${HY4_BIN_R1:-$DEFAULT_BIN}"
    model="${HY4_MODEL_R1:-/mnt/data1t/hy4/Q4_K_M/Hy4-flash-Q4_K_M-00001-of-00002.gguf}"
    mmproj="${HY4_MMPROJ_R1-/mnt/data1t/hy4/mmproj-Hy4-flash-bf16.gguf}"
    dfly="${HY4_DFLY_MODEL_R1:-/mnt/data1t/hy4/dfly2.safetensors}"
    cache="${HY4_CACHE_DIR_R1:-/mnt/data1t/hy4-cache/hy4-cache-l5-r1}"
    extra_ld="${HY4_LD_LIBRARY_PATH_R1:-}"
  fi

  echo "=== Preflight check on $(hostname) (Rank $r) ==="

  # 1. GPU devices & memlock & RAM
  if [ -r /dev/kfd ] && [ -w /dev/kfd ]; then
    ok "/dev/kfd readable and writable"
  else
    fail "/dev/kfd missing or lacks r/w permission (add user to 'render' & 'video' groups)"
  fi

  local render_ok=0
  for dev in /dev/dri/renderD*; do
    if [ -e "$dev" ] && [ -r "$dev" ] && [ -w "$dev" ]; then
      render_ok=1
      break
    fi
  done
  if [ "$render_ok" = "1" ]; then
    ok "/dev/dri/renderD* accessible"
  else
    fail "no writable /dev/dri/renderD* device found"
  fi

  local npu_dir="${GUFO_NPU_DESIGNS:-$SCRIPT_DIR/npu-designs}"
  if [ -e /dev/accel/accel0 ]; then
    if [ -r /dev/accel/accel0 ] && [ -w /dev/accel/accel0 ] && [ -f "$npu_dir/bfpgemm/bfpgemm.xclbin" ]; then
      ok "XDNA2 NPU /dev/accel/accel0 + bfpgemm.xclbin ready ($npu_dir/bfpgemm)"
    else
      warn "/dev/accel/accel0 present but lacks r/w permission or $npu_dir/bfpgemm/bfpgemm.xclbin missing (falls back to GPU-only)"
    fi
  else
    warn "/dev/accel/accel0 not present (XDNA2 NPU prefill offload skipped; GPU-only fallback)"
  fi

  local memlock
  memlock=$(ulimit -l 2>/dev/null || echo "unknown")
  if [ "$memlock" = "unlimited" ]; then
    ok "ulimit -l is unlimited"
  else
    fail "ulimit -l is '$memlock' (need 'unlimited' in /etc/security/limits.conf for mlock & RDMA windows)"
  fi

  if [ -r /proc/meminfo ]; then
    local mem_gib
    mem_gib=$(awk '/^MemTotal:/ {printf "%d", $2/1024/1024}' /proc/meminfo)
    if [ "${mem_gib:-0}" -ge 115 ]; then
      ok "System unified RAM: ${mem_gib} GiB"
    else
      fail "System RAM ${mem_gib:-0} GiB < 115 GiB expected for 128 GB Strix Halo"
    fi
  fi

  # 2. USB4/TB4 RDMA & thunderbolt_ibverbs
  if command -v lsmod >/dev/null 2>&1; then
    if lsmod | grep -qw "thunderbolt_net"; then
      fail "thunderbolt_net is loaded (blacklist it so it does not steal USB4 DMA rings)"
    else
      ok "thunderbolt_net not loaded"
    fi
  fi

  if command -v ibv_devinfo >/dev/null 2>&1; then
    local ibv_out
    if ibv_out=$(ibv_devinfo -d "$RDMA_DEV" 2>&1); then
      if echo "$ibv_out" | grep -q "PORT_ACTIVE"; then
        if echo "$ibv_out" | grep -q "active_mtu:[[:space:]]*4096"; then
          ok "RDMA device $RDMA_DEV PORT_ACTIVE (MTU 4096)"
        else
          warn "RDMA device $RDMA_DEV PORT_ACTIVE but active_mtu is not 4096"
        fi
      else
        fail "RDMA device $RDMA_DEV is not PORT_ACTIVE (re-plug USB4 cables or check tbv0 + thunderbolt_ibverbs)"
      fi
    else
      fail "ibv_devinfo -d $RDMA_DEV failed: $ibv_out"
    fi
  else
    fail "ibv_devinfo not found (install ibverbs-utils & rdma-core)"
  fi

  if [ -d /sys/module/thunderbolt_ibverbs/parameters ]; then
    local nws zc
    nws=$(cat /sys/module/thunderbolt_ibverbs/parameters/native_write_striping 2>/dev/null || echo "?")
    zc=$(cat /sys/module/thunderbolt_ibverbs/parameters/zcopy_min_bytes 2>/dev/null || echo "?")
    if [ "$nws" = "Y" ] && [ "$zc" = "0" ]; then
      ok "thunderbolt_ibverbs write-striping params OK (native_write_striping=Y, zcopy_min_bytes=0)"
    else
      warn "thunderbolt_ibverbs params sub-optimal (native_write_striping=$nws, zcopy_min_bytes=$zc; want Y and 0)"
    fi
  else
    warn "/sys/module/thunderbolt_ibverbs/parameters not found"
  fi

  local fast_links=0
  for sp in /sys/bus/thunderbolt/devices/*-*/rx_speed; do
    [ -r "$sp" ] || continue
    if grep -q "20.0 Gb/s" "$sp" 2>/dev/null; then
      fast_links=$((fast_links + 1))
    fi
  done
  if [ "$fast_links" -ge 2 ]; then
    ok "USB4 links trained at 20.0 Gb/s ($fast_links endpoint links detected)"
  elif [ "$fast_links" -ge 1 ]; then
    warn "Only $fast_links USB4 20.0 Gb/s link detected (2 cables recommended for full write-striping bandwidth; physically re-plug if wedged)"
  else
    warn "No 20.0 Gb/s USB4 peer links visible in /sys/bus/thunderbolt/devices/*-*/rx_speed"
  fi

  # 3. Control network check (on Rank 1)
  if [ "$r" = "1" ]; then
    if command -v ip >/dev/null 2>&1; then
      local rline
      rline=$(ip route get "$BOOTSTRAP" 2>/dev/null || true)
      if [ -n "$WIRED_IF" ] && echo "$rline" | grep -q "dev $WIRED_IF "; then
        ok "Control route to $BOOTSTRAP uses wired $WIRED_IF"
      elif [ -n "$rline" ]; then
        warn "Control route to $BOOTSTRAP ($rline) is not on $WIRED_IF (latency-sensitive collectives prefer wired GbE)"
      fi
    fi
    if ping -c 1 -W 2 "$BOOTSTRAP" >/dev/null 2>&1; then
      local rtt
      rtt=$(ping -c 1 -W 2 "$BOOTSTRAP" 2>/dev/null | awk -F'time=' '/time=/{print $2}' | awk '{print $1}')
      ok "Control peer $BOOTSTRAP reachable (${rtt:-ok} ms)"
    else
      fail "Cannot ping control peer $BOOTSTRAP"
    fi
  fi

  # 4. Binary, weights, cache directory
  if [ -x "$bin" ]; then
    local bhash ld_path missing_libs
    bhash=$(sha256sum "$bin" | awk '{print substr($1,1,16)}')
    ok "Binary executable: $bin (sha256:${bhash}...)"
    echo "BINARY_SHA256=$bhash"
    ld_path=$(build_ld_path "$extra_ld")
    missing_libs=$(LD_LIBRARY_PATH="$ld_path" ldd "$bin" 2>&1 | grep "=> not found" || true)
    if [ -n "$missing_libs" ]; then
      fail "Missing shared libraries for $bin (set HY4_LD_LIBRARY_PATH_R$r in ops/env.sh): $(echo "$missing_libs" | tr '\n' ';' | sed -E 's/[[:space:]]+/ /g')"
    else
      ok "All shared libraries resolved via ldd"
    fi
  else
    fail "Gufo binary not executable at $bin"
  fi

  if [ -f "$model" ]; then
    ok "Main GGUF shard present: $model"
    local shard2="${model/-00001-of-/-00002-of-}"
    if [ "$shard2" != "$model" ] && [ -f "$shard2" ]; then
      ok "Engram GGUF shard present: $shard2"
    elif [ "$shard2" != "$model" ]; then
      fail "Missing second GGUF shard (Engram table): $shard2"
    fi
  else
    fail "Model GGUF not found: $model"
  fi

  if [ -f "$dfly" ]; then
    ok "DFly2 drafter present: $dfly"
  else
    warn "DFly2 drafter not found at $dfly (falls back to single MTP head unless HY4_DFLY_MODEL is set)"
  fi

  if [ -n "$mmproj" ]; then
    if [ -f "$mmproj" ]; then
      ok "SigLIP vision sidecar present: $mmproj"
    else
      warn "HY4_MMPROJ_R$r set to $mmproj but file not found"
    fi
  fi

  if [ -L "$cache" ]; then
    fail "Cache path $cache is a symlink (--cache-disk must be a real directory)"
  else
    ok "Cache directory path valid (not a symlink): $cache"
  fi
  return "$fail_cnt"
}

if [ "$LOCAL_ONLY" = "1" ]; then
  local_out=$(check_local_host "$RANK")
  local_rc=$?
  echo "$local_out" | grep -v "^BINARY_SHA256="
  exit "$local_rc"
fi

# Coordinator mode: check Rank 0 locally, then Rank 1 via SSH
r0_out=$(check_local_host 0)
r0_rc=$?
echo "$r0_out" | grep -v "^BINARY_SHA256="
r0_sha=$(echo "$r0_out" | awk -F= '/^BINARY_SHA256=/{print $2}')

remote_ops="${HY4_REMOTE_OPS_DIR:-$SCRIPT_DIR}"
echo ""
r1_rc=0
r1_out=""
if r1_out=$(ssh -n -o BatchMode=yes -o ConnectTimeout=5 "$PEER" \
  "bash $(printf '%q' "$remote_ops/check-prereqs.sh") --local-only --rank 1" 2>&1); then
  echo "$r1_out" | grep -v "^BINARY_SHA256="
else
  r1_rc=1
  echo "=== Preflight check on Rank 1 ($PEER) ==="
  echo "$r1_out"
  if echo "$r1_out" | grep -q "\[PASS\]\|\[FAIL\]"; then
    echo "[FAIL] One or more checks failed on Rank 1 ($PEER)"
  else
    echo "[FAIL] Rank 1 SSH check failed ($PEER)"
  fi
fi

# Cross-check binary hashes when both binaries exist remotely/locally
if [ "$r1_rc" -eq 0 ] && [ -n "$r0_sha" ]; then
  r1_bin_path="${HY4_BIN_R1:-$DEFAULT_BIN}"
  r1_sha=$(ssh -n -o BatchMode=yes -o ConnectTimeout=5 "$PEER" \
    "sha256sum $(printf '%q' "$r1_bin_path") 2>/dev/null | awk '{print substr(\$1,1,16)}'" 2>/dev/null || true)
  echo ""
  if [ -n "$r1_sha" ]; then
    if [ "$r0_sha" = "$r1_sha" ]; then
      echo "[PASS] Binary sha256 matches on both ranks (${r0_sha}...)"
    else
      echo "[FAIL] Binary sha256 mismatch! Rank 0=${r0_sha}... vs Rank 1=${r1_sha}... (ranks must run identical builds)"
      exit 1
    fi
  fi
fi

if [ "$r0_rc" -ne 0 ] || [ "$r1_rc" -ne 0 ]; then
  echo ""
  echo "PREFLIGHT FAILED — resolve [FAIL] items above before starting cluster"
  exit 1
fi

echo ""
echo "PREFLIGHT PASS — ready for ./ops/start-pair.sh"
