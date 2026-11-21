#!/usr/bin/env bash
# Warm HIP modules, GPU clocks, NVMe Engram pages and the TP2 queues before
# the first user request.  Three payloads: ~1.5K tokens warms the small
# shapes, ~6K and ~11K exercise multi-chunk prefill with 4K chunks.
#
# The first long pass after a restart occasionally ends with non-finite
# logits (cold-path transient); retrying the same payload succeeds, so each
# warmup payload gets a few attempts.  Every attempt is a cache miss only on
# the first try; later tries restore their captured checkpoints.
set -uo pipefail
# Wait for the peer rank to finish loading.  The HTTP server on rank 0 comes
# up before rank 1 finishes recovering its cache store (tens of seconds); a
# request sent in that window queues exchanges the idle peer never drains and
# the pair deadlocks on the first collectives.
peer=${HY4_PEER_HOST-gu44}
if [ -n "$peer" ]; then
  sleep 5
  for _ in $(seq 1 900); do
    ssh -o ConnectTimeout=3 -o BatchMode=yes "$peer" \
      'pgrep -x gufo-hy4 >/dev/null && grep -q load_completed /tmp/hy4-tp2-r1.log' \
      >/dev/null 2>&1 && break
    sleep 1
  done
fi
for _ in $(seq 1 600); do
  curl -sf -m 2 http://127.0.0.1:8080/v1/models >/dev/null 2>&1 && break
  sleep 1
done
python3 - <<'PY'
import json
# The payloads must not share a prefix: a shared prefix would let the
# component cache cut a pass at the first checkpoint instead of exercising a
# full 4K chunk.
for tag, start, notes in (("a", 0, 110), ("b", 1000, 400), ("c", 2000, 760)):
    filler = " ".join(
        f"note {start + i}: kappa iota theta eta zeta epsilon delta gamma"
        for i in range(notes)
    )
    body = {
        "model": "hy4-flash",
        "messages": [{"role": "user",
                      "content": "Read the notes.\n" + filler + "\nReply OK."}],
        "max_tokens": 1,
        "temperature": 0,
    }
    with open(f"/tmp/hy4-warmup-{tag}.json", "w") as f:
        json.dump(body, f)
PY
for tag in a b c; do
  for attempt in 1 2 3; do
    curl -sS -m 900 http://127.0.0.1:8080/v1/chat/completions \
      -H "Content-Type: application/json" \
      --data-binary @"/tmp/hy4-warmup-${tag}.json" \
      > "/tmp/hy4-warmup-${tag}.out"
    if ! grep -q '"error"' "/tmp/hy4-warmup-${tag}.out"; then
      break
    fi
  done
done
