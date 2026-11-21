#!/usr/bin/env bash
# Warm HIP modules, GPU clocks, NVMe Engram pages and the TP2 queues before
# the first user request.  Two payloads: ~1.3K tokens warms the small shapes,
# ~4.4K tokens exercises a full 4K prefill chunk (the first request after a
# restart otherwise pays a cold-shape penalty).
set -uo pipefail
for _ in $(seq 1 600); do
  curl -sf -m 2 http://127.0.0.1:8080/v1/models >/dev/null 2>&1 && break
  sleep 1
done
python3 - <<'PY'
import json
# The two payloads must not share a prefix: a shared prefix would let the
# component cache cut the second pass at the first checkpoint instead of
# exercising one full 4K chunk.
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
  curl -sS -m 600 http://127.0.0.1:8080/v1/chat/completions \
    -H "Content-Type: application/json" \
    --data-binary @"/tmp/hy4-warmup-${tag}.json" > "/tmp/hy4-warmup-${tag}.out"
done
