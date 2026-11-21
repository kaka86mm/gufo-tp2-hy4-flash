#!/usr/bin/env bash
# Warm HIP modules, GPU clocks, NVMe Engram pages and the TP2 queues before
# the first user request. The filler is roughly 1K tokens.
set -uo pipefail
for _ in $(seq 1 600); do
  curl -sf -m 2 http://127.0.0.1:8080/v1/models >/dev/null 2>&1 && break
  sleep 1
done
python3 - <<'PY' > /tmp/hy4-warmup.json
import json
filler = " ".join(
    f"note {i}: alpha beta gamma delta epsilon zeta eta theta"
    for i in range(110)
)
print(json.dumps({
    "model": "hy4-flash",
    "messages": [{"role": "user", "content": "Read the notes.\n" + filler + "\nReply OK."}],
    "max_tokens": 1,
    "temperature": 0,
}))
PY
curl -sS -m 300 http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  --data-binary @/tmp/hy4-warmup.json > /tmp/hy4-warmup.out
