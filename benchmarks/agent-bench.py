"""Coding-agent shaped benchmark for hy4-flash TP2, run on the rank 0 host.

  agent-bench.py turns CTX_TOKENS TURNS MAX_TOKENS [SESSIONS]
                     [--shared] [--constrain] [--json PATH] [--label NAME]

A real coding agent does not send "write a program" and read 256 tokens: it
sends a system prompt with its tools plus a repository, and each turn appends
one tool call or patch to the conversation and re-sends everything. So a session
here is

  system(tools, conventions) + repo(CTX_TOKENS) + "task" + turn 1
  ... + assistant(reply) + user(test output / next instruction) + turn 2 ...

and every turn carries `cache_prompt: true`, so the earlier turns come back from
the prefix cache and only the tail is prefilled -- the case that dominates agent
traffic. Reported per turn: TTFT, cached tokens, generated tokens, decode tok/s
and the largest inter-token gap; reported per run: warm-turn TTFT p50/p95, ITL
p95, decode tok/s median and the aggregate.

  --shared     every session uses the same repo prefix (six agents on one repo)
  --constrain  each turn asks for a JSON object under a schema (a tool call),
               which runs the constrained sampler instead of plain argmax

A session is warm after its first turn; cold-turn numbers are reported apart.
"""
import json
import os
import uuid
import statistics
import sys
import threading
import time
import urllib.request

import hy4bench as H

SYSTEM = """You are a coding agent working inside the repository below. You have these tools:
- read_file(path, start_line, end_line)
- write_file(path, content)
- run_tests(target)
Rules: keep patches minimal, run the narrowest test first, never reformat
unrelated code, and explain nothing unless asked. Reply with one tool call or
one patch per turn.
"""

TOOL_SCHEMA = {
    "type": "object",
    "properties": {
        "tool": {"type": "string", "enum": ["read_file", "write_file", "run_tests"]},
        "path": {"type": "string"},
        "content": {"type": "string"},
    },
    "required": ["tool"],
    "additionalProperties": False,
}


def build_id():
    """The build the pair runs, from the serving binary's path."""
    import subprocess
    try:
        out = subprocess.run(["pgrep", "-af", "gufo serve"], capture_output=True,
                             text=True).stdout.splitlines()
        for line in out:
            parts = line.split()
            if len(parts) > 1 and "/builds/" in parts[1]:
                return os.path.basename(os.path.dirname(parts[1]))
    except Exception:
        pass
    return "unknown"


def repo_dump(n_tokens):
    """Code-like text of roughly n_tokens tokens (about 3.4 chars each)."""
    template = (
        "\n# @NAME@.py\n"
        "from collections import OrderedDict\n"
        "import json, math, os, time\n\n"
        "def load_@ID@(path):\n"
        "    with open(path, 'r', encoding='utf-8') as handle:\n"
        "        return json.load(handle)\n\n"
        "def summarise_@ID@(rows, key='value'):\n"
        "    totals = OrderedDict()\n"
        "    for row in rows:\n"
        "        bucket = row.get(key)\n"
        "        totals[bucket] = totals.get(bucket, 0.0) + float(row.get('n', 1))\n"
        "    return {k: round(v, 6) for k, v in totals.items()}\n\n"
        "def verify_@ID@(expected, actual, tol=1e-9):\n"
        "    if len(expected) != len(actual):\n"
        "        raise AssertionError('size mismatch')\n"
        "    for name, value in expected.items():\n"
        "        if abs(actual[name] - value) > tol:\n"
        "            raise AssertionError(name + ' differs')\n"
        "    return True\n"
    )
    parts = []
    size = 0
    target = int(n_tokens * 3.4)
    i = 0
    while size < target:
        name = "module_%04d" % i
        block = template.replace("@NAME@", name).replace("@ID@", "%04d" % i)
        parts.append(block)
        size += len(block)
        i += 1
    return "".join(parts)


def turn_body(messages, max_tokens, constrain):
    body = {"model": H.MODEL, "messages": messages, "max_tokens": max_tokens,
            "temperature": 0, "stream": True, "cache_prompt": True,
            "stream_options": {"include_usage": True}}
    if os.environ.get("HY4_THINK") == "off":
        body["reasoning_effort"] = "none"
    if constrain:
        body["response_format"] = {"type": "json_schema",
                                   "json_schema": {"name": "tool_call",
                                                   "schema": TOOL_SCHEMA}}
    return body


def one_session(index, ctx_tokens, turns, max_tokens, shared, constrain, fresh,
                nonce, results, long_mode=False):
    repo = repo_dump(ctx_tokens)
    system = SYSTEM
    if fresh:
        # One nonce for the whole run: it keeps the prefix out of the cache, so
        # turn 0 pays a real cold prefill, while every session still shares that
        # prefix (which is the point of --shared).
        system = "# run %s\n" % nonce + SYSTEM
    # Shared sessions all send the same prefix; otherwise each gets its own.
    if not shared:
        repo = repo.replace("module_", "module_s%d_" % index)
    if long_mode:
        instruction = (
            "\n\nTask: add a `--dry-run` flag to module_0000.py. Every turn reply "
            "with one unified diff of the next part of the patch: at least 55 "
            "added lines of Python, no prose, no tool-call JSON. Do not stop "
            "before the diff is complete.")
    else:
        instruction = (
            "\n\nTask: add a `--dry-run` flag to module_0000.py. Every turn "
            "reply with exactly one tool call: a write_file whose content is "
            "the unified diff of the next part of the patch, about %d lines, "
            "or a run_tests call. No prose." % max(40, max_tokens // 4))
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": "Repository:\n" + repo + instruction}]
    rows = []
    for turn in range(turns):
        body = turn_body(messages, max_tokens, constrain)
        request = urllib.request.Request(
            H.endpoint(), data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"})
        start = time.time()
        stamps = []
        usage = {}
        text = []
        try:
            with H.OPENER.open(request, timeout=3600) as response:
                for raw in response:
                    line = raw.decode(errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        chunk = json.loads(payload)
                    except ValueError:
                        continue
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    for choice in chunk.get("choices") or []:
                        delta = choice.get("delta") or {}
                        piece = delta.get("content") or ""
                        think = delta.get("reasoning_content") or ""
                        if piece or think:
                            stamps.append(time.time())
                            if piece:
                                text.append(piece)
        except Exception as error:
            rows.append({"turn": turn, "error": repr(error)})
            break
        reply = "".join(text)
        ttft = stamps[0] - start if stamps else float("nan")
        gaps = [b - a for a, b in zip(stamps, stamps[1:])] if len(stamps) > 1 else [0.0]
        rows.append({
            "turn": turn,
            "turn_s": round(time.time() - start, 3),
            "ttft_s": round(ttft, 3),
            "cached_tokens": usage.get("prompt_tokens_details", {}).get("cached_tokens", 0),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "generated": len(stamps),
            "completion_tokens": usage.get("completion_tokens", 0),
            "decode_tps": round((len(stamps) - 1) / (stamps[-1] - stamps[0]), 2)
            if len(stamps) > 1 else 0.0,
            "itl_p95_s": round(sorted(gaps)[max(0, int(len(gaps) * 0.95) - 1)], 3),
        })
        messages.append({"role": "assistant", "content": reply or "ok"})
        messages.append({"role": "user", "content":
                         "Step %d failed: 1 test failed in test_module_0000.py "
                         "(assert 3 == 4). Continue." % (turn + 1)})
    results[index] = rows


def summarise(rows_all, ctx_tokens, turns, max_tokens, sessions, shared, constrain):
    # A turn is cold when nothing came from the cache; warm otherwise. Decode
    # rates are taken only over turns that generated a block: a 20-token tool
    # call says nothing about steady-state decode.
    warm_ttft, warm_first, warm_later, itl, dec, cold_ttft = [], [], [], [], [], []
    warm_turn = []
    generated = 0
    cached_ratio = []
    for rows in rows_all:
        first_warm = True
        for row in (rows or []):
            if "error" in row:
                continue
            generated += row["generated"]
            if row["cached_tokens"] == 0:
                cold_ttft.append(row["ttft_s"])
                continue
            warm_ttft.append(row["ttft_s"])
            if row.get("turn_s"):
                warm_turn.append(row["turn_s"])
            (warm_first if first_warm else warm_later).append(row["ttft_s"])
            first_warm = False
            itl.append(row["itl_p95_s"])
            if row["generated"] >= 64:
                dec.append(row["decode_tps"])
            if row["prompt_tokens"]:
                cached_ratio.append(row["cached_tokens"] / row["prompt_tokens"])

    def pct(values, q):
        if not values:
            return float("nan")
        ordered = sorted(values)
        return ordered[min(len(ordered) - 1, max(0, int(len(ordered) * q) - 1))]

    return {
        "mode": "agent",
        "build": build_id(),
        "ctx_tokens": ctx_tokens, "turns": turns, "max_tokens": max_tokens,
        "sessions": sessions, "shared_prefix": shared, "constrained": constrain,
        "cold_ttft_s": cold_ttft,
        "warm_first_ttft_s": warm_first,
        "warm_later_ttft_s": warm_later,
        "warm_ttft_p50_s": round(statistics.median(warm_later or warm_ttft), 3)
        if warm_ttft else None,
        "warm_ttft_p95_s": round(pct(warm_ttft, 0.95), 3),
        "warm_itl_p95_s": round(pct(itl, 0.95), 4),
        # A turn's wall clock: the number an agent user feels.
        "turn_wall_p50_s": round(pct(warm_turn, 0.50), 2) if warm_turn else None,
        "turn_wall_p95_s": round(pct(warm_turn, 0.95), 2) if warm_turn else None,
        "decode_tps_median": round(statistics.median(dec), 2) if dec else 0.0,
        "cached_ratio_median": round(statistics.median(cached_ratio), 3) if cached_ratio else 0.0,
        "generated_total": generated,
        "rows": rows_all,
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def main():
    args = [a for a in sys.argv[1:]]
    json_path = None
    label = "agent"
    flags = {f for f in args if f.startswith("--")}
    long_mode = "--long" in args
    if long_mode:
        args = [a for a in args if a != "--long"]
    if "--json" in args:
        at = args.index("--json")
        json_path = args[at + 1]
        del args[at:at + 2]
    if "--nonce" in args:
        at = args.index("--nonce")
        nonce_override = args[at + 1]
        del args[at:at + 2]
    else:
        nonce_override = None
    if "--label" in args:
        at = args.index("--label")
        label = args[at + 1]
        del args[at:at + 2]
    args = [a for a in args if not a.startswith("--")]
    if not args or args[0] != "turns":
        print(__doc__)
        return
    ctx_tokens = int(args[1])
    turns = int(args[2])
    max_tokens = int(args[3])
    sessions = int(args[4]) if len(args) > 4 else 1
    shared = "--shared" in flags
    constrain = "--constrain" in flags
    fresh = "--fresh" in flags
    results = [None] * sessions
    nonce = nonce_override or uuid.uuid4().hex
    threads = [threading.Thread(target=one_session,
                                args=(i, ctx_tokens, turns, max_tokens, shared,
                                      constrain, fresh, nonce, results,
                                      long_mode))
               for i in range(sessions)]
    started = time.time()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if all(rows is None for rows in results):
        raise SystemExit("no session produced a result")
    record = summarise(results, ctx_tokens, turns, max_tokens, sessions, shared,
                       constrain)
    record["fresh_prefix"] = fresh
    record["label"] = label
    record["wall_s"] = round(time.time() - started, 1)
    record["aggregate_tps"] = round(record["generated_total"] / record["wall_s"], 2)
    print("agent ctx=%d turns=%d out=%d sessions=%d shared=%d constrain=%d | "
          "cold_ttft=%s first_warm=%s warm_p50=%.2f warm_p95=%.2f | itl_p95=%.3fs "
          "turn_p50=%.1fs turn_p95=%.1fs | "
          "decode_med=%.1f | cached=%.0f%% | wall=%.0fs aggregate=%.1f tok/s" % (
              ctx_tokens, turns, max_tokens, sessions, shared, constrain,
              ("%.2f" % statistics.median(record["cold_ttft_s"]))
              if record["cold_ttft_s"] else "-",
              ("%.2f" % statistics.median(record["warm_first_ttft_s"]))
              if record["warm_first_ttft_s"] else "-",
              record["warm_ttft_p50_s"] or 0.0, record["warm_ttft_p95_s"] or 0.0,
              record["warm_itl_p95_s"],
              record["turn_wall_p50_s"] or 0.0, record["turn_wall_p95_s"] or 0.0,
              record["decode_tps_median"],
              100 * record["cached_ratio_median"], record["wall_s"],
              record["aggregate_tps"]))
    if json_path:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=1)
            f.write("\n")
        print("json %s" % json_path)


if __name__ == "__main__":
    main()
